import asyncio
import json
import os
from datetime import date
from typing import Any, Literal

from langchain_core.documents import Document
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel

from app.agents.mcp_tool_selector import (
    MCPToolSelection,
    select_mcp_tool,
)
from app.agents.query_router import QueryClassification, classify_query
from app.generator.generator import generate_answer
from app.retrieval.retriever import retrieve_documents


RouteCategory = Literal[
    "RAG_ONLY",
    "MCP_ONLY",
    "RAG_AND_MCP",
    "CLARIFICATION_REQUIRED",
]
_ALLOWED_MCP_TOOLS = {"get_leave_balance", "apply_leave"}
_MCP_SERVER_URL = os.environ.get(
    "MCP_SERVER_URL",
    "http://127.0.0.1:8002/mcp",
)


class OrchestrationResponse(BaseModel):
    category: RouteCategory
    answer: str | None = None
    clarification_question: str | None = None
    confirmation_required: bool = False
    confirmation_question: str | None = None
    tool_name: str | None = None


async def _run_mcp(
    query: str,
    employee_id: str,
    apply_leave_confirmed: bool,
) -> tuple[MCPToolSelection, dict[str, Any] | None]:
    selection = await asyncio.to_thread(select_mcp_tool, query, employee_id)
    tool_name = selection.tool_name
    if tool_name == "CLARIFICATION_REQUIRED":
        return selection, None
    if tool_name not in _ALLOWED_MCP_TOOLS:
        raise ValueError(f"Unregistered MCP tool: {tool_name}.")

    arguments = {
        key: value
        for key, value in selection.tool_arguments.items()
        if key != "employee_id"
    }
    allowed = (
        {"leave_type"}
        if tool_name == "get_leave_balance"
        else {"leave_type", "start_date", "end_date", "reason"}
    )
    unexpected = arguments.keys() - allowed
    if unexpected:
        raise ValueError(
            f"Unexpected arguments for {tool_name}: "
            f"{', '.join(sorted(unexpected))}."
        )

    leave_type = arguments.get("leave_type")
    if tool_name == "apply_leave" or leave_type is not None:
        if leave_type not in {"casual", "sick", "earned"}:
            raise ValueError("leave_type must be casual, sick, or earned.")

    if tool_name == "apply_leave":
        start_date = arguments.get("start_date")
        end_date = arguments.get("end_date")
        if not isinstance(start_date, str) or not start_date.strip():
            raise ValueError("start_date must be provided.")
        if not isinstance(end_date, str) or not end_date.strip():
            raise ValueError("end_date must be provided.")
        try:
            parsed_start = date.fromisoformat(start_date)
            parsed_end = date.fromisoformat(end_date)
        except ValueError as error:
            raise ValueError("Leave dates must use the YYYY-MM-DD format.") from error
        if parsed_end < parsed_start:
            raise ValueError("end_date must be on or after start_date.")

        reason = arguments.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise ValueError("reason must be a string when provided.")
        arguments.update(
            start_date=parsed_start.isoformat(),
            end_date=parsed_end.isoformat(),
            confirmed=True,
        )
        if not apply_leave_confirmed:
            return selection, None

    arguments["employee_id"] = employee_id
    async with streamablehttp_client(_MCP_SERVER_URL) as (
        read_stream,
        write_stream,
        _,
    ):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await session.list_tools()
            if tool_name not in {tool.name for tool in tools.tools}:
                raise RuntimeError(
                    f"MCP server does not register the expected tool '{tool_name}'."
                )
            result = await session.call_tool(tool_name, arguments)

    text = "\n".join(
        item.text for item in result.content if isinstance(item, TextContent)
    )
    if result.isError:
        raise RuntimeError(
            f"MCP tool '{tool_name}' failed: "
            f"{text or 'The MCP server reported a tool error.'}"
        )
    if result.structuredContent is not None:
        payload = result.structuredContent
    else:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"MCP tool '{tool_name}' returned invalid or missing JSON."
            ) from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"MCP tool '{tool_name}' returned an invalid result.")
    if payload.get("employee_id") != employee_id:
        raise RuntimeError("MCP server returned data for an unexpected employee.")
    if tool_name == "get_leave_balance":
        if "balance" not in payload and "balances" not in payload:
            raise RuntimeError("MCP server did not return a leave balance.")
    elif not payload.get("application_id") or not payload.get("status"):
        raise RuntimeError("MCP server did not confirm the leave application.")

    return selection, payload


async def process_employee_query(
    query: str,
    employee_id: str,
    *,
    apply_leave_confirmed: bool = False,
) -> OrchestrationResponse:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Employee query must be a non-empty string.")
    if not isinstance(employee_id, str) or not employee_id.strip():
        raise ValueError("Authenticated employee ID must be a non-empty string.")

    classification: QueryClassification = await asyncio.to_thread(
        classify_query,
        query,
    )
    category = classification.category

    if category == "CLARIFICATION_REQUIRED":
        return OrchestrationResponse(
            category=category,
            clarification_question=(
                classification.clarification_question
                or "Could you clarify your request?"
            ),
        )

    documents: list[Document] = []
    if category in {"RAG_ONLY", "RAG_AND_MCP"}:
        documents = await asyncio.to_thread(retrieve_documents, query)
    if category == "RAG_ONLY":
        answer = await asyncio.to_thread(generate_answer, query, documents)
        return OrchestrationResponse(category=category, answer=answer)

    selection, mcp_result = await _run_mcp(
        query,
        employee_id,
        apply_leave_confirmed,
    )
    if selection.tool_name == "CLARIFICATION_REQUIRED":
        answer = None
        if category == "RAG_AND_MCP":
            answer = await asyncio.to_thread(generate_answer, query, documents)
        return OrchestrationResponse(
            category=category,
            answer=answer,
            clarification_question=selection.clarification_question,
        )
    if mcp_result is None:
        return OrchestrationResponse(
            category=category,
            confirmation_required=True,
            confirmation_question=(
                "Please confirm that you want to submit this leave application."
            ),
            tool_name="apply_leave",
        )

    tool_document = Document(
        page_content=json.dumps(mcp_result, ensure_ascii=False),
        metadata={"source": f"MCP tool result: {selection.tool_name}"},
    )
    if category == "RAG_AND_MCP":
        documents.append(tool_document)
    else:
        documents = [tool_document]

    answer = await asyncio.to_thread(generate_answer, query, documents)
    return OrchestrationResponse(
        category=category,
        answer=answer,
        tool_name=selection.tool_name,
    )
