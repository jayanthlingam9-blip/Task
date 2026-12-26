from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from app.config import settings


LeaveType = Literal["casual", "sick", "earned"]
ToolName = Literal[
    "get_leave_balance",
    "apply_leave",
    "CLARIFICATION_REQUIRED",
]


class _ToolArguments(BaseModel):
    leave_type: LeaveType | None = Field(
        default=None,
        description="Leave type explicitly stated by the employee, if any.",
    )
    start_date: str | None = Field(
        default=None,
        description="Leave start date explicitly stated by the employee.",
    )
    end_date: str | None = Field(
        default=None,
        description="Leave end date explicitly stated by the employee.",
    )
    reason: str | None = Field(
        default=None,
        description="Leave reason explicitly stated by the employee, if any.",
    )


class _ToolIntent(BaseModel):
    tool_name: ToolName
    reasoning: str = Field(description="Briefly explain the selected tool.")
    tool_arguments: _ToolArguments = Field(default_factory=_ToolArguments)
    clarification_question: str | None = Field(
        default=None,
        description="Ask for missing details when clarification is required.",
    )


class MCPToolSelection(BaseModel):
    tool_name: ToolName
    reasoning: str
    tool_arguments: dict[str, str | None] = Field(default_factory=dict)
    clarification_question: str | None = None


_SYSTEM_PROMPT = """
Select the single registered MCP tool that matches the employee's intent:

- get_leave_balance: retrieve the authenticated employee's leave balance.
  leave_type is optional and, if supplied, must be casual, sick, or earned.
- apply_leave: submit a leave application. The employee must explicitly provide
  leave_type, start_date, and end_date. reason is optional.
- CLARIFICATION_REQUIRED: use when the intent is ambiguous or required
  application details are missing.

Select only one of these exact tool_name values. Never invent missing details,
dates, leave types, or employee identity. Only include argument values
explicitly supplied by the employee. Do not include employee_id; the backend
will add it from the authenticated session.

Do not call or execute a tool, connect to an MCP server, or answer the query.
For apply_leave, the backend must obtain explicit employee confirmation before
executing the operation.
""".strip()


def select_mcp_tool(query: str, authenticated_employee_id: str) -> MCPToolSelection:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Employee query must be a non-empty string.")
    if (
        not isinstance(authenticated_employee_id, str)
        or not authenticated_employee_id.strip()
    ):
        raise ValueError("Authenticated employee ID must be a non-empty string.")
    if settings.groq_api_key is None:
        raise ValueError(
            "Groq API key is not configured. "
            "Set GROQ_API_KEY in the environment or .env file."
        )

    model = ChatGroq(
        model=settings.llm_model_name,
        api_key=settings.groq_api_key.get_secret_value(),
        temperature=0,
    )
    structured_model = model.with_structured_output(_ToolIntent)
    intent = structured_model.invoke(
        [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=f"Employee query:\n{query}"),
        ]
    )
    if not isinstance(intent, _ToolIntent):
        raise TypeError("Groq returned an invalid MCP tool selection.")

    if intent.tool_name == "CLARIFICATION_REQUIRED":
        return MCPToolSelection(
            tool_name=intent.tool_name,
            reasoning=intent.reasoning,
            clarification_question=(
                intent.clarification_question
                or "Could you clarify which leave information or action you need?"
            ),
        )

    arguments = intent.tool_arguments
    if intent.tool_name == "apply_leave":
        required_argument_labels = {
            "leave_type": "leave type",
            "start_date": "start date",
            "end_date": "end date",
        }
        missing_arguments = [
            label
            for name, label in required_argument_labels.items()
            if not (getattr(arguments, name) or "").strip()
        ]
        if missing_arguments:
            fields = ", ".join(missing_arguments)
            return MCPToolSelection(
                tool_name="CLARIFICATION_REQUIRED",
                reasoning=(
                    "The leave application is missing required details: "
                    f"{fields}."
                ),
                clarification_question=(
                    "Please provide the "
                    f"{fields} for your leave application."
                ),
            )

    tool_arguments: dict[str, str | None] = {
        "employee_id": authenticated_employee_id
    }
    if arguments.leave_type is not None:
        tool_arguments["leave_type"] = arguments.leave_type
    if intent.tool_name == "apply_leave":
        tool_arguments["start_date"] = arguments.start_date
        tool_arguments["end_date"] = arguments.end_date
        if arguments.reason is not None:
            tool_arguments["reason"] = arguments.reason

    return MCPToolSelection(
        tool_name=intent.tool_name,
        reasoning=intent.reasoning,
        tool_arguments=tool_arguments,
    )
