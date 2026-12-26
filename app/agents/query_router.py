from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from app.config import settings


class QueryClassification(BaseModel):
    category: Literal[
        "RAG_ONLY",
        "MCP_ONLY",
        "RAG_AND_MCP",
        "CLARIFICATION_REQUIRED",
    ] = Field(description="The component or components that should handle the query.")
    reasoning: str = Field(
        description="A brief explanation for selecting this category."
    )
    clarification_question: str | None = Field(
        default=None,
        description=(
            "A concise question to ask when essential details are missing; "
            "otherwise null."
        ),
    )


_SYSTEM_PROMPT = """
Classify the employee's query into exactly one category:

- RAG_ONLY: General company policy or knowledge-base information.
- MCP_ONLY: Employee-specific, real-time information or an operation in an
  external system.
- RAG_AND_MCP: The query needs both company policy and employee-specific
  information or an operation.
- CLARIFICATION_REQUIRED: The query is ambiguous or lacks essential details.

Use RAG_ONLY for general policy questions, even if a policy document might be
missing. Never choose MCP_ONLY only because information is absent from the
knowledge base.

If the query requires both policy verification and employee-specific
information, choose RAG_AND_MCP. If essential details are missing, choose
CLARIFICATION_REQUIRED and provide a concise clarification_question.

Do not answer the query, select tools, call tools, or connect to any external
system. Return only the structured classification.
""".strip()


def classify_query(query: str) -> QueryClassification:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Employee query must be a non-empty string.")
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
    structured_model = model.with_structured_output(QueryClassification)
    result = structured_model.invoke(
        [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=f"Employee query:\n{query}"),
        ]
    )
    if not isinstance(result, QueryClassification):
        raise TypeError("Groq returned an invalid query classification.")

    return result
