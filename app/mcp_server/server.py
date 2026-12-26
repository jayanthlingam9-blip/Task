import os
from typing import Any, Literal

import httpx
from mcp.server.fastmcp import FastMCP


LeaveType = Literal["casual", "sick", "earned"]
MOCK_API_BASE_URL = os.environ.get(
    "MOCK_API_BASE_URL",
    "http://127.0.0.1:8001",
).rstrip("/")

mcp = FastMCP(
    "Employee Mock MCP Server",
    instructions="Provides mock employee leave-balance and leave-application tools.",
    host="127.0.0.1",
    port=8002,
)


async def _call_mock_api(
    method: str,
    path: str,
    **request_options: Any,
) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(
            base_url=MOCK_API_BASE_URL,
            timeout=10.0,
        ) as client:
            response = await client.request(method, path, **request_options)
            response.raise_for_status()
    except httpx.RequestError as error:
        raise RuntimeError(
            f"Could not reach the mock API at {MOCK_API_BASE_URL}."
        ) from error

    result = response.json()
    if not isinstance(result, dict):
        raise TypeError("The mock API returned an unexpected response.")
    return result


@mcp.tool()
async def get_leave_balance(
    employee_id: str,
    leave_type: LeaveType | None = None,
) -> dict[str, Any]:
    """Get mock leave balances for an employee."""
    if not employee_id.strip():
        raise ValueError("employee_id must not be empty.")

    params = {"leave_type": leave_type} if leave_type is not None else {}
    return await _call_mock_api(
        "GET",
        f"/mock-api/employees/{employee_id}/leave-balance",
        params=params,
    )


@mcp.tool()
async def apply_leave(
    employee_id: str,
    leave_type: LeaveType,
    start_date: str,
    end_date: str,
    reason: str | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Submit a mock leave application after explicit employee confirmation."""
    if not employee_id.strip():
        raise ValueError("employee_id must not be empty.")
    if not confirmed:
        raise ValueError(
            "Explicit employee confirmation is required before applying for leave."
        )

    return await _call_mock_api(
        "POST",
        f"/mock-api/employees/{employee_id}/leave-applications",
        json={
            "leave_type": leave_type,
            "start_date": start_date,
            "end_date": end_date,
            "reason": reason,
            "confirmed": confirmed,
        },
    )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
