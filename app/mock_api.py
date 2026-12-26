from datetime import date
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, model_validator


LeaveType = Literal["casual", "sick", "earned"]

app = FastAPI(title="Employee Chatbot Mock API")

_MOCK_LEAVE_BALANCES = {
    "employee-42": {"casual": 8, "sick": 10, "earned": 15},
    "employee-1001": {"casual": 5, "sick": 7, "earned": 12},
}


class LeaveApplicationRequest(BaseModel):
    leave_type: LeaveType
    start_date: date
    end_date: date
    reason: str | None = None
    confirmed: bool = False

    @model_validator(mode="after")
    def validate_dates_and_confirmation(self) -> "LeaveApplicationRequest":
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date.")
        if not self.confirmed:
            raise ValueError("Employee confirmation is required to apply for leave.")
        return self


@app.get("/mock-api/employees/{employee_id}/leave-balance")
def get_leave_balance(
    employee_id: str,
    leave_type: LeaveType | None = Query(default=None),
) -> dict[str, str | int | dict[str, int]]:
    balances = _MOCK_LEAVE_BALANCES.get(employee_id)
    if balances is None:
        raise HTTPException(status_code=404, detail="Mock employee was not found.")

    if leave_type is not None:
        return {
            "employee_id": employee_id,
            "leave_type": leave_type,
            "balance": balances[leave_type],
        }

    return {"employee_id": employee_id, "balances": balances}


@app.post("/mock-api/employees/{employee_id}/leave-applications")
def apply_leave(
    employee_id: str,
    application: LeaveApplicationRequest,
) -> dict[str, str | None]:
    if employee_id not in _MOCK_LEAVE_BALANCES:
        raise HTTPException(status_code=404, detail="Mock employee was not found.")

    return {
        "application_id": str(uuid4()),
        "status": "simulated_pending_review",
        "employee_id": employee_id,
        "leave_type": application.leave_type,
        "start_date": application.start_date.isoformat(),
        "end_date": application.end_date.isoformat(),
        "reason": application.reason,
    }
