from typing import NotRequired, TypedDict

from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str


class RAGState(TypedDict):
    question: str
    context: NotRequired[str]
    answer: NotRequired[str]