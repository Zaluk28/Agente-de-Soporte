from pydantic import BaseModel


class ChatRequest(BaseModel):
    session_id: str = "demo"
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
