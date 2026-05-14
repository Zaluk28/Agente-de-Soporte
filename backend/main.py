import os

from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.agent import support_agent
from backend.models import ChatRequest, ChatResponse

app = FastAPI(title="Agente de Soporte CMSD")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=400,
            detail="Falta configurar OPENAI_API_KEY. Crea un archivo .env a partir de .env.example y coloca tu API key.",
        )
    try:
        result = support_agent.ask(request.session_id, request.message)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Error al ejecutar el agente: {type(exc).__name__}: {exc}",
        ) from exc
    return ChatResponse(answer=result["answer"], sources=result["sources"])


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
