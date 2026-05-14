import os
from pathlib import Path
from typing import TypedDict

import requests
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = ROOT / "knowledge"


class OllamaLocalEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.model = os.getenv("OLLAMA_EMBEDDING_MODEL", "embeddinggemma")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["embeddings"]


class SupportState(TypedDict):
    question: str
    session_id: str
    history: list[BaseMessage]
    context: str
    sources: list[str]
    tool_result: str
    answer: str


@tool
def consultar_servicio_cmsd(consulta: str) -> str:
    """Consulta datos operativos simulados del CMSD: horarios, contacto y expedientes de ejemplo."""
    text = consulta.lower()
    if "exp-2026-001" in text:
        return "EXP-2026-001: constancia de residencia aprobada. Disponible para descarga en el portal."
    if "exp-2026-002" in text:
        return "EXP-2026-002: registro de negocio pendiente por solvencia municipal."
    if "horario" in text or "atienden" in text or "abren" in text:
        return "Horario: sede central de lunes a viernes de 8:00 a 16:00; kiosco digital de lunes a sábado de 8:00 a 18:00."
    if "teléfono" in text or "telefono" in text or "correo" in text or "contacto" in text:
        return "Contacto: teléfono 1550 y correo ayuda@cmsd.local."
    return "La tool no encontró un dato operativo específico para esa consulta."


class SupportAgent:
    def __init__(self) -> None:
        self._vectorstore: FAISS | None = None
        self._graph = self._build_graph()
        self._memory: dict[str, list[BaseMessage]] = {}

    def ask(self, session_id: str, question: str) -> dict:
        history = self._memory.get(session_id, [])
        state = self._graph.invoke(
            {
                "question": question,
                "session_id": session_id,
                "history": history,
                "context": "",
                "sources": [],
                "tool_result": "",
                "answer": "",
            }
        )
        self._memory[session_id] = [
            *history,
            HumanMessage(content=question),
            AIMessage(content=state["answer"]),
        ][-10:]
        return {"answer": state["answer"], "sources": state["sources"]}

    def _build_graph(self):
        graph = StateGraph(SupportState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("use_tool", self._use_tool)
        graph.add_node("generate", self._generate)
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "use_tool")
        graph.add_edge("use_tool", "generate")
        graph.add_edge("generate", END)
        return graph.compile()

    def _load_vectorstore(self) -> FAISS:
        if self._vectorstore:
            return self._vectorstore

        docs: list[Document] = []
        for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
            docs.append(
                Document(
                    page_content=path.read_text(encoding="utf-8"),
                    metadata={"source": path.name},
                )
            )

        splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
        chunks = splitter.split_documents(docs)
        if os.getenv("LLM_PROVIDER", "openai").lower() == "ollama":
            embeddings = OllamaLocalEmbeddings()
        else:
            embeddings = OpenAIEmbeddings(
                model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
            )
        self._vectorstore = FAISS.from_documents(chunks, embeddings)
        return self._vectorstore

    def _retrieve(self, state: SupportState) -> SupportState:
        vectorstore = self._load_vectorstore()
        docs = vectorstore.similarity_search(state["question"], k=4)
        context_blocks = []
        sources = []
        for index, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "documento")
            sources.append(source)
            context_blocks.append(f"[Fuente {index}: {source}]\n{doc.page_content}")
        return {**state, "context": "\n\n".join(context_blocks), "sources": sorted(set(sources))}

    def _use_tool(self, state: SupportState) -> SupportState:
        tool_result = consultar_servicio_cmsd.invoke({"consulta": state["question"]})
        return {**state, "tool_result": tool_result}

    def _generate(self, state: SupportState) -> SupportState:
        if os.getenv("LLM_PROVIDER", "openai").lower() == "ollama":
            return self._generate_with_ollama(state)

        llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.2,
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Eres el agente de soporte del Centro Municipal de Servicios Digitales. "
                    "Responde en español claro, breve y amable. Usa solo el contexto recuperado, "
                    "la memoria de conversación y el resultado de la tool. Si la pregunta está "
                    "fuera del dominio municipal del CMSD o no hay información suficiente, dilo "
                    "sin inventar. Cuando sea útil, menciona la fuente por nombre.",
                ),
                (
                    "human",
                    "Historial reciente:\n{history}\n\n"
                    "Contexto recuperado por RAG:\n{context}\n\n"
                    "Resultado de tool:\n{tool_result}\n\n"
                    "Pregunta actual: {question}",
                ),
            ]
        )
        history_text = "\n".join(
            f"{'Usuario' if isinstance(msg, HumanMessage) else 'Agente'}: {msg.content}"
            for msg in state["history"][-8:]
        )
        response = (prompt | llm).invoke(
            {
                "history": history_text or "Sin historial previo.",
                "context": state["context"],
                "tool_result": state["tool_result"],
                "question": state["question"],
            }
        )
        return {**state, "answer": response.content}

    def _generate_with_ollama(self, state: SupportState) -> SupportState:
        history_text = "\n".join(
            f"{'Usuario' if isinstance(msg, HumanMessage) else 'Agente'}: {msg.content}"
            for msg in state["history"][-8:]
        )
        system = (
            "Eres el agente de soporte del Centro Municipal de Servicios Digitales. "
            "Responde en español claro, breve y amable. Usa solo el contexto recuperado, "
            "la memoria de conversación y el resultado de la tool. Si la pregunta está "
            "fuera del dominio municipal del CMSD o no hay información suficiente, dilo "
            "sin inventar. Cuando sea útil, menciona la fuente por nombre."
        )
        user = (
            f"Historial reciente:\n{history_text or 'Sin historial previo.'}\n\n"
            f"Contexto recuperado por RAG:\n{state['context']}\n\n"
            f"Resultado de tool:\n{state['tool_result']}\n\n"
            f"Pregunta actual: {state['question']}"
        )
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        response = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=180,
        )
        response.raise_for_status()
        return {**state, "answer": response.json()["message"]["content"]}


support_agent = SupportAgent()
