# Agente de soporte con RAG

Proyecto sencillo y funcional de un agente de soporte embebido en una página web simulada del **Centro Municipal de Servicios Digitales (CMSD)**.

Incluye:

- Página web institucional simulada.
- Widget de chat en la esquina inferior derecha.
- Base de conocimiento propia en `knowledge/`.
- Chunking con `RecursiveCharacterTextSplitter`.
- Embeddings con OpenAI.
- Vector store FAISS.
- Retrieval antes de responder.
- LLM con LangChain.
- Flujo con estado usando LangGraph.
- Memoria conversacional básica por `session_id`.
- Tool local `consultar_servicio_cmsd` para horarios, contacto y expedientes de ejemplo.

## Estructura

```text
backend/
  agent.py        # RAG, LangGraph, memoria y tool
  main.py         # API FastAPI y archivos estáticos
  models.py       # Modelos de request/response
frontend/
  index.html      # Página simulada
  styles.css      # Estilos del sitio y chat
  script.js       # Lógica del widget
knowledge/
  site.md
  faq.md
  reglamento.md
```

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

### Opción con OpenAI

```env
OPENAI_API_KEY=tu_api_key
```

### Opción gratis con Ollama local

Instala Ollama desde `https://ollama.com/download` y descarga dos modelos:

```bash
ollama pull llama3.2:3b
ollama pull embeddinggemma
```

Luego deja tu `.env` así:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
OLLAMA_EMBEDDING_MODEL=embeddinggemma
```

Con esta opción no necesitas saldo de OpenAI. El rendimiento depende de tu computadora.

## Ejecutar

```bash
uvicorn backend.main:app --reload
```

En Windows también puedes usar:

```bash
start_server.cmd
```

Abre:

```text
http://127.0.0.1:8000
```

## Casos de prueba

Pregunta sobre contenido del sitio:

```text
¿Cuál es el horario de atención de la sede central?
```

Pregunta sobre documentos o normativa:

```text
¿Qué dice el reglamento si entrego documentos incompletos?
```

Pregunta de seguimiento con memoria:

```text
¿Y cuánto tarda ese trámite?
```

Tool de expediente:

```text
Consulta el expediente EXP-2026-001
```

Pregunta fuera de dominio:

```text
¿Quién ganó la final del mundial?
```

El agente debe indicar que esa pregunta está fuera del dominio del CMSD y no inventar información.
