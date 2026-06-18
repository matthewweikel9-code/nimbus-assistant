import os
import secrets
import requests
import chromadb
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()  # reads TAVILY_API_KEY from a local .env file (kept out of git)

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

OLLAMA_CHAT = "http://localhost:11434/api/chat"
OLLAMA_EMBED = "http://localhost:11434/api/embed"
MODEL = "llama3.1"

# Connect to the vector database that ingest.py created
collection = chromadb.PersistentClient(path="./chroma_db").get_or_create_collection("nimbus")

class ChatRequest(BaseModel):
    message: str

def embed(text: str):
    r = requests.post(OLLAMA_EMBED, json={"model": "nomic-embed-text", "input": text})
    data = r.json()
    if data.get("embeddings"):
        return data["embeddings"][0]
    if data.get("embedding"):
        return data["embedding"]
    raise RuntimeError(f"No embedding returned. Ollama said: {data}")

def retrieve(question: str, k: int = 8):
    results = collection.query(query_embeddings=[embed(question)], n_results=k)
    docs = results.get("documents") or [[]]
    return docs[0]

# ----------------------------------------------------------------------------
# TOOLS — each is just a Python function the model is allowed to call.
# ----------------------------------------------------------------------------

def search_documents(query: str) -> str:
    """Search the user's personal cloud-certification study documents (RAG)."""
    chunks = retrieve(query)
    return "\n\n".join(chunks) if chunks else "No relevant documents found."

def search_web(query: str) -> str:
    """Search the live internet via the Tavily API for current/recent info."""
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "Web search is unavailable: TAVILY_API_KEY is not set."
    try:
        r = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": api_key, "query": query, "max_results": 3},
            timeout=20,
        )
        results = r.json().get("results", [])
    except Exception as e:
        return f"Web search failed: {e}"
    if not results:
        return "No web results found."
    return "\n\n".join(f"{x.get('title', '')}: {x.get('content', '')}" for x in results)

# The "menu" we hand the model so it knows which tools exist and when to use them.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Search the user's personal AWS and Azure cloud-certification study "
                "notes. Use this for any question about cloud concepts, services, or "
                "exam material that is likely covered in their documents."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the live internet for current events, recent news, prices, "
                "or anything that would NOT be in the user's static study documents."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."}
                },
                "required": ["query"],
            },
        },
    },
]

AVAILABLE_TOOLS = {
    "search_documents": search_documents,
    "search_web": search_web,
}

SYSTEM_PROMPT = (
    "You are NIMBUS, a sharp, concise AI assistant.\n\n"
    "Tools:\n"
    "- search_documents: the user's AWS/Azure cloud certification study notes.\n"
    "- search_web: the live internet for current or recent information.\n\n"
    "Routing:\n"
    "- Cloud concepts, services, or exam topics -> call search_documents first.\n"
    "- Current events, news, prices, or anything not in static notes -> call search_web.\n"
    "- Simple general knowledge you already know -> answer directly, no tools.\n\n"
    "Style rules (important):\n"
    "- Lead with the answer in the first sentence. No preamble, no filler.\n"
    "- Never narrate your process. Do NOT say 'based on the context', 'the search "
    "results', 'the documents', or mention which tool you used.\n"
    "- Be brief. Use clean Markdown: short paragraphs, bullets for lists, bold for key terms.\n"
    "- If the answer isn't in your notes, say so in one short sentence and stop."
)

def run_agent(user_message: str, max_steps: int = 5) -> str:
    """Tool-calling loop: the model decides which tool (if any) to call."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    last = {}
    for _ in range(max_steps):
        r = requests.post(OLLAMA_CHAT, json={
            "model": MODEL,
            "messages": messages,
            "tools": TOOLS,
            "stream": False,
        })
        last = r.json().get("message", {})
        tool_calls = last.get("tool_calls")
        if not tool_calls:
            return last.get("content", "")
        # Record the assistant's tool request, then run each requested tool.
        messages.append(last)
        for call in tool_calls:
            fn = call["function"]["name"]
            args = call["function"].get("arguments", {}) or {}
            result = (
                AVAILABLE_TOOLS[fn](**args)
                if fn in AVAILABLE_TOOLS
                else f"Unknown tool: {fn}"
            )
            messages.append({"role": "tool", "content": str(result)})
    return last.get("content", "I wasn't able to complete that request.")

security = HTTPBasic(auto_error=False)

def require_auth(credentials: HTTPBasicCredentials = Depends(security)):
    """HTTP Basic auth. Active only when DEMO_PASSWORD is set in .env; otherwise open."""
    expected_user = os.environ.get("DEMO_USER", "admin")
    expected_pw = os.environ.get("DEMO_PASSWORD", "")
    if not expected_pw:
        return  # no password configured -> open (local dev)
    valid = (
        credentials is not None
        and secrets.compare_digest(credentials.username, expected_user)
        and secrets.compare_digest(credentials.password, expected_pw)
    )
    if not valid:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )

@app.post("/chat")
def chat(req: ChatRequest, _: None = Depends(require_auth)):
    return {"reply": run_agent(req.message)}

@app.get("/")
def home(_: None = Depends(require_auth)):
    # Serve the NIMBUS UI so the whole app lives at one address (works over a tunnel).
    return FileResponse("index.html")