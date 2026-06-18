from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import chromadb

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

OLLAMA_CHAT = "http://localhost:11434/api/chat"
OLLAMA_EMBED = "http://localhost:11434/api/embed"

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

def retrieve(question: str, k: int = 4):
    results = collection.query(query_embeddings=[embed(question)], n_results=k)
    docs = results.get("documents") or [[]]
    return docs[0]

def ask_model(prompt: str) -> str:
    r = requests.post(OLLAMA_CHAT, json={
        "model": "llama3.1",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    })
    return r.json()["message"]["content"]

@app.post("/chat")
def chat(req: ChatRequest):
    context = "\n\n".join(retrieve(req.message))
    prompt = (
        "Answer the question using the context below. "
        "If the answer isn't in the context, say you don't know based on the documents.\n\n"
        f"Context:\n{context}\n\nQuestion: {req.message}"
    )
    return {"reply": ask_model(prompt)}