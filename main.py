from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

OLLAMA = "http://localhost:11434/api/chat"

class ChatRequest(BaseModel):
    message: str

def ask_model(prompt: str) -> str:
    r = requests.post(OLLAMA, json={
        "model": "llama3.1",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    })
    return r.json()["message"]["content"]

@app.post("/chat")
def chat(req: ChatRequest):
    return {"reply": ask_model(req.message)}