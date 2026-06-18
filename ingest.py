import os, glob, requests, chromadb
from pypdf import PdfReader

OLLAMA_EMBED = "http://localhost:11434/api/embed"

def embed(text: str):
    r = requests.post(OLLAMA_EMBED, json={"model": "nomic-embed-text", "input": text})
    data = r.json()
    if data.get("embeddings"):
        return data["embeddings"][0]
    if data.get("embedding"):
        return data["embedding"]
    raise RuntimeError(f"No embedding returned. Ollama said: {data}")

def load_text(path: str) -> str:
    if path.lower().endswith(".pdf"):
        return "\n".join((page.extract_text() or "") for page in PdfReader(path).pages)
    with open(path, encoding="utf-8") as f:
        return f.read()

def chunk(text: str, size: int = 800, overlap: int = 100):
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i+size])
        i += size - overlap
    return [c.strip() for c in out if c.strip()]

collection = chromadb.PersistentClient(path="./chroma_db").get_or_create_collection("nimbus")

doc_id = 0
for path in glob.glob("docs/**/*", recursive=True):
    if not os.path.isfile(path):
        continue
    print("Ingesting:", path)
    for c in chunk(load_text(path)):
        collection.add(documents=[c], embeddings=[embed(c)], ids=[f"chunk-{doc_id}"])
        doc_id += 1
print(f"Done. Stored {doc_id} chunks.")