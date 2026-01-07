import json
from pathlib import Path
import numpy as np
import faiss
from openai import OpenAI

DATA_DIR = Path("data")
INDEX_DIR = DATA_DIR / "faiss_index"
META_PATH = INDEX_DIR / "chunks.json"
INDEX_PATH = INDEX_DIR / "index.faiss"

client = OpenAI()

def embed_query(q: str):
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=[q]
    )
    return np.array(resp.data[0].embedding, dtype="float32")[None, :]

def load_store():
    index = faiss.read_index(str(INDEX_PATH))
    chunks = json.loads(META_PATH.read_text(encoding="utf-8"))
    return index, chunks

def retrieve(index, chunks, query: str, k: int = 5):
    qv = embed_query(query)
    distances, ids = index.search(qv, k)
    results = []
    for idx in ids[0]:
        if idx == -1:
            continue
        results.append(chunks[idx])
    return results

def answer(question: str, retrieved_chunks):
    context = "\n\n---\n\n".join(
        [f"Source: {c['source']}\n{c['text']}" for c in retrieved_chunks]
    )

    prompt = f"""
You are a helpful assistant.
Answer ONLY using the context below.
If the answer is not in the context, say: "I don't have that in the provided documents."

CONTEXT:
{context}

QUESTION:
{question}
"""

    # Responses API is recommended for new projects :contentReference[oaicite:4]{index=4}
    resp = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )
    return resp.output_text

if __name__ == "__main__":
    index, chunks = load_store()
    q = input("Ask a question: ")
    retrieved = retrieve(index, chunks, q, k=5)
    print("\n--- Retrieved sources ---")
    for r in retrieved:
        print(f"- {r['source']}")
    print("\n--- Answer ---")
    print(answer(q, retrieved))
