import os
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel

from rag import load_store, retrieve, answer
import subprocess
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # we’ll restrict later
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path("data")
DOCS_DIR = DATA_DIR / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


class ChatRequest(BaseModel):
    question: str

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        return {"error": "Only PDF files allowed"}

    save_path = DOCS_DIR / file.filename
    with save_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    # Rebuild index every upload (simple approach)
    subprocess.run(["python", "ingest.py"], check=True)

    return {"status": "uploaded and indexed", "file": file.filename}

@app.post("/chat")
def chat(req: ChatRequest):
    index, chunks = load_store()
    retrieved = retrieve(index, chunks, req.question, k=5)
    response = answer(req.question, retrieved)

    sources = list({c["source"] for c in retrieved})
    return {"answer": response, "sources": sources}
