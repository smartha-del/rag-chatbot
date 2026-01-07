import os
import json
import re
from pathlib import Path

import numpy as np
import faiss
from pypdf import PdfReader
from openai import OpenAI

DATA_DIR = Path("data")
DOCS_DIR = DATA_DIR / "docs"
INDEX_DIR = DATA_DIR / "faiss_index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

META_PATH = INDEX_DIR / "chunks.json"
INDEX_PATH = INDEX_DIR / "index.faiss"

client = OpenAI()

def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append(f"\n\n[Page {i+1}]\n{text}")
    return "\n".join(pages)

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150):
    # simple chunking by characters (good enough to start)
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return chunks

def embed_texts(texts):
    # Embeddings model per OpenAI docs
    # text-embedding-3-small / text-embedding-3-large :contentReference[oaicite:3]{index=3}
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    vectors = np.array([d.embedding for d in resp.data], dtype="float32")
    return vectors

def main():
    pdf_files = list(DOCS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"Put PDFs into: {DOCS_DIR.resolve()}")
        return

    all_chunks = []
    for pdf in pdf_files:
        raw = extract_text_from_pdf(pdf)
        chunks = chunk_text(raw)
        for c in chunks:
            all_chunks.append({
                "text": c,
                "source": pdf.name
            })

    texts = [c["text"] for c in all_chunks]
    vectors = embed_texts(texts)

    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)

    faiss.write_index(index, str(INDEX_PATH))

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"✅ Ingested {len(all_chunks)} chunks from {len(pdf_files)} PDFs")
    print(f"Saved index: {INDEX_PATH}")
    print(f"Saved metadata: {META_PATH}")

if __name__ == "__main__":
    main()
