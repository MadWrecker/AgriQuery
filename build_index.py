"""Chunk documents, encode them with a Transformer, and build a FAISS index."""
import json, os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INPUT = "output/agriculture_documents_clean.jsonl"
CHUNKS_OUT = "output/chunks.json"
INDEX_OUT = "output/agriquery.faiss"
MODEL_NAME = "intfloat/multilingual-e5-base"

def split_text(text, chunk_words=180, overlap_words=35):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        part = " ".join(words[start:end]).strip()
        if len(part) >= 80:
            chunks.append(part)
        if end == len(words):
            break
        start = end - overlap_words
    return chunks

def main():
    if not os.path.exists(INPUT):
        raise SystemExit(f"Missing {INPUT}. Run python scraper.py first.")
    docs = []
    with open(INPUT, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if item.get("text", "").strip():
                    docs.append(item)
    chunks = []
    for doc in docs:
        for i, part in enumerate(split_text(doc["text"])):
            chunks.append({"chunk_id": f'{doc["id"]}_{i}', "text": part,
                           "source_name": doc["source_name"], "title": doc["title"],
                           "source_url": doc["source_url"], "document_type": doc["document_type"]})
    if not chunks:
        raise SystemExit("No usable text found. Inspect the scraped JSONL file.")
    print(f"Encoding {len(chunks)} chunks with {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(["passage: " + c["text"] for c in chunks],
                           normalize_embeddings=True, show_progress_bar=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    os.makedirs("output", exist_ok=True)
    faiss.write_index(index, INDEX_OUT)
    with open(CHUNKS_OUT, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"Done. Index: {INDEX_OUT}; metadata: {CHUNKS_OUT}")

if __name__ == "__main__":
    main()
