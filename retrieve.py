
"""AgriQuery - Semantic Retrieval using E5 and FAISS"""

import json
import os
import sys
from functools import lru_cache

import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-base"


@lru_cache(maxsize=1)

@lru_cache(maxsize=1)
def load_assets():

    from pathlib import Path

    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / "output"

    index_path = output_dir / "agriquery.faiss"
    chunks_path = output_dir / "chunks.json"

    print("[AgriQuery] Checking asset directory:", output_dir, flush=True)

    print("[AgriQuery] Checking FAISS index...", flush=True)

    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {index_path}"
        )

    print(
        f"[AgriQuery] FAISS file size: "
        f"{index_path.stat().st_size / (1024 * 1024):.2f} MB",
        flush=True
    )

    print("[AgriQuery] Checking chunks JSON...", flush=True)

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}"
        )

    print(
        f"[AgriQuery] JSON file size: "
        f"{chunks_path.stat().st_size / (1024 * 1024):.2f} MB",
        flush=True
    )

    print("[AgriQuery] Reading FAISS index...", flush=True)

    index = faiss.read_index(str(index_path))

    print(
        f"[AgriQuery] FAISS index loaded. Vectors: {index.ntotal}",
        flush=True
    )

    print("[AgriQuery] Reading chunks JSON...", flush=True)

    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)

    print(
        f"[AgriQuery] Chunks loaded: {len(chunks)}",
        flush=True
    )

    if index.ntotal != len(chunks):
        raise ValueError(
            f"FAISS contains {index.ntotal} vectors, "
            f"but chunks.json contains {len(chunks)} chunks."
        )

    return index, chunks



@lru_cache(maxsize=1)
def load_model():
    print("Loading E5 embedding model...")
    return SentenceTransformer(MODEL_NAME)



def search(question, top_k=5):

    if not question.strip():
        return []

    print("[AgriQuery] Step 1: Loading FAISS assets...", flush=True)

    index, chunks = load_assets()

    print(
        f"[AgriQuery] FAISS loaded. Documents: {len(chunks)}",
        flush=True
    )

    print("[AgriQuery] Step 2: Loading E5 model...", flush=True)

    model = load_model()

    print("[AgriQuery] Step 3: Generating question embedding...", flush=True)

    vector = model.encode(
        ["query: " + question],
        normalize_embeddings=True,
        show_progress_bar=False
    )

    print("[AgriQuery] Step 4: Searching FAISS...", flush=True)

    vector = vector.astype("float32")

    scores, ids = index.search(
        vector,
        min(top_k, index.ntotal)
    )

    print("[AgriQuery] Step 5: Preparing results...", flush=True)

    results = []

    for score, idx in zip(scores[0], ids[0]):

        if idx < 0 or idx >= len(chunks):
            continue

        item = dict(chunks[int(idx)])
        item["similarity"] = float(score)

        results.append(item)

    print(
        f"[AgriQuery] Retrieval completed: {len(results)} results",
        flush=True
    )

    return results



def main():
    question = " ".join(sys.argv[1:]).strip()

    if not question:
        question = input("Ask an agriculture question: ").strip()

    if not question:
        raise SystemExit("Please enter a question.")

    for rank, item in enumerate(search(question), start=1):
        print(f"\n[{rank}] Similarity: {item['similarity']:.3f}")
        print(f"Source: {item['source_name']} | {item['title']}")
        print(f"URL: {item['source_url']}")
        print(item["text"][:1200])


if __name__ == "__main__":
    main()
