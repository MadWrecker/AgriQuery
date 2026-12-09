
"""AgriQuery - Semantic Retrieval using E5 and FAISS"""

import json
import os
import sys
from functools import lru_cache

import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-base"


@lru_cache(maxsize=1)
def load_assets():
    if not (
        os.path.exists("output/agriquery.faiss")
        and os.path.exists("output/chunks.json")
    ):
        raise SystemExit(
            "Index files missing. Run python build_index.py first."
        )

    index = faiss.read_index("output/agriquery.faiss")

    with open("output/chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    return index, chunks


@lru_cache(maxsize=1)
def load_model():
    print("Loading E5 embedding model...")
    return SentenceTransformer(MODEL_NAME)


def search(question, top_k=5):
    if not question.strip():
        return []

    index, chunks = load_assets()
    model = load_model()

    vector = model.encode(
        ["query: " + question],
        normalize_embeddings=True
    )

    scores, ids = index.search(
        vector.astype("float32"),
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue

        item = dict(chunks[int(idx)])
        item["similarity"] = float(score)
        results.append(item)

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
