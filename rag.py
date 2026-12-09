
"""
AgriQuery - Complete RAG Pipeline

1. Retrieve relevant agricultural passages using E5 + FAISS.
2. Generate an answer using Qwen2.5.
"""

import sys

from retrieve import search
from generate import AgriQueryGenerator


def main():

    question = " ".join(sys.argv[1:]).strip()

    if not question:
        question = input(
            "\nAsk an agricultural question: "
        ).strip()

    if not question:
        print("Please enter a question.")
        return

    print("\nSelect response language:")
    print("1. English")
    print("2. Malayalam")

    choice = input("Enter choice (1/2): ").strip()

    language = "Malayalam" if choice == "2" else "English"

    print("\nRetrieving agricultural information...")

    # Step 1: Retrieve passages from FAISS.
    retrieved_documents = search(
        question,
        top_k=3
    )

    if not retrieved_documents:
        print("\nNo relevant documents found.")
        return

    print(f"\nRetrieved {len(retrieved_documents)} passages.")

    # Display retrieved sources.
    for i, document in enumerate(
        retrieved_documents, start=1
    ):
        print(f"\nSource {i}: {document['title']}")
        print(f"Similarity: {document['similarity']:.3f}")
        print(f"URL: {document['source_url']}")

    # Step 2: Load the generation model.
    generator = AgriQueryGenerator()

    # Step 3: Generate an answer.
    print("\nGenerating agricultural answer...")

    answer = generator.generate_answer(
        question,
        retrieved_documents,
        language=language
    )

    # Step 4: Display the final answer.
    print("\n" + "=" * 60)
    print("AGRIQUERY ANSWER")
    print("=" * 60)

    print(answer)

    print("\n" + "=" * 60)
    print("SOURCES")
    print("=" * 60)

    for i, document in enumerate(
        retrieved_documents, start=1
    ):
        print(f"[{i}] {document['title']}")
        print(document["source_url"])


if __name__ == "__main__":
    main()

