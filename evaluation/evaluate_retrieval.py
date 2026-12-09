"""Simple keyword-based smoke-test for retrieval; replace labels with a human-judged gold set."""
import json
from pathlib import Path
from retrieve import search

TEST_FILE = Path("evaluation/test_questions.json")

def main():
    tests = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    hits = 0
    reciprocal_ranks = []
    for test in tests:
        results = search(test["question"], top_k=5)
        keywords = [k.lower() for k in test["expected_source_keywords"]]
        rank_hit = None
        for rank, result in enumerate(results, 1):
            content = (result["text"] + " " + result["title"]).lower()
            if any(keyword in content for keyword in keywords):
                rank_hit = rank
                break
        if rank_hit is not None:
            hits += 1
            reciprocal_ranks.append(1 / rank_hit)
        else:
            reciprocal_ranks.append(0)
        print(f"{test['question']} -> first keyword hit rank: {rank_hit}")
    print(f"Keyword-hit@5: {hits / len(tests):.3f}")
    print(f"Approximate MRR: {sum(reciprocal_ranks) / len(reciprocal_ranks):.3f}")
    print("Note: This is a rough smoke test, not a valid final evaluation. Create manually judged relevance labels.")

if __name__ == "__main__":
    main()
