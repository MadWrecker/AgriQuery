
import json
import os

INPUT_FILE = "output/agriculture_documents.jsonl"
OUTPUT_FILE = "output/agriculture_documents_clean.jsonl"

# Keep the actual agricultural farm advisory PDF.
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    documents = [json.loads(line) for line in f if line.strip()]

clean_documents = []

for doc in documents:
    title = doc.get("title", "").lower()
    url = doc.get("source_url", "").lower()
    text = doc.get("text", "").strip()

    if "farm_advisory.pdf" in url and len(text) >= 100:
        clean_documents.append(doc)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for doc in clean_documents:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

print("Original documents:", len(documents))
print("Agricultural documents retained:", len(clean_documents))
print("Saved to:", OUTPUT_FILE)
