# AgriQuery — M.Tech NLP Micro Project

**Project title:** AgriQuery: An Agricultural Question-Answering System using Transformer-Based Semantic Retrieval and RAG.

This starter project is organized around the NLP pipeline: document collection → text preprocessing/chunking → Transformer embeddings → FAISS semantic retrieval → evaluation → question-answering interface.

## What is implemented in this version

- A polite, configurable crawler for public ICAR and Kerala Agricultural University pages and linked PDFs.
- PDF and HTML text extraction, basic cleaning, metadata preservation and deduplication.
- Word-window chunking with overlap.
- Transformer embeddings using `intfloat/multilingual-e5-base`.
- FAISS inner-product search over normalized embeddings (cosine-similarity equivalent).
- A retrieval CLI and a minimal Streamlit retrieval interface.
- A small starter evaluation set and a keyword-based smoke-test script.

**Important:** The current app is a semantic-retrieval prototype. It does not yet generate LLM answers. Validate retrieval first, then add a generation model that receives only the retrieved context and cites the source documents. RAG is the overall retrieval-plus-generation architecture; the Transformer encoder creates semantic embeddings.

## 1. Environment setup (Windows)

Use Python 3.10–3.12 for the smoothest compatibility with PyTorch, FAISS and Sentence Transformers.

```powershell
cd AgriQuery_NLP_Micro_Project
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## 2. Configure and collect documents

1. Open `config.json`.
2. Replace the example User-Agent contact with a real project contact.
3. Keep crawl limits low initially.
4. Review the websites' terms and robots.txt; do not bypass access controls.

Run:

```bash
python scraper.py
```

Expected output: `output/agriculture_documents.jsonl`

Open this JSONL file and inspect the text. Delete irrelevant or low-quality pages before indexing. The crawler is a starter tool, not a guarantee that all site content can be accessed or extracted correctly.

## 3. Build the Transformer + FAISS index

```bash
python build_index.py
```

The first run downloads the multilingual E5 model and may take time. It creates:

- `output/chunks.json` — text chunks and source metadata.
- `output/agriquery.faiss` — vector index.

For E5, document passages use the `passage:` prefix and user questions use the `query:` prefix. The vectors are normalized before FAISS inner-product search.

## 4. Test semantic retrieval

```bash
python retrieve.py "Why are the leaves of paddy plants turning yellow?"
```

Or simply:

```bash
python retrieve.py
```

Inspect whether the top results actually answer the question and whether the source URLs are relevant.

## 5. Run the interface

```bash
streamlit run app.py
```

This interface currently displays retrieved passages and their source links. Do not present it as a completed generative chatbot yet.

## 6. Run the starter evaluation

After building the index:

```bash
python evaluation/evaluate_retrieval.py
```

The included keyword test is only a smoke test. For your report, prepare 30–50 questions and manually label which source passages are relevant. Then calculate Precision@K, Recall@K and Mean Reciprocal Rank (MRR) from those relevance labels.

## Recommended M.Tech experiments

1. TF-IDF vs Transformer embeddings.
2. `all-MiniLM-L6-v2` vs `intfloat/multilingual-e5-base`.
3. Different chunk sizes and overlap values.
4. Top-3 vs Top-5 vs Top-10 retrieval.
5. English vs Malayalam query retrieval (only after building and manually checking a Malayalam test set).

Keep the same dataset and test questions across experiments. Report model version, hardware, embedding time, query latency and retrieval metrics.

## Next development milestone: grounded answer generation

After retrieval works reliably, add an LLM stage:

`Question → retrieve top passages → construct prompt with passages → LLM generates answer → display citations`

The prompt should instruct the model to answer only from retrieved context, say when the context is insufficient, and never invent pesticide/fertilizer dosages. For a local model, Ollama is one possible option; for a hosted model, use an API key stored in an environment variable, never hard-code it in source files.

## Responsible data use

- Respect website terms, robots.txt, copyright and rate limits.
- Keep source URL, title and publisher metadata with every chunk.
- Treat scraped content as reference material, not automatically verified agronomic advice.
- Avoid definitive diagnosis or chemical dosage recommendations without a trusted, applicable source.
