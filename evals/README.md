# Atlas Enterprise AI — RAG Evaluation Suite (`evals/`)

Standalone, **$0-cost** evaluation harness measuring both retrieval quality (**Dense `pgvector` vs. Hybrid `pgvector + tsvector RRF`**) and end-to-end grounded generation over `CAM-Employee-Handbook.pdf`.

## Dataset (`golden_dataset.json`)

**36 queries** organized into four slices:
- `semantic` (`14`): Natural-language policy questions where user phrasing differs from handbook wording.
- `lexical_numeric` (`10`): Exact acronyms (`GRC`, `GT`, `MT`, `EL`/`SL`/`CL`), statutory citations, and exact monetary/numeric limits designed to stress-test sparse lexical recall.
- `multi_evidence` (`6`): Synthesis questions requiring `2` distinct clauses across the handbook (`Recall@K`).
- `unanswerable` (`6`): Out-of-scope questions testing grounded **Abstention Accuracy** and **HITL Escalation Rate** (`max_similarity_score < 0.40`).

## Metrics Computed

- **Precision@K**, **Recall@K**, **MRR** (computed over answerable queries using portable keyword/filename evidence matching).
- **Faithfulness** & **Answer Relevance** (`[0..1]`): deterministic token/numeric/embedding scorer (`--judge heuristic`, zero extra LLM calls) plus optional Gemini LLM-as-Judge (`--judge llm|both`), always evaluated against the **exact `MAX_CHUNK_CHARS`-bounded context** (`800` chars default) passed by `app/rag/generator.py`.
- **Unanswerable Governance:** Abstention Accuracy and HITL Escalation Rate (`score < HITL_CONFIDENCE_THRESHOLD`).

## Running Evaluations

```bash
# 1. Compare Dense-only vs. Hybrid+RRF retrieval (zero Gemini LLM calls)
python -m evals.run_eval --mode retrieval --compare-modes

# 2. Full end-to-end RAG evaluation with deterministic Faithfulness & Answer Relevance
python -m evals.run_eval --mode full --judge heuristic --delay 4.5

# 3. Optional LLM-as-Judge rubric on a subset
python -m evals.run_eval --mode full --judge both --limit 10 --delay 8.0
```

Reports are written to `evals/reports/` (gitignored).
