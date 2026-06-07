# knowledge-rag

Production-grade **RAG retrieval** over a personal knowledge base — built incrementally from naive keyword search to a measured, hybrid, reranked system, then migrated from ChromaDB to **PostgreSQL/pgvector**.

The system powers a [FastMCP](https://github.com/jlowin/fastmcp) memory server (132 entries / ~105K chars, mixed Chinese/English) that an AI agent queries to recall context. The original retrieval was a SQLite `LIKE '%query%'` keyword match — which returns **nothing** for natural-language questions phrased differently from the stored text. This project replaces it with a real retrieval stack and, crucially, **measures every step**.

> Knowledge content is private and not included; this repo is the retrieval engine + evaluation harness.

## Why

Keyword `LIKE` scores **0% Recall@5** on natural-language queries (see eval below). Semantic retrieval is the fix — but "it feels better" isn't engineering. Everything here is driven by a **Recall@K / MRR** eval set.

## Architecture

```
BUILD (offline)   132 entries ──chunk──▶ ~418 chunks ──bge-zh embed──▶ vectors ──▶ ChromaDB / pgvector
QUERY (per call)  question ──same embed──▶ vector ──┐
                  question ──BM25 / pg_trgm──────────┤─▶ RRF fuse ─▶ (optional) cross-encoder reRank ─▶ top-K
                                                     ┘   dedup by entry
```

Four retrieval tools, all live behind the MCP server (kept side-by-side):

| Tool | Channel | Notes |
|---|---|---|
| `search` | keyword `LIKE` | original baseline, kept |
| `semantic_search` | vector (ChromaDB) | embeddings, nearest-neighbor |
| `hybrid_search` | BM25 + vector, RRF | **default**; cross-encoder reRank optional |
| `sql_search` | pgvector + pg_trgm, RRF | the whole hybrid in **one SQL query** |

Add/delete knowledge keeps the vector index in sync via hooks (incremental indexing).

## Evaluation

14 paraphrased queries (deliberately worded differently from the source text), `Recall@K` and `MRR`:

| Method | R@1 | R@3 | R@5 | MRR |
|---|---|---|---|---|
| Keyword `LIKE` (baseline) | 0% | 0% | 0% | 0.000 |
| BM25 | 64% | 64% | 86% | 0.693 |
| Semantic (vector) | 71% | 93% | **100%** | 0.815 |
| Hybrid (BM25 + vector, RRF) | 71% | 86% | **100%** | 0.806 |
| **Hybrid + reRank** | **86%** | 86% | 86% | **0.857** |
| pgvector hybrid (SQL) | 50% | 79% | 93% | 0.667 |
| &nbsp;&nbsp;└ pgvector semantic only | 71% | 93% | 100% | 0.815 |

## Two findings worth more than the code

1. **reRank trades recall for precision.** The cross-encoder pushed `R@1` from 71% → 86% (best MRR), but dropped `R@5` from 100% → 86% — on 2 queries it ranked the right answer *out* of the top-5. So reRank is shipped **opt-in**, not always-on.
2. **The pgvector migration was lossless on the vector side — the keyword channel was the regression.** `pgvector semantic-only` matches ChromaDB exactly (71% / 100% R@5). The SQL-hybrid dropped only because `pg_trgm` (char-trigram similarity) is a cruder keyword signal than BM25 and, fused equally via RRF, *hurt*. Fix: a Chinese FTS parser (`zhparser`/`pg_jieba`) or down-weighting trigram. **Isolating the variable mattered more than the number.**

## Stack

`bge-small-zh-v1.5` (embeddings) · `bge-reranker-base` (cross-encoder) · ChromaDB · `rank_bm25` · Reciprocal Rank Fusion · PostgreSQL 16 + **pgvector** (HNSW, cosine) + **pg_trgm** · FastMCP (SSE) · CPU-only.

## Files

- `rag.py` — the retrieval engine: chunking, embeddings, ChromaDB index, BM25, RRF, reRank, and the pgvector backend (one-SQL hybrid).
- `eval.py` — Recall@K / MRR harness comparing all methods.

## Run

```bash
pip install -r requirements.txt
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1   # CN mirror; classic download path

python3 rag.py build              # chunk + embed → ChromaDB
python3 rag.py hybrid "<query>"   # BM25 + vector hybrid
python3 rag.py pgbuild            # migrate embeddings → Postgres/pgvector (needs KB_PG_DSN)
python3 rag.py pg "<query>"       # one-SQL pgvector hybrid
python3 eval.py                   # Recall@K / MRR comparison
```

Expects a SQLite `knowledge.db` with `knowledge(category, key, value, tags, ...)` as the source of truth; the vector index is a derived, rebuildable artifact.
