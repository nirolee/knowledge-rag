"""RAG 语义检索模块（ChromaDB + bge-zh embedding）。
与 knowledge_server.py 同目录；SQLite 是源头真相，向量索引为派生物，可重建。

用法:
  python3 rag.py build              # 全量重建向量索引（首次会下载 embedding 模型）
  python3 rag.py search "<query>"   # 命令行测试语义检索
"""
import os
import re
import sqlite3
from pathlib import Path

# 国内镜像 + 关闭 Xet/CAS（新后端会绕过镜像在国内超时），避免模型下不下来
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

BASE = Path(__file__).parent
DB_PATH = BASE / "knowledge.db"
CHROMA_PATH = str(BASE / "chroma")
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# bge-zh 检索建议给「查询」加指令前缀（passage 不加）
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

_model = None
_col = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_collection():
    global _col
    if _col is None:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _col = client.get_or_create_collection(
            "knowledge", metadata={"hnsw:space": "cosine"}
        )
    return _col


def _embed(texts):
    return get_model().encode(texts, normalize_embeddings=True).tolist()


def chunk(text, size=400, overlap=50):
    """按段落切块；超长段落滑窗切；短段落合并到 ~size。"""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(p) > size:
            if cur:
                chunks.append(cur)
                cur = ""
            for i in range(0, len(p), size - overlap):
                chunks.append(p[i:i + size])
        elif len(cur) + len(p) + 2 <= size:
            cur = (cur + "\n\n" + p) if cur else p
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def _all_rows():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT category, key, value FROM knowledge").fetchall()
    conn.close()
    return rows


def _ids_docs_metas(category, key, value):
    cs = chunk(value)
    ids = [f"{category}/{key}#{i}" for i in range(len(cs))]
    metas = [{"category": category, "key": key} for _ in cs]
    return ids, cs, metas


def build_index():
    """全量重建：清空 collection → 重新切块嵌入。"""
    col = get_collection()
    existing = col.get()
    if existing.get("ids"):
        col.delete(ids=existing["ids"])
    ids, docs, metas = [], [], []
    for r in _all_rows():
        i, d, m = _ids_docs_metas(r["category"], r["key"], r["value"])
        ids += i
        docs += d
        metas += m
    if not ids:
        return 0
    B = 64
    for s in range(0, len(ids), B):
        col.upsert(
            ids=ids[s:s + B],
            documents=docs[s:s + B],
            embeddings=_embed(docs[s:s + B]),
            metadatas=metas[s:s + B],
        )
    return len(ids)


def delete_entry(category, key):
    col = get_collection()
    try:
        col.delete(where={"$and": [{"category": {"$eq": category}},
                                   {"key": {"$eq": key}}]})
    except Exception:
        pass
    _invalidate_bm25()


def upsert_entry(category, key, value):
    """单条增量同步（供 add_knowledge 调用）。"""
    delete_entry(category, key)
    ids, docs, metas = _ids_docs_metas(category, key, value)
    if ids:
        get_collection().upsert(
            ids=ids, documents=docs, embeddings=_embed(docs), metadatas=metas
        )
    _invalidate_bm25()  # 知识变了，BM25 内存索引下次重建


def search(query, top_k=5):
    col = get_collection()
    q = _embed([QUERY_PREFIX + query])
    res = col.query(query_embeddings=q, n_results=top_k)
    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    if not ids:
        return "（向量索引为空，请先在服务器执行 `python3 rag.py build`）"
    parts = []
    for doc, meta, dist in zip(docs, metas, dists):
        sim = round(1 - float(dist), 3)  # cosine distance → similarity
        preview = doc[:300] + ("..." if len(doc) > 300 else "")
        parts.append(f"[{meta['category']}] {meta['key']} (相似度 {sim}):\n{preview}")
    return f"语义命中 {len(parts)} 条：\n\n" + "\n\n---\n\n".join(parts)


# ─── BM25 关键词通道（in-memory，知识变更后下次重建）───
_bm25 = None
_bm25_ids = None


def _tokenize(text):
    text = (text or "").lower()
    toks = re.findall(r"[a-z0-9_.\-/:]+", text)        # 英文/IP/路径/函数名等精确串
    toks += re.findall(r"[一-鿿]", text)        # 中文按单字
    return toks


def _invalidate_bm25():
    global _bm25
    _bm25 = None


def _get_bm25():
    """从 chroma 里取全部 chunk 文本建 BM25（与向量同一份 chunk 集）。"""
    global _bm25, _bm25_ids
    if _bm25 is None:
        from rank_bm25 import BM25Okapi
        data = get_collection().get()  # ids + documents
        _bm25_ids = data.get("ids", [])
        corpus = [_tokenize(d) for d in data.get("documents", [])]
        _bm25 = BM25Okapi(corpus) if corpus else False
    return _bm25


def _rrf(rank_lists, k=60):
    """Reciprocal Rank Fusion：各通道按名次给分 1/(k+rank)，相加排序。"""
    score = {}
    for rl in rank_lists:
        for rank, cid in enumerate(rl):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda c: score[c], reverse=True)


# ─── reRank（cross-encoder 精排，懒加载，内存较重，按需用）───
_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("BAAI/bge-reranker-base")
    return _reranker


def _fetch(ids):
    if not ids:
        return {}
    got = get_collection().get(ids=ids)
    return {i: (m, d) for i, m, d in
            zip(got["ids"], got["metadatas"], got["documents"])}


def _vec_ids(query, pool):
    vres = get_collection().query(
        query_embeddings=_embed([QUERY_PREFIX + query]), n_results=pool)
    return (vres.get("ids") or [[]])[0]


def _bm_ids(query, pool):
    bm = _get_bm25()
    if not bm:
        return []
    scores = bm.get_scores(_tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [_bm25_ids[i] for i in order[:pool] if scores[i] > 0]


def _candidate_ids(query, pool=20):
    """返回 (融合后的有序 id, 语义集合, 关键词集合)。"""
    vec, bm = _vec_ids(query, pool), _bm_ids(query, pool)
    return _rrf([vec, bm]), set(vec), set(bm)


def _rerank_ids(query, cand, info):
    cand = [i for i in cand if i in info]
    if not cand:
        return []
    scores = get_reranker().predict([(query, info[i][1]) for i in cand])
    return [i for _, i in sorted(zip(scores, cand),
                                 key=lambda x: x[0], reverse=True)]


def _dedup(order, info, k):
    """按 (category,key) 去重，返回有序 [(ek, cid)]。"""
    seen, out = set(), []
    for cid in order:
        if cid not in info:
            continue
        ek = (info[cid][0]["category"], info[cid][0]["key"])
        if ek in seen:
            continue
        seen.add(ek)
        out.append((ek, cid))
        if len(out) >= k:
            break
    return out


def search_keys(query, method="hybrid", k=5, rerank=False, pool=20):
    """评测/内部用：返回去重后的 (category,key) 有序列表。method: bm25|semantic|hybrid"""
    if method == "bm25":
        order = _bm_ids(query, pool)
    elif method == "semantic":
        order = _vec_ids(query, pool)
    else:
        order = _candidate_ids(query, pool)[0]
    if not order:
        return []
    info = _fetch(order[:pool])
    if rerank:
        order = _rerank_ids(query, order[:pool], info)
    return [ek for ek, _ in _dedup(order, info, k)]


def hybrid_search(query, top_k=5, rerank=False, pool=20):
    """关键词(BM25)+语义(向量) RRF 融合，按条目去重；rerank=True 再用 cross-encoder 精排。"""
    order, vset, bset = _candidate_ids(query, pool)
    if not order:
        return f"未找到与 '{query}' 相关的内容"
    info = _fetch(order[:pool])
    if rerank:
        order = _rerank_ids(query, order[:pool], info)
    out = []
    for ek, cid in _dedup(order, info, top_k):
        meta, doc = info[cid]
        src = ("语义+关键词" if cid in vset and cid in bset
               else "语义" if cid in vset else "关键词")
        preview = doc[:300] + ("..." if len(doc) > 300 else "")
        out.append(f"[{meta['category']}] {meta['key']} (来源: {src}):\n{preview}")
    return f"混合命中 {len(out)} 条：\n\n" + "\n\n---\n\n".join(out)


# ─── Postgres + pgvector 后端（Phase 4：HNSW + 一条 SQL 混合检索）───
# 连接串从环境变量读取，不要把密码写进代码：
#   export KB_PG_DSN="host=127.0.0.1 dbname=kbrag user=kb password=***"
PG_DSN = os.environ.get("KB_PG_DSN", "host=127.0.0.1 dbname=kbrag user=kb")


def _pg():
    import psycopg2
    return psycopg2.connect(PG_DSN)


def pg_build_index():
    """从 ChromaDB 把 embedding 迁到 Postgres+pgvector，建 HNSW + trgm 索引。"""
    data = get_collection().get(include=["embeddings", "documents", "metadatas"])
    ids, embs = data["ids"], data["embeddings"]
    docs, metas = data["documents"], data["metadatas"]
    conn = _pg()
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS kb_chunks")
    cur.execute("""CREATE TABLE kb_chunks (
        id text PRIMARY KEY, category text, key text,
        chunk_text text, embedding vector(512))""")
    for i, e, d, m in zip(ids, embs, docs, metas):
        vec = "[" + ",".join(f"{x:.6f}" for x in e) + "]"
        cur.execute("INSERT INTO kb_chunks VALUES (%s,%s,%s,%s,%s::vector)",
                    (i, m["category"], m["key"], d, vec))
    # HNSW（图索引，召回/速度好）；trgm GIN（中文也能做关键词）
    cur.execute("CREATE INDEX ON kb_chunks USING hnsw (embedding vector_cosine_ops)")
    cur.execute("CREATE INDEX ON kb_chunks USING gin (chunk_text gin_trgm_ops)")
    conn.commit()
    n = len(ids)
    cur.close()
    conn.close()
    return n


# 一条 SQL：语义(pgvector <=>) + 关键词(pg_trgm) 双通道，RRF 按条目融合
_PG_SQL = """
WITH vec AS (
  SELECT category, key, chunk_text,
         row_number() OVER (ORDER BY embedding <=> %(q)s::vector) AS r
  FROM kb_chunks ORDER BY embedding <=> %(q)s::vector LIMIT %(pool)s
),
kw AS (
  SELECT category, key, chunk_text,
         row_number() OVER (ORDER BY similarity(chunk_text, %(t)s) DESC) AS r
  FROM kb_chunks ORDER BY similarity(chunk_text, %(t)s) DESC LIMIT %(pool)s
),
u AS (SELECT * FROM vec UNION ALL SELECT * FROM kw),
fused AS (
  SELECT category, key,
         (array_agg(chunk_text ORDER BY r))[1] AS chunk_text,
         SUM(1.0/(60+r)) AS score
  FROM u GROUP BY category, key
)
SELECT category, key, chunk_text, score FROM fused ORDER BY score DESC LIMIT %(k)s
"""


def _pg_fused(query, k, pool):
    qv = "[" + ",".join(f"{x:.6f}" for x in _embed([QUERY_PREFIX + query])[0]) + "]"
    conn = _pg()
    cur = conn.cursor()
    cur.execute(_PG_SQL, {"q": qv, "t": query, "pool": pool, "k": k})
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows  # [(category, key, chunk_text, score)]


def pg_keys(query, k=5, pool=20):
    return [(r[0], r[1]) for r in _pg_fused(query, k, pool)]


def pg_hybrid_search(query, top_k=5, pool=20):
    rows = _pg_fused(query, top_k, pool)
    if not rows:
        return f"未找到与 '{query}' 相关的内容"
    parts = []
    for cat, key, doc, score in rows:
        preview = doc[:300] + ("..." if len(doc) > 300 else "")
        parts.append(f"[{cat}] {key} (score {float(score):.3f}):\n{preview}")
    return f"pgvector 混合命中 {len(parts)} 条：\n\n" + "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        print(f"✅ 索引完成：{build_index()} 个 chunk → {CHROMA_PATH}")
    elif cmd == "pgbuild":
        print(f"✅ pgvector 迁移完成：{pg_build_index()} 行 → Postgres kb_chunks")
    elif cmd == "search" and len(sys.argv) > 2:
        print(search(sys.argv[2]))
    elif cmd == "hybrid" and len(sys.argv) > 2:
        print(hybrid_search(sys.argv[2]))
    elif cmd == "pg" and len(sys.argv) > 2:
        print(pg_hybrid_search(sys.argv[2]))
    else:
        print("用法: python3 rag.py build|pgbuild | search|hybrid|pg <query>")
