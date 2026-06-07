"""检索质量评测：Recall@K / MRR。
对比 关键词LIKE(现状) / BM25 / 语义 / 混合 / 混合+reRank。
查询都用"换句话说"，故意与原文用词不同，模拟真实提问。
用法: python3 eval.py
"""
import sqlite3
from pathlib import Path
import rag

DB = Path(__file__).parent / "knowledge.db"

EVAL = [
    ("怎么把markdown转成微信公众号文章", "md2wechat"),
    ("无头浏览器自动发小红书笔记", "xiaohongshu-mcp-linux"),
    ("远程调试windows上跑的electron桌面程序", "mxpos-electron-cdp-debug"),
    ("linux虚拟机的python环境怎么配", "linux-vm-python-env"),
    ("怎么让网站通过谷歌adsense审核", "adsense-approval-checklist"),
    ("挖低竞争度的seo关键词", "low-competition-keyword-discovery"),
    ("亚马逊页面反爬虫怎么绕过", "amazon-anti-scraping"),
    ("comfyui安装flux2的pulid模型", "comfyui-pulid-flux2-install"),
    ("自建agent接入微信收发消息", "hermes-agent"),
    ("查一家公司的工商信息和联系方式", "qcc-mcp-lookup"),
    ("哥飞的出海做站方法论", "gefei-website-method"),
    ("住宅代理ip在哪买", "residential-proxy-2026"),
    ("塔防小游戏的英雄系统怎么设计", "小游戏TD设计-英雄系统v1"),
    ("把视频自动生成并上传youtube的流程", "youtube-video-pipeline"),
]


def keyword_like(query, k):
    """当前线上 search 的逻辑：整串 LIKE。"""
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    rows = c.execute(
        "SELECT category,key FROM knowledge "
        "WHERE key LIKE ? OR value LIKE ? OR tags LIKE ? "
        "ORDER BY category,key LIMIT ?",
        (f"%{query}%", f"%{query}%", f"%{query}%", k)).fetchall()
    c.close()
    return [(r["category"], r["key"]) for r in rows]


def keys_of(results):
    return [k for (_, k) in results]


def evaluate(method_fn, K=5):
    recall = {1: 0, 3: 0, 5: 0}
    rr = 0.0
    for q, expect in EVAL:
        keys = keys_of(method_fn(q, K))
        rank = keys.index(expect) + 1 if expect in keys else 0
        if rank:
            rr += 1.0 / rank
            for kk in (1, 3, 5):
                if rank <= kk:
                    recall[kk] += 1
    n = len(EVAL)
    return {"R@1": recall[1] / n, "R@3": recall[3] / n,
            "R@5": recall[5] / n, "MRR": rr / n}


METHODS = [
    ("关键词LIKE(现状)", lambda q, k: keyword_like(q, k)),
    ("BM25",            lambda q, k: rag.search_keys(q, "bm25", k)),
    ("语义向量",         lambda q, k: rag.search_keys(q, "semantic", k)),
    ("混合(BM25+向量)",  lambda q, k: rag.search_keys(q, "hybrid", k)),
    ("混合+reRank",      lambda q, k: rag.search_keys(q, "hybrid", k, rerank=True)),
    ("pgvector混合(SQL)", lambda q, k: rag.pg_keys(q, k)),
]

if __name__ == "__main__":
    print(f"评测集 {len(EVAL)} 条查询（均为'换句话说'，与原文用词不同）\n")
    print(f"{'方法':<16}{'R@1':>8}{'R@3':>8}{'R@5':>8}{'MRR':>9}")
    print("-" * 49)
    for name, fn in METHODS:
        m = evaluate(fn)
        print(f"{name:<16}{m['R@1']*100:>7.0f}%{m['R@3']*100:>7.0f}%"
              f"{m['R@5']*100:>7.0f}%{m['MRR']:>9.3f}")
