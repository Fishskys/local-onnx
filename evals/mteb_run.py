#!/usr/bin/env python3
"""MTEB v2 评测器（英文 / 多语言子集），读 evals/datasets/ 本地数据，走 HTTP 调 local-onnx。

任务类型：
  STS      -> Spearman(cos, score)
  Retrieval-> NDCG@10（queries 排序全量 corpus；可用 --rq 限制查询数，保持 corpus 完整）

分组：
  eng_sts      英文 STS：STS12/13/14/15/16, STSBenchmark, SICK-R, BIOSSES
  eng_retr     英文检索：SciFact, NFCorpus, ArguAna
  multi        多语言：STS22.v2(按语言)、STS17(语言对)、STS-B 平行(10 语)

用法：
  python mteb_run.py --model BAAI/bge-small-zh-v1.5 --group eng_sts --out out/bge_eng_sts.json
"""
from __future__ import annotations
import argparse, gzip, json, math, os, time
import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "datasets")
API = os.environ.get("LE_API", "http://127.0.0.1:8091")
KEY = os.environ.get("LE_KEY", "")
BATCH = int(os.environ.get("EMB_BATCH", "8"))

ENG_STS = ["sts12", "sts13", "sts14", "sts15", "sts16", "stsbenchmark", "sickr", "biosses"]
ENG_RETR = ["scifact", "nfcorpus", "arguana"]
STS17_PAIRS = ["ar-ar", "en-ar", "en-de", "en-en", "en-tr", "es-en", "es-es", "fr-en", "it-en", "ko-ko", "nl-en"]
STSB_LANGS = ["en", "zh", "es", "fr", "de", "it", "nl", "pl", "pt", "ru"]


# ---------------- embedding over HTTP ----------------
def embed_texts(texts, model, cache):
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        r = requests.post(f"{API}/v1/embeddings", json={"input": chunk, "model": model},
                          headers={"Authorization": f"Bearer {KEY}"} if KEY else {}, timeout=600)
        r.raise_for_status()
        for t, v in zip(chunk, (item['embedding'] for item in r.json()['data']), strict=True):
            cache[t] = np.asarray(v, dtype=np.float32)
    return cache


def _norm(m):
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


def pair_cos(df, model, cache, c1="sentence1", c2="sentence2"):
    embed_texts(list(df[c1]) + list(df[c2]), model, cache)
    a = _norm(np.stack([cache[t] for t in df[c1]])); b = _norm(np.stack([cache[t] for t in df[c2]]))
    return (a * b).sum(axis=1)


def spearman(x, y):
    from scipy.stats import spearmanr
    v = spearmanr(x, y).correlation
    return None if v is None or np.isnan(v) else float(v)


# ---------------- loaders ----------------
def read_jsonl_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f])


def sample(df, limit):
    if limit and len(df) > limit:
        return df.sample(n=limit, random_state=42).reset_index(drop=True)
    return df


# ---------------- tasks ----------------
def run_sts(name, df, model, cache, limit):
    df = sample(df[["sentence1", "sentence2", "score"]].dropna(), limit)
    sims = pair_cos(df, model, cache)
    return {"task": name, "type": "sts", "metric": "spearman", "n": len(df),
            "score": spearman(sims, df["score"].astype(float).values)}


def run_retrieval(name, model, cache, rq_limit, corpus_n=None):
    d = os.path.join(DATA, name)
    corpus = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "corpus.jsonl"), encoding="utf-8")])
    queries = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "queries.jsonl"), encoding="utf-8")])
    qrels = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "qrels", "test.jsonl"), encoding="utf-8")])
    # 语料子采样（两模型同口径）：始终保留所有被 qrels 标注的相关文档，其余随机采样
    corpus["_id"] = corpus["_id"].astype(str)
    if corpus_n and len(corpus) > corpus_n:
        rel_ids = set(qrels["corpus-id"].astype(str))
        keep = corpus[corpus["_id"].isin(rel_ids)]
        rest = corpus[~corpus["_id"].isin(rel_ids)]
        need = max(0, corpus_n - len(keep))
        if need < len(rest):
            rest = rest.sample(n=need, random_state=42)
        corpus = pd.concat([keep, rest], ignore_index=True)
    corpus["_txt"] = (corpus.get("title", "").fillna("") + " " + corpus["text"].fillna("")).str.strip()
    qmap = {str(r["_id"]): r["text"] for _, r in queries.iterrows()}
    qrels["query-id"] = qrels["query-id"].astype(str); qrels["corpus-id"] = qrels["corpus-id"].astype(str)
    qids = [q for q in qrels["query-id"].unique() if q in qmap]
    if rq_limit and len(qids) > rq_limit:
        import random; random.seed(42); qids = sorted(random.sample(list(qids), rq_limit))
    embed_texts(list(corpus["_txt"]) + [qmap[q] for q in qids], model, cache)
    C = _norm(np.stack([cache[t] for t in corpus["_txt"]]))
    doc_ids = list(corpus["_id"])
    rel = {}
    for _, r in qrels.iterrows():
        rel.setdefault(r["query-id"], {})[r["corpus-id"]] = float(r["score"])

    ndcgs = []
    for q in qids:
        qv = _norm(np.asarray(cache[qmap[q]], dtype=np.float32)[None, :])[0]
        sims = C @ qv
        top = np.argpartition(-sims, min(10, len(sims) - 1))[:10]
        top = top[np.argsort(-sims[top])]
        ranked = [doc_ids[i] for i in top]
        qr = rel.get(q, {})
        dcg = sum((2 ** qr.get(dd, 0) - 1) / math.log2(i + 2) for i, dd in enumerate(ranked))
        ideal = sorted(qr.values(), reverse=True)[:10]
        idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
        if idcg > 0:
            ndcgs.append(dcg / idcg)
    return {"task": name, "type": "retrieval", "metric": "ndcg@10", "n_queries": len(qids),
            "n_corpus": len(corpus), "score": round(float(np.mean(ndcgs)), 4) if ndcgs else None}


def run_multi(model, cache, limit):
    results = []
    # STS22: 按语言
    p = os.path.join(DATA, "sts22", "data", "test.jsonl.gz")
    if os.path.exists(p):
        df = read_jsonl_gz(p)
        per = {}
        for lang, g in df.groupby("lang"):
            if len(g) < 50:
                continue
            g2 = sample(g[["sentence1", "sentence2", "score"]].dropna(), limit)
            s = spearman(pair_cos(g2, model, cache), g2["score"].astype(float).values)
            per[lang] = {"n": len(g2), "spearman": round(s, 4) if s is not None else None}
        vals = [v["spearman"] for v in per.values() if v["spearman"] is not None]
        results.append({"task": "STS22.v2", "type": "sts_multilingual", "per_lang": per,
                        "avg_spearman": round(float(np.mean(vals)), 4) if vals else None})
    # STS17: 每语言对
    per17 = {}
    for pair in STS17_PAIRS:
        p = os.path.join(DATA, "sts17", "test", f"{pair}.jsonl.gz")
        if not os.path.exists(p):
            continue
        df = sample(read_jsonl_gz(p)[["sentence1", "sentence2", "score"]].dropna(), limit)
        s = spearman(pair_cos(df, model, cache), df["score"].astype(float).values)
        per17[pair] = {"n": len(df), "spearman": round(s, 4) if s is not None else None}
    vals = [v["spearman"] for v in per17.values() if v["spearman"] is not None]
    results.append({"task": "STS17", "type": "sts_multilingual", "per_lang": per17,
                    "avg_spearman": round(float(np.mean(vals)), 4) if vals else None})
    # STS-B 平行 10 语
    perb = {}
    for lang in STSB_LANGS:
        p = os.path.join(DATA, "stsb_multi", "test", f"{lang}.parquet")
        if not os.path.exists(p):
            continue
        df = pd.read_parquet(p)
        df = sample(df[["sentence1", "sentence2", "similarity_score"]].dropna(), limit)
        s = spearman(pair_cos(df, model, cache, "sentence1", "sentence2"), df["similarity_score"].astype(float).values)
        perb[lang] = {"n": len(df), "spearman": round(s, 4) if s is not None else None}
    vals = [v["spearman"] for v in perb.values() if v["spearman"] is not None]
    results.append({"task": "STS-B(parallel)", "type": "sts_multilingual", "per_lang": perb,
                    "avg_spearman": round(float(np.mean(vals)), 4) if vals else None})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--group", required=True, choices=["eng_sts", "eng_retr", "multi"])
    ap.add_argument("--limit", type=int, default=1000, help="STS 每任务采样上限")
    ap.add_argument("--rq", type=int, default=500, help="检索每任务查询数上限")
    ap.add_argument("--corpus_n", type=int, default=2500, help="检索每任务语料子采样上限（保留全部相关文档，其余采样）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cache = {}; t0 = time.time(); results = []

    if args.group == "eng_sts":
        for name in ENG_STS:
            p = os.path.join(DATA, name, "test.jsonl.gz")
            r = run_sts(name, read_jsonl_gz(p), args.model, cache, args.limit)
            results.append(r); print(f"  [{name}] {r['metric']}={r['score']:.4f} (n={r['n']})", flush=True)
    elif args.group == "eng_retr":
        for name in ENG_RETR:
            ts = time.time()
            r = run_retrieval(name, args.model, cache, args.rq, args.corpus_n)
            results.append(r); print(f"  [{name}] {r['metric']}={r['score']} (q={r['n_queries']}, corpus={r['n_corpus']}, {time.time()-ts:.0f}s)", flush=True)
    else:
        results = run_multi(args.model, cache, args.limit)
        for r in results:
            print(f"  [{r['task']}] avg_spearman={r['avg_spearman']} langs={list(r['per_lang'].keys())}", flush=True)

    scores = [r["score"] for r in results if r.get("score") is not None]
    summary = {"model": args.model, "group": args.group, "n_tasks": len(results),
               "mean_score": round(float(np.mean(scores)), 4) if scores else None,
               "n_texts_embedded": len(cache), "elapsed_s": round(time.time() - t0, 1),
               "results": results}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in ("model", "group", "n_tasks", "mean_score", "n_texts_embedded", "elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
