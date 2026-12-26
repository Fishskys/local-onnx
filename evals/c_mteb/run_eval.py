#!/usr/bin/env python3
"""C-MTEB 子集评测器：直接调本地 local-onnx 服务的 /v1/embeddings 接口，评测 embedding 模型。

指标按数据集标签类型选取（并同时保存两指标，便于核对）：
  - 分级 STS（STSB 0-5、QBQTC 0-2）：Spearman 相关（主指标）。
  - 二分类句对（ATEC/BQ/LCQMC/PAWSX/AFQMC 0/1）：Average Precision（主指标，本质是排序质量）+ Spearman 参考。

数据：从 hf-mirror 拉 parquet 到本地 data/ 缓存（带 429/5xx 退避重试），下次复用不重下。
用法：
  python run_eval.py --model BAAI/bge-small-zh-v1.5 --datasets ATEC,BQ,... --split test --limit 1000 --out out/bge.json
"""
from __future__ import annotations
import argparse, io, json, os, time
import numpy as np
import pandas as pd
import requests

HF = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
API = os.environ.get("LE_API", "http://127.0.0.1:8091")
KEY = os.environ.get("LE_KEY", "")
BATCH = int(os.environ.get("EMB_BATCH", "8"))
DATA_DIR = os.environ.get("EVAL_DATA_DIR", os.path.join(os.path.dirname(__file__), "data"))

# repo -> (kind, repo, col1, col2, label)   kind: "graded" | "binary"
REGISTRY = {
    "STSB":  ("graded", "C-MTEB/STSB",  "sentence1", "sentence2", "score"),
    "QBQTC": ("graded", "C-MTEB/QBQTC", "sentence1", "sentence2", "score"),
    "ATEC":  ("binary", "C-MTEB/ATEC",  "sentence1", "sentence2", "score"),
    "BQ":    ("binary", "C-MTEB/BQ",    "sentence1", "sentence2", "score"),
    "LCQMC": ("binary", "C-MTEB/LCQMC", "sentence1", "sentence2", "score"),
    "PAWSX": ("binary", "C-MTEB/PAWSX", "sentence1", "sentence2", "score"),
    "AFQMC": ("binary", "C-MTEB/AFQMC", "sentence1", "sentence2", "score"),  # 用 validation 才有真标签
}


def _get(url: str, tries: int = 6) -> bytes:
    """带 429/5xx 退避重试的 GET。"""
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=180)
            if r.status_code == 200:
                return r.content
            if r.status_code in (429, 500, 502, 503, 504):
                wait = min(2 ** i, 30)
                print(f"    HTTP {r.status_code} on {url.split('/')[-1]}, retry in {wait}s", flush=True)
                time.sleep(wait)
                last = f"HTTP {r.status_code}"
                continue
            r.raise_for_status()
        except requests.RequestException as e:
            last = str(e); time.sleep(min(2 ** i, 20))
    raise RuntimeError(f"GET failed after {tries}: {url} ({last})")


def _tree(repo: str) -> list[dict]:
    return json.loads(_get(f"{HF}/api/datasets/{repo}/tree/main/data"))


def load_split(repo: str, split: str) -> pd.DataFrame:
    files = [e["path"] for e in _tree(repo) if e["path"].endswith(".parquet")
             and e["path"].split("/")[-1].startswith(split)]
    if not files:
        allf = [e["path"] for e in _tree(repo) if e["path"].endswith(".parquet")]
        if split != "train" and allf:
            files = allf
        else:
            raise RuntimeError(f"{repo}: no parquet for split={split}; have={allf}")
    os.makedirs(DATA_DIR, exist_ok=True)
    frames = []
    for p in files:
        local = os.path.join(DATA_DIR, repo.replace("/", "__") + "__" + p.split("/")[-1])
        if os.path.exists(local):
            frames.append(pd.read_parquet(local))
        else:
            data = _get(f"{HF}/datasets/{repo}/resolve/main/{p}")
            with open(local, "wb") as f:
                f.write(data)
            frames.append(pd.read_parquet(io.BytesIO(data)))
    return pd.concat(frames, ignore_index=True)


def embed_texts(texts, model, cache):
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        r = requests.post(f"{API}/v1/embeddings", json={"input": chunk, "model": model},
                          headers={"Authorization": f"Bearer {KEY}"} if KEY else {}, timeout=300)
        r.raise_for_status()
        for t, v in zip(chunk, (item['embedding'] for item in r.json()['data']), strict=True):
            cache[t] = np.asarray(v, dtype=np.float32)
    return cache


def cosine_pairs(df, c1, c2, model, cache):
    embed_texts(list(df[c1]) + list(df[c2]), model, cache)
    a = np.stack([cache[t] for t in df[c1]]); b = np.stack([cache[t] for t in df[c2]])
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return (a * b).sum(axis=1)


def spearman(x, y):
    from scipy.stats import spearmanr
    v = spearmanr(x, y).correlation
    return None if (v is None or np.isnan(v)) else float(v)


def eval_one(key, model, cache, split, limit=None, text_prefix=""):
    kind, repo, c1, c2, lab = REGISTRY[key]
    df = load_split(repo, split)[[c1, c2, lab]].dropna()
    if limit and len(df) > limit:
        df = df.sample(n=limit, random_state=42).reset_index(drop=True)
    if text_prefix:
        df[c1] = text_prefix + df[c1].astype(str)
        df[c2] = text_prefix + df[c2].astype(str)
    sims = cosine_pairs(df, c1, c2, model, cache)
    y = df[lab].astype(float).values
    out = {"dataset": key, "kind": kind, "n": len(df)}
    if kind == "graded":
        out["metric"] = "spearman"; out["spearman"] = spearman(sims, y)
        out["score"] = out["spearman"]
    else:
        from sklearn.metrics import average_precision_score
        out["metric"] = "ap"
        out["ap"] = float(average_precision_score((y > 0).astype(int), sims))
        out["spearman"] = spearman(sims, y)
        out["score"] = out["ap"]
        out["pos_rate"] = float((y > 0).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", default="STSB,QBQTC,ATEC,BQ,LCQMC,PAWSX,AFQMC")
    ap.add_argument("--split", default="test")
    ap.add_argument("--afqmc_split", default="validation", help="AFQMC test 标签是 -1 占位，改 validation")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--text_prefix", default="", help="给两侧文本统一加前缀（如 EG2 的 task 指令）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    cache = {}; results = []; t_all = time.time()
    for key in [k.strip() for k in args.datasets.split(",") if k.strip()]:
        split = args.afqmc_split if key == "AFQMC" else args.split
        t0 = time.time()
        try:
            r = eval_one(key, args.model, cache, split, args.limit, args.text_prefix)
            r["elapsed_s"] = round(time.time() - t0, 1)
            r["split"] = split
            results.append(r)
            print(f"[{key:6s}] {r['metric']}={r['score']:.4f} (n={r['n']}, {r['elapsed_s']}s, split={split})", flush=True)
        except Exception as e:
            results.append({"dataset": key, "error": f"{type(e).__name__}: {e}"})
            print(f"[{key:6s}] ERROR {type(e).__name__}: {e}", flush=True)
        time.sleep(1.5)  # 对 hf-mirror 友好

    ok = [r for r in results if "score" in r]
    graded = [r["score"] for r in ok if r["kind"] == "graded" and r.get("score") is not None]
    binary = [r["score"] for r in ok if r["kind"] == "binary"]
    summary = {
        "model": args.model, "limit": args.limit,
        "n_datasets": len(ok),
        "mean_graded_spearman": round(float(np.mean(graded)), 4) if graded else None,
        "mean_binary_ap": round(float(np.mean(binary)), 4) if binary else None,
        "n_texts_embedded": len(cache),
        "total_elapsed_s": round(time.time() - t_all, 1),
        "results": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in ("model", "mean_graded_spearman", "mean_binary_ap", "n_datasets", "n_texts_embedded", "total_elapsed_s")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
