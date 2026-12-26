#!/usr/bin/env python3
"""把 MTEB v2 英文/多语言评测数据集本地化下载到 evals/datasets/。

- 文件级下载，带 429/5xx 退避重试；已存在则跳过（可重复运行）。
- 布局：datasets/<name>/<remote 文件名>（保留 qrels/ 子目录）。
- 只下评测需要的最小文件（corpus/queries/qrels/test 等）。
"""
from __future__ import annotations
import os, sys, time
import requests

HF = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
ROOT = os.path.join(os.path.dirname(__file__), "datasets")

# name -> (repo, [remote_path, ...])
SPECS = {
    # ---- English MTEB(eng, v2) : STS ----
    "sts12": ("mteb/sts12-sts", ["test.jsonl.gz"]),
    "sts13": ("mteb/sts13-sts", ["test.jsonl.gz"]),
    "sts14": ("mteb/sts14-sts", ["test.jsonl.gz"]),
    "sts15": ("mteb/sts15-sts", ["test.jsonl.gz"]),
    "sts16": ("mteb/sts16-sts", ["test.jsonl.gz"]),
    "stsbenchmark": ("mteb/stsbenchmark-sts", ["test.jsonl.gz"]),
    "sickr": ("mteb/sickr-sts", ["test.jsonl.gz"]),
    "biosses": ("mteb/biosses-sts", ["test.jsonl.gz"]),
    # ---- English MTEB(eng, v2) : Retrieval ----
    "scifact": ("mteb/scifact", ["corpus.jsonl", "queries.jsonl", "qrels/test.jsonl"]),
    "nfcorpus": ("mteb/nfcorpus", ["corpus.jsonl", "queries.jsonl", "qrels/test.jsonl"]),
    "arguana": ("mteb/arguana", ["corpus.jsonl", "queries.jsonl", "qrels/test.jsonl"]),
    # ---- Multilingual : STS22.v2 / STS17 / STS-B(10 langs) ----
    "sts22": ("mteb/sts22-crosslingual-sts", ["data/test.jsonl.gz"]),
    "sts17": ("mteb/sts17-crosslingual-sts", [
        f"test/{p}.jsonl.gz" for p in
        ["ar-ar", "en-ar", "en-de", "en-en", "en-tr", "es-en", "es-es",
         "fr-en", "it-en", "ko-ko", "nl-en"]]),
    "stsb_multi": ("mteb/stsb_multi_mt", [
        f"test/{l}.parquet" for l in ["en", "zh", "es", "fr", "de", "it", "nl", "pl", "pt", "ru"]]),
}


def _get(url, tries=6):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, timeout=180, stream=True)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                w = min(2 ** i, 30); print(f"    HTTP {r.status_code}, retry in {w}s", flush=True); time.sleep(w); last = r.status_code; continue
            r.raise_for_status()
        except requests.RequestException as e:
            last = str(e); time.sleep(min(2 ** i, 20))
    raise RuntimeError(f"GET failed {url} ({last})")


def download(name=None):
    targets = {name: SPECS[name]} if name else SPECS
    for nm, (repo, files) in targets.items():
        for rel in files:
            dst = os.path.join(ROOT, nm, rel)
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                print(f"  skip {nm}/{rel} ({os.path.getsize(dst)}B)", flush=True); continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            url = f"{HF}/datasets/{repo}/resolve/main/{rel}"
            r = _get(url)
            tmp = dst + ".part"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    f.write(chunk)
            os.replace(tmp, dst)
            print(f"  ok   {nm}/{rel} ({os.path.getsize(dst)}B)", flush=True)
            time.sleep(0.8)


if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else None
    download(only)
    print("done. root =", ROOT)
