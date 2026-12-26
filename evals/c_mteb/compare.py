#!/usr/bin/env python3
"""把多个评测 JSON 汇总成 Markdown 对比表。"""
import json, sys, os

def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def main(paths):
    runs = [load(p) for p in paths]
    # 收集所有数据集，保持首个 run 的顺序
    order = []
    for r in runs:
        for x in r["results"]:
            if x.get("dataset") and x["dataset"] not in order:
                order.append(x["dataset"])
    def cell(run, ds):
        for x in run["results"]:
            if x.get("dataset") == ds:
                if "score" not in x: return "ERR"
                return f"{x['score']:.3f}"
        return "-"
    # 表头：文件名含 prefix 的标注 (+prefix)，其余用模型名
    names = []
    for p, r in zip(paths, runs):
        tag = r["model"] + (" (+prefix)" if "prefix" in os.path.basename(p) else "")
        names.append(tag)
    lines = []
    lines.append("| 数据集 | 类型 | " + " | ".join(names) + " |")
    lines.append("|---|---|" + "|".join(["---"]*len(runs)) + "|")
    kindmap = {}
    for r in runs:
        for x in r["results"]:
            if "kind" in x: kindmap[x["dataset"]] = x["kind"]
    for ds in order:
        kind = kindmap.get(ds, "")
        km = "分级(ρ)" if kind=="graded" else ("二分类(AP)" if kind=="binary" else "")
        lines.append(f"| {ds} | {km} | " + " | ".join(cell(r, ds) for r in runs) + " |")
    # 汇总行
    lines.append("| **平均(分级ρ)** | | " + " | ".join(
        (f"{r['mean_graded_spearman']:.4f}" if r.get("mean_graded_spearman") is not None else "-") for r in runs) + " |")
    lines.append("| **平均(二分类AP)** | | " + " | ".join(
        (f"{r['mean_binary_ap']:.4f}" if r.get("mean_binary_ap") is not None else "-") for r in runs) + " |")
    print("\n".join(lines))

if __name__ == "__main__":
    main(sys.argv[1:])
