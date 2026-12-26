#!/usr/bin/env python3
"""汇总 evals/out/*.json + c_mteb/out/*.json 生成总览 markdown。"""
import json, os

def L(p):
    with open(p, encoding="utf-8") as f: return json.load(f)

def main():
    base=os.path.dirname(__file__)
    outd=os.path.join(base,"out")
    def load(fn):
        p=os.path.join(outd,fn); return L(p) if os.path.exists(p) else None
    bsts=load("bge_eng_sts.json"); ests=load("eg2_eng_sts.json")
    bret=load("bge_eng_retr.json"); eret=load("eg2_eng_retr.json")
    bmul=load("bge_multi.json");    emul=load("eg2_multi.json")

    def get(d,task):
        if not d: return None
        for r in d["results"]:
            if r.get("task")==task: return r.get("score")
        return None
    def getml(d,task):
        if not d: return None
        for r in d["results"]:
            if r.get("task")==task: return r.get("avg_spearman")
        return None

    print("## 英文 MTEB(eng,v2) STS\n")
    print("| 任务 | bge-small-zh-v1.5 | embeddinggemma-2 |")
    print("|---|---|---|")
    for t in ["sts12","sts13","sts14","sts15","sts16","stsbenchmark","sickr","biosses"]:
        b=get(bsts,t); e=get(ests,t)
        print(f"| {t} | {b:.4f} | {e:.4f} |" if (b is not None and e is not None) else f"| {t} | {b} | {e} |")
    print(f"| **均值** | {bsts['mean_score'] if bsts else '-'} | {ests['mean_score'] if ests else '-'} |\n")

    print("## 英文 MTEB(eng,v2) 检索（NDCG@10）\n")
    print("| 任务 | bge | EG2 |")
    print("|---|---|---|")
    for t in ["scifact","nfcorpus","arguana"]:
        print(f"| {t} | {get(bret,t)} | {get(eret,t)} |")
    print(f"| **均值** | {bret['mean_score'] if bret else '-'} | {eret['mean_score'] if eret else '-'} |\n")

    print("## 多语言 MTEB(Multilingual,v2)（平均 Spearman）\n")
    print("| 任务 | bge | EG2 |")
    print("|---|---|---|")
    for t in ["STS22.v2","STS17","STS-B(parallel)"]:
        print(f"| {t} | {getml(bmul,t)} | {getml(emul,t)} |")

if __name__=="__main__":
    main()
