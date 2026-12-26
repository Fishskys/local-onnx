#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用真实 chunk + 新 input_type 特性做 A/B：带角色前缀 vs 无前缀（旧行为）。
直接调 local-onnx /v1/embeddings 的 input_type 参数，验证改造带来的检索提升。"""
import json, urllib.request, os

API="http://127.0.0.1:8091/v1/embeddings"; MODEL="embeddinggemma-2"
KEY=os.environ.get("LE_KEY","")
EV=os.path.dirname(os.path.abspath(__file__))
chunks=json.load(open(f"{EV}/_chunks_sample.json"))
papers={p["id"]:p["title"] for p in json.load(open(f"{EV}/_papers.json"))}

def embed(texts, input_type):
    out=[]
    for i in range(0,len(texts),16):
        b=texts[i:i+16]
        payload={"model":MODEL,"input":b}
        if input_type: payload["input_type"]=input_type
        req=urllib.request.Request(API,data=json.dumps(payload).encode(),
            headers={"Content-Type":"application/json","Authorization":f"Bearer {KEY}"})
        with urllib.request.urlopen(req,timeout=300) as r: out.extend(item['embedding'] for item in json.load(r)['data'])
    return out
def cos(a,b): return sum(x*y for x,y in zip(a,b))

by_paper={}
for c in chunks: by_paper.setdefault(c["paper_id"],[]).append(c["text"])
targets=[pid for pid in by_paper if papers.get(pid)][:20]
qtexts=[papers[pid] for pid in targets]
doc_texts=[c["text"] for c in chunks]; doc_paper=[c["paper_id"] for c in chunks]

def evaluate(D,Q,tag):
    h1=h5=0; mrr=0.0
    for qi,pid in enumerate(targets):
        scored=sorted(((cos(Q[qi],D[di]),doc_paper[di]) for di in range(len(D))),reverse=True)
        rank=next((i+1 for i,(s,p) in enumerate(scored) if p==pid),None)
        if rank==1:h1+=1
        if rank and rank<=5:h5+=1
        if rank:mrr+=1.0/rank
    n=len(targets)
    print(f"  {tag:38s} Hit@1={h1/n:.2f}  Hit@5={h5/n:.2f}  MRR={mrr/n:.3f}")

print("=== 真实 160 chunks / 20 篇论文检索 A/B（经 input_type 特性）===\n")
# 旧行为：无 input_type（不加前缀）
Dold=embed(doc_texts, None); Qold=embed(qtexts, None)
evaluate(Dold,Qold,"A 无前缀 (旧行为 input_type=None)")
# 新：document/query 角色前缀
Dnew=embed(doc_texts, "document"); Qnew=embed(qtexts, "query")
evaluate(Dnew,Qnew,"B 角色前缀 (input_type=query/document)")
