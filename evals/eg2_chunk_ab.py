#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实 chunk 检索实验：
1) 前缀：无前缀 vs 官方检索前缀（doc 用真实 title + text）——判断 prefix 是否有效；
2) MRL 降维：512(当前) vs 256 vs 128（截断 + 重归一化）——判断可否省存储/加速。
指标：paper 级 Hit@1 / Hit@5 / MRR（首个命中目标论文的 chunk 的排名）。
"""
import json, urllib.request, math, random, os

API="http://127.0.0.1:8091/v1/embeddings"; MODEL="embeddinggemma-2"
EV=os.path.dirname(os.path.abspath(__file__))
chunks=json.load(open(f"{EV}/_chunks_sample.json"))
papers={p["id"]:p["title"] for p in json.load(open(f"{EV}/_papers.json"))}

def embed(texts):
    out=[];
    for i in range(0,len(texts),32):
        batch=texts[i:i+32]
        req=urllib.request.Request(API,data=json.dumps({"input":batch,"model":MODEL}).encode(),
                                   headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=600) as r: out.extend(item['embedding'] for item in json.load(r)['data'])
    return out

def renorm(v):
    n=math.sqrt(sum(x*x for x in v)); return [x/n for x in v] if n else v
def cos(a,b): return sum(x*y for x,y in zip(a,b))
def trunc(v,d): return renorm(v[:d])

# 选目标论文：有 title 且至少有 1 chunk 的论文，随机取 20 篇
random.seed(7)
by_paper={}
for c in chunks: by_paper.setdefault(c["paper_id"],[]).append(c["text"])
targets=[pid for pid in by_paper if papers.get(pid)][:20]

# 查询 = 该论文标题（真实检索场景：用户用标题/关键词找）
qtexts=[papers[pid] for pid in targets]
doc_texts=[c["text"] for c in chunks]
doc_paper=[c["paper_id"] for c in chunks]

print("embedding docs(prefixless) ...")
D512=embed(doc_texts)
print("embedding queries(prefixless) ...")
Q512=embed(qtexts)
print("embedding docs(官方检索前缀) ...")
D_pre=embed([f"title: {papers[doc_paper[i]]} | text: {doc_texts[i]}" for i in range(len(doc_texts))])
print("embedding queries(官方检索前缀) ...")
Q_pre=embed([f"task: search result | query: {q}" for q in qtexts])

def evaluate(D,Q,name):
    h1=h5=0; mrr=0.0
    for qi,pid in enumerate(targets):
        scored=sorted(((cos(Q[qi],D[di]),doc_paper[di]) for di in range(len(D))),reverse=True)
        rank=next((i+1 for i,(s,p) in enumerate(scored) if p==pid),None)
        if rank==1:h1+=1
        if rank and rank<=5:h5+=1
        if rank:mrr+=1.0/rank
    n=len(targets)
    print(f"  {name:34s} Hit@1={h1/n:.2f} Hit@5={h5/n:.2f} MRR={mrr/n:.3f}")

print("\n=== 真实 chunk 检索（{} 篇目标 / {} chunks）===".format(len(targets),len(chunks)))
evaluate(D512,Q512,"A 512无前缀(当前local-onnx)")
evaluate(D_pre,Q_pre,"B 512官方检索前缀(title|text)")
evaluate([trunc(v,256) for v in D512],[trunc(v,256) for v in Q512],"C 256 MRL降维(无前缀)")
evaluate([trunc(v,128) for v in D512],[trunc(v,128) for v in Q512],"D 128 MRL降维(无前缀)")
evaluate([trunc(v,256) for v in D_pre],[trunc(v,256) for v in Q_pre],"E 256 MRL降维(检索前缀)")
evaluate([trunc(v,128) for v in D_pre],[trunc(v,128) for v in Q_pre],"F 128 MRL降维(检索前缀)")
