#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EG2 前缀 A/B：在真实标题语料上比较 无前缀 vs 官方检索前缀 vs 相似度前缀。"""
import json, urllib.request, math

API = "http://127.0.0.1:8091/v1/embeddings"
MODEL = "embeddinggemma-2"

# 13 篇真实论文标题（doc 语料）
docs = [
 ("III-V","23.7 III-V Gate-All-Around Nanowire MOSFET Process Technology: From 3D to 4D"),
 ("ResNet","Deep Residual Learning for Image Recognition"),
 ("TPU","In-Datacenter Performance Analysis of a Tensor Processing Unit"),
 ("Attention","Attention Is All You Need"),
 ("BERT","BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"),
 ("Gemmini","Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration"),
 ("BayesAnalog","Bayesian Optimization Approach for Analog Circuit Synthesis Using Neural Network"),
 ("GPT3","Language Models are Few-Shot Learners"),
 ("GraphCodeBERT","GRAPH CODE BERT: Pre-Training Code Representations with Data Flow"),
 ("AutoDSE","AutoDSE: Enabling Software Programmers to Design Efficient FPGA Accelerators"),
 ("DynaRL","Analog Circuit Design with Dyna-Style Reinforcement Learning"),
 ("LoRA","LoRA: Low-Rank Adaptation of Large Language Models"),
 ("TPUutil","In-Datacenter Performance Analysis of a Tensor Processing Unit"),  # dup-ish to test
]
# (query, 期望命中的 doc key)
queries = [
 ("how do transformer models attend, is attention all you need", "Attention"),
 ("residual connections enable training very deep image networks", "ResNet"),
 ("pretraining bidirectional transformers for natural language understanding", "BERT"),
 ("in datacenter performance analysis of google tensor processing unit", "TPU"),
 ("few shot learning with very large language models", "GPT3"),
 ("analog circuit synthesis via bayesian optimization neural network", "BayesAnalog"),
 ("graph neural pretraining on source code with data flow", "GraphCodeBERT"),
 ("low rank adaptation finetuning of large language models", "LoRA"),
 ("III-V nanowire MOSFET process scaling from 3d to 4d", "III-V"),
 ("automated design space exploration for fpga accelerators", "AutoDSE"),
]

def embed(texts):
    body = json.dumps({"input": texts, "model": MODEL}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    return [item['embedding'] for item in d['data']]

def cos(a,b):
    s=sum(x*y for x,y in zip(a,b)); na=math.sqrt(sum(x*x for x in a)); nb=math.sqrt(sum(x*x for x in b))
    return s/(na*nb) if na and nb else 0.0

def run(name, doc_fmt, q_fmt):
    D = embed([doc_fmt(t) for _,t in docs])
    Q = embed([q_fmt(q) for q,_ in queries])
    hit1=0; mrr=0.0; total=0
    for qi,(q,expect) in enumerate(queries):
        scores=[]
        for di,(key,t) in enumerate(docs):
            scores.append((cos(Q[qi], D[di]), key))
        scores.sort(reverse=True)
        rank = next((i+1 for i,(s,k) in enumerate(scores) if k==expect), None)
        total+=1
        if rank==1: hit1+=1
        if rank: mrr += 1.0/rank
    # 平均 top1 与 top2 的间隔（区分度）
    print(f"[{name}]")
    print(f"  Hit@1 = {hit1}/{total} = {hit1/total:.2f}   MRR = {mrr/total:.3f}")
    return hit1/total, mrr/total

MODES = [
 ("A 无前缀(当前local-onnx)", lambda t: t,                                             lambda q: q),
 ("B 官方检索前缀 search-result", lambda t: f"title: {t} | text: {t}",                    lambda q: f"task: search result | query: {q}"),
 ("C 官方相似度前缀 sentence-sim", lambda t: f"task: sentence similarity | query: {t}",  lambda q: f"task: sentence similarity | query: {q}"),
 ("D 检索前缀但doc无title格式", lambda t: t,                                              lambda q: f"task: search result | query: {q}"),
]

print("=== EG2 前缀 A/B（13 docs / 10 queries, 纯标题语义检索）===\n")
res=[]
for name,d,q in MODES:
    res.append((name,)+run(name,d,q))
print("\n小结:")
for name,h,m in res:
    print(f"  {name:32s} Hit@1={h:.2f} MRR={m:.3f}")
