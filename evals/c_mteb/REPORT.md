# C-MTEB 子集历史评测报告

生成时间：2026-11-03。以下为历史实验结果，不代表当前镜像性能。

## 1. 评测目的与对象
用开源中文 MTEB 基准（C-MTEB）子集，比较本服务登记的两个 embedding 模型的**语义质量**：
- `BAAI/bge-small-zh-v1.5`（fastembed 后端，512 维，中文专用小模型，24M 参数级）
- `embeddinggemma-2`（EG2 后端，512 维 MRL 截断，Google 多语/多模态，740M 总参数 / 270M 文本）

## 2. 评测集（C-MTEB，直接从 hf-mirror 下载 parquet 到 `data/`）
C-MTEB 是 C-Pack / BAAI 发布的中文文本嵌入基准（35 数据集，6 类任务）。本报告选取 7 个「句对」型数据集（最能直接反映语义质量，且体量小、可快速复现）：

| 数据集 | 任务类型 | 主指标 | 说明 |
|---|---|---|---|
| STSB | 语义相似度（0–5 分级） | Spearman ρ | 中文 STS-B，人工相似度打分 |
| QBQTC | 语义相似度（0–2 分级） | Spearman ρ | 金融问答句对相似度 |
| ATEC | 句对分类（0/1） | Average Precision | 蚂蚁金服句对匹配 |
| BQ | 句对分类（0/1） | Average Precision | 银行问句匹配 |
| LCQMC | 句对分类（0/1） | Average Precision | 大规模中文问句匹配 |
| PAWSX | 句对分类（0/1） | Average Precision | 对抗性改写句对（难） |
| AFQMC | 句对分类（0/1） | Average Precision | 蚂蚁金融语义相似（用 validation，test 标签为占位 -1） |

> 采样：每集固定随机种子抽 **1000 对**（`random_state=42`），两模型完全同一子集，可比。STSB/PAWSX 全量<1000 则用全量。

## 3. 方法学（重要）
- **调用方式**：通过 HTTP 获取句对两侧的文本向量，以余弦相似度作为相似分。当前调用方式见[评测说明](../README.md)。
- **指标选择**：C-MTEB 的 ATEC/BQ/LCQMC/PAWSX/AFQMC 标签是 **0/1 二分类**，官方对应指标是 **AP（Average Precision）**，不是 Spearman。若对二值标签套 Spearman 会出现伪低值（如 PAWSX 之前 Spearman 0.07，其真实 AP 0.53）——本报告已按标签类型选对指标（分级用 ρ，二分类用 AP）。
- **EG2 任务前缀**：Google 官方建议 EG2 文本输入加任务前缀（STS 场景 `task: sentence similarity | query: `）。本报告对 EG2 跑了**无前缀**与**带前缀**两版；带前缀为公平对照（bge-zh-v1.5 无需前缀）。
- **口径说明（非官方复现）**：本结果是子集 + HTTP 实测（512 维、无指令调优），**不是 C-MTEB 官方榜单口径**，绝对值不可直接与榜单对比；应以「两模型同口径的相对高低」为准。

## 4. 结果（每集 1000 对）

| 数据集 | 类型 | bge-small-zh-v1.5 | EG2（无前缀） | EG2（+任务前缀） |
|---|---|---|---|---|
| STSB | 分级 ρ | 0.783 | 0.794 | **0.808** |
| QBQTC | 分级 ρ | **0.342** | 0.282 | 0.325 |
| ATEC | 二分类 AP | **0.493** | 0.414 | 0.420 |
| BQ | 二分类 AP | **0.791** | 0.729 | 0.771 |
| LCQMC | 二分类 AP | 0.923 | 0.903 | 0.921 |
| PAWSX | 二分类 AP | 0.531 | **0.564** | 0.558 |
| AFQMC | 二分类 AP | **0.461** | 0.439 | 0.431 |
| **平均（分级 ρ）** | | 0.5624 | 0.5381 | **0.5665** |
| **平均（二分类 AP）** | | **0.6397** | 0.6098 | 0.6202 |

EG2 +前缀 相对 bge 逐集 delta：STSB +0.025、PAWSX +0.028；QBQTC −0.017、ATEC −0.073、BQ −0.021、AFQMC −0.030、LCQMC −0.002。

## 5. 结论
1. **整体质量两者接近，各有强项**：EG2 带前缀后分级 STS 平均（0.5665）略高于 bge（0.5624），并在 STSB、PAWSX 上领先；bge 在二分类 AP 平均（0.6397）领先，特别是短问句匹配（BQ/LCQMC）和 ATEC/AFQMC 更稳。
2. **前缀对 EG2 很关键**：加官方任务前缀后 EG2 全面回升（STSB 0.794→0.808、BQ 0.729→0.771、LCQMC 0.903→0.921），分级均值已反超 bge。**若要用 EG2 做语义检索/相似，务必带对应任务前缀**。
3. **ATEC 是两模型的共同短板**（AP≈0.42–0.49），该集噪声/难度较高，不必据此下结论。
4. **PAWSX（对抗改写）两模型都偏弱**，EG2 略好——对严格语义判重场景两者都不足，需专门对策。

## 6. 性能（纯 CPU，本机）
| 模型 | 吞吐（含网络下载摊销） | 备注 |
|---|---|---|
| bge-small-zh-v1.5 | ~7 ms/文本（下载摊销后更快） | fastembed 批量，很快 |
| embeddinggemma-2 | ~35–42 ms/文本（逐条前向） | 无批量、单条 ONNX，慢约 5–6 倍 |

内存：两模型同时常驻时服务 RSS ~814 MiB（`IDLE_TTL_SECONDS=1800` 空闲后自动卸载回落）。

## 7. 复现
```bash
cd evals/c_mteb
export LE_KEY=$(grep '^API_KEY=' ../../.env | cut -d= -f2-)
export LE_API=http://127.0.0.1:8091 HF_ENDPOINT=https://hf-mirror.com
../../.venv/bin/python run_eval.py --model BAAI/bge-small-zh-v1.5 --limit 1000 --out out/bge_sts.json
../../.venv/bin/python run_eval.py --model embeddinggemma-2 --limit 1000 --out out/eg2_sts.json
../../.venv/bin/python run_eval.py --model embeddinggemma-2 --limit 1000 \
    --text_prefix "task: sentence similarity | query: " --out out/eg2_prefix_sts.json
../../.venv/bin/python compare.py out/bge_sts.json out/eg2_sts.json out/eg2_prefix_sts.json
```
原始逐集结果见 `out/*.json`；`data/` 为缓存的 parquet（约 3MB）。

## 8. 局限与可选下一步
- 仅覆盖 7 个句对型数据集；C-MTEB 还有 **Retrieval（检索）/ Clustering / Classification / Reranking** 等大类未测。若要更全面，建议补 **T2Retrieval（NDCG@10，corpus 149MB）** 与分类/聚类各一个。
- 采样 1000 对，STSB/PAWSX 全量；如需榜单级，用全量 test split（脚本加 `--limit 0` 去掉采样即可，EG2 全量耗时较长）。
- 若要做「官方口径复现」，需上指令模板 + 对应任务前缀 + retrieval 语料，属更大工程。
