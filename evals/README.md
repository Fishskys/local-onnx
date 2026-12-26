# local-onnx 模型评测（本地化数据集）

本目录把开源嵌入评测集**下载到本地**（`datasets/`），对 local-onnx 登记的两个 embedding 模型做评测。
所有评测通过 HTTP 调本地服务 `POST /v1/embeddings`，衡量**服务实际输出的向量**。

## 目录
- `datasets/`：**本地化**的评测数据集（原始文件，可离线复现/备份）
- `download_datasets.py`：下载英文和多语言子集。中文数据由 `c_mteb/run_eval.py` 按需下载。
- `mteb_run.py`：英文/多语言 MTEB v2 子集评测器（STS=Spearman，检索=NDCG@10）
- `c_mteb/`：C-MTEB（中文）评测器与结果（`run_eval.py` / `compare.py` / `out/` / `data/`）

## 数据集（全部取自官方 MTEB v2 集合）
### 英文 MTEB(eng, v2) 子集
- STS：STS12、STS13、STS14、STS15、STS16、STSBenchmark、SICK-R、BIOSSES（8 个，`mteb/stsXX-sts` 等）
- 检索：SciFact、NFCorpus、ArguAna（3 个，`mteb/<name>` 的 corpus/queries/qrels，全量 corpus 本地）
### 多语言 MTEB(Multilingual, v2) 子集
- STS22.v2（`mteb/sts22-crosslingual-sts`，按 `lang` 分组，含 zh / zh-en / de / es / fr / it / pl / ru / tr / ar 等）
- STS17（`mteb/sts17-crosslingual-sts`，11 个语言对：ar-ar/en-ar/en-de/en-en/en-tr/es-en/es-es/fr-en/it-en/ko-ko/nl-en）
- STS-B 平行 10 语（`mteb/stsb_multi_mt`：en/zh/es/fr/de/it/nl/pl/pt/ru）
### 中文 C-MTEB（见 c_mteb/）
- STSB、QBQTC、ATEC、BQ、LCQMC、PAWSX、AFQMC（句对型，7 个）

> 注：未覆盖 v2 全集（英文 39 任务、多语言 250+ 语言）——因大检索语料（如 NQ/HotpotQA 百万级）与纯 CPU 下逐条推理成本过高。本子集覆盖 **STS + 检索 + 跨语言** 三类，作为模型质量的代表性采样。指标口径见各分行报告。

## 复现
先启动服务。启用鉴权时将密钥通过环境变量 `LE_KEY` 传入。`EMB_BATCH` 默认 8，不应超过服务的 `MAX_INPUTS_PER_REQUEST`。

评测输出不入库。使用本地论文样本的实验需自行提供 `_papers.json`（含 `id`、`title` 的数组）和 `_chunks_sample.json`（含 `paper_id`、`text` 的数组）。

```bash
uv sync --locked --group eval
cd evals
export HF_ENDPOINT=https://huggingface.co
export LE_API=http://127.0.0.1:8091
PY=../.venv/bin/python
mkdir -p out c_mteb/out

# 1) 本地化下载（幂等，已存在跳过）
$PY download_datasets.py

# 2) 英文 STS / 英文检索 / 多语言
$PY mteb_run.py --model BAAI/bge-small-zh-v1.5 --group eng_sts  --out out/bge_eng_sts.json
$PY mteb_run.py --model BAAI/bge-small-zh-v1.5 --group eng_retr --out out/bge_eng_retr.json
$PY mteb_run.py --model BAAI/bge-small-zh-v1.5 --group multi    --out out/bge_multi.json
$PY mteb_run.py --model embeddinggemma-2       --group eng_sts  --out out/eg2_eng_sts.json
$PY mteb_run.py --model embeddinggemma-2       --group eng_retr --out out/eg2_eng_retr.json
$PY mteb_run.py --model embeddinggemma-2       --group multi    --out out/eg2_multi.json

# 3) 中文 C-MTEB
$PY c_mteb/run_eval.py --model embeddinggemma-2 --out c_mteb/out/eg2_run.json
```
