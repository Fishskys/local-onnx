"""EmbeddingGemma-2 后端（EG2 专属实现）。

这里集中所有 **EmbeddingGemma-2 独有** 的知识，server.py 不再包含任何 EG2 细节：

- ONNX 图的 5 个输入（input_ids / attention_mask / image_features / video_features / audio_features）
- <|image|>/<|video|> 占位 token 的拼装（视觉编码 → 文本主干）
- Mean-Pooling（去 BOS/EOS）+ Matryoshka 截断 + L2 归一化
- 视觉编码器懒加载与自适应批量前向

## 关于"选择性编码器加载"（Selective Encoder Loading）

EG2 model card 给出的官方做法是 **SentenceTransformers / PyTorch 加载期开关**
`config_kwargs={"vision_config": None, "audio_config": None}`（纯文本时只载 270M 文本主干）。

**本服务是裸 onnxruntime 部署，用不了 `config_kwargs`**（那是 ST/PyTorch 的模型构造参数）。
且导出的 ONNX 文本图把三个模态特征声明为**必需输入**——纯文本时也必须喂
`np.zeros((0, 512))` 的**零行张量**表示"该模态 0 个 token"，否则 onnxruntime 报
`Required inputs (['image_features', ...]) are missing from input feed`。

⚠️ 注意：这不是"往文本里拼一个空模态输入"，而是**给声明的模态输入喂零行张量**（空张量，
不是空字符串）。二者含义完全不同：前者会污染文本，后者只是声明"该模态无 token"。

本实现用 `enable_vision` 决定是否**加载**视觉编码器 ONNX（缺省不载 → 省 ~104MB），
等价于 model card "Text only" 的内存目标；文本主干 ONNX 仍是完整多模态图（因为它的
`image_features` 等输入是图签名的一部分，无法在不重新导出 ONNX 的前提下删掉）。
"""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

from shared import DEFAULT_MODALITY_DIM, apply_input_prefix, check_tokens

from ..audio import AUDIO_SAMPLE_RATE, decode_wav_to_waveform
from ..embedding import EmbeddingBackend
from ..onnx import cpu_session

logger = logging.getLogger(__name__)


class EG2Adapter(EmbeddingBackend):
    kind = "eg2"

    BOS, EOS = 2, 1
    # 模态占位 token（单塔交错：主干序列里放这些 token，真实特征从旁路张量注入）
    IMAGE_TOKEN_ID = 258880
    VIDEO_TOKEN_ID = 258884
    AUDIO_TOKEN_ID = 258881
    # 模态包裹 token（官方 processor 规定：图像 <|image>…<image|>、音频 <|audio>…<audio|>）
    BOI_TOKEN_ID = 255999
    EOI_TOKEN_ID = 258882
    BOA_TOKEN_ID = 256000
    EOA_TOKEN_ID = 258883

    def __init__(self, spec, cache_dir, max_inputs_per_request, max_total_tokens):
        from tokenizers import Tokenizer

        self.spec = spec
        self.max_total_tokens = max_total_tokens
        self.model_dir = spec['dir']
        self.out_dim = spec.get("dimension")
        self.enable_vision = spec['enable_vision']
        self.enable_audio = spec['enable_audio']
        # 通用推理参数（来自 models.yaml 同名键；默认值用于 YAML 未填时）
        self.batch_size = spec.get("batch_size", 8)
        self.long_threshold = spec.get("long_threshold", 128)
        self.threads = spec.get("ort_threads", 2)
        # 单条序列硬上限：防止无界长文本把单次前向拖成超长计算（可致整条推理队列卡死）。
        # 默认 4096——高于当前语料最长（~3112 token），故默认不会改变已有向量语义。
        self.max_seq_tokens = max(16, int(spec.get("max_seq_tokens") or 4096))
        # 长序列 token 预算：单次前向累计 token 不超过该值，超出则拆子批——
        # 保证单次前向时延有界。仅决定一次跑几条，不截断语义。
        self.max_tokens_per_forward = max(self.max_seq_tokens, int(spec.get("max_tokens_per_forward") or 8192))
        # 两个独立 tokenizer 实例，配置在初始化时一次性固定、运行期绝不改动 → 多 worker 并发安全。
        # （tokenizers 的 Tokenizer.encode 本身线程安全，但 enable_truncation/no_padding 等配置方法会改动
        #   共享状态，若在每次请求里调用，多 worker 并发时会互相踩配置。故拆成两个"只读"实例。）
        _tok_path = os.path.join(self.model_dir, "tokenizer.json")
        self.tok = Tokenizer.from_file(_tok_path)     # 文本路径：填充由 numpy 手动做；超长硬截断
        self.tok.no_padding()
        self.tok.enable_truncation(self.max_seq_tokens)
        self.tok_mm = Tokenizer.from_file(_tok_path)  # 多模态路径：不截断（逐段拼接后按 max_len 手动裁剪）
        self.tok_mm.no_padding()
        self.tok_mm.no_truncation()

        self._init_lock = threading.Lock()
        self.s_txt = self._session(os.path.join(self.model_dir, spec['model_file']))
        self._txt_out = [o.name for o in self.s_txt.get_outputs()]

        # 视觉编码器按需懒加载：纯文本部署不背 104MB 视觉模型
        self._vis_path = os.path.join(self.model_dir, spec['vision_model'])
        self._vis_ok = self.enable_vision and os.path.exists(self._vis_path) and os.path.exists(self._vis_path + "_data")
        self.s_vis = None
        self._ip = None
        if self.enable_vision and not self._vis_ok:
            logger.warning('Vision encoder unavailable: %s', self._vis_path)

        # 音频编码器同样按需懒加载（~189MB q4）；未下载/未启用则仅文本+图像
        self._aud_path = os.path.join(self.model_dir, spec['audio_model'])
        self._aud_ok = self.enable_audio and os.path.exists(self._aud_path) and os.path.exists(self._aud_path + "_data")
        self.s_aud = None
        self._afe = None
        if self.enable_audio and not self._aud_ok:
            logger.warning('Audio encoder unavailable: %s', self._aud_path)

    def _session(self, path):
        return cpu_session(path, self.threads, arena=False, inter_threads=max(1, self.threads // 2))

    def _ensure_vision(self):
        if self.s_vis is not None:
            return
        if not self._vis_ok:
            raise RuntimeError("image embedding not enabled (vision encoder not available)")
        with self._init_lock:
            if self.s_vis is None:
                from transformers import Gemma4ImageProcessorPil
                self._ip = Gemma4ImageProcessorPil()
                self.s_vis = self._session(self._vis_path)

    def _ensure_audio(self):
        if self.s_aud is not None:
            return
        if not self._aud_ok:
            raise RuntimeError("audio embedding not enabled (audio encoder not available)")
        with self._init_lock:
            if self.s_aud is None:
                from transformers import Gemma4AudioFeatureExtractor
                self._afe = Gemma4AudioFeatureExtractor.from_pretrained(self.model_dir)
                self.s_aud = self._session(self._aud_path)

    def modalities(self) -> list:
        mods = ["text"]
        if self._vis_ok:
            mods.append("image")
        if self._aud_ok:
            mods.append("audio")
        return mods

    def dim(self) -> int:
        return self.out_dim

    def _finalize(self, last_hidden, n_tokens: int):
        inner = last_hidden[1:-1] if n_tokens > 2 else last_hidden
        v = inner.mean(axis=0)[: self.out_dim]
        return np.asarray(v, dtype=np.float32)

    def _empty_modalities(self):
        """三个模态特征各喂零行张量：声明"该模态 0 个 token"（ONNX 图要求必需输入）。"""
        e = np.zeros((0, DEFAULT_MODALITY_DIM), dtype=np.float32)
        return e, e, e

    def _embed_prefixed(self, texts):
        """自适应批量前向：
        - 短序列（≤ long_threshold token）：按长度排序每 batch_size 条一组右填充成批，屏蔽 padding 池化。
          （短序列单条算力吃不满 CPU，成批可大幅提吞吐；相邻长度相近使 padding 浪费极小。）
        - 长序列：按长度降序排列，按累计 token 预算分批。
        结果顺序与输入一致。
        """
        n = len(texts)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float32), 0
        empty_img, empty_vid, empty_aud = self._empty_modalities()
        tok = self.tok  # 初始化时已配置 no_padding + enable_truncation(max_seq_tokens)，运行期只读 → 并发安全
        all_ids = [tok.encode(t).ids for t in texts]
        lengths = [len(x) for x in all_ids]
        check_tokens(sum(lengths), self.max_total_tokens)
        out = [None] * n

        def _run(arr, am):
            return self.s_txt.run(None, {
                "input_ids": arr, "attention_mask": am,
                "image_features": empty_img, "video_features": empty_vid, "audio_features": empty_aud,
            })[self._txt_out.index("last_hidden_state")]

        def _pool(lh, L):
            pooled = lh[1:L - 1].mean(axis=0) if L > 2 else lh[:L].mean(axis=0)
            return np.asarray(pooled[: self.out_dim], dtype=np.float32)

        # 短/长分组
        short = [i for i in range(n) if lengths[i] <= self.long_threshold]
        long_ = [i for i in range(n) if lengths[i] > self.long_threshold]

        # ---- 短序列：长度排序后成批 ----
        short.sort(key=lambda i: lengths[i])
        for g in range(0, len(short), self.batch_size):
            idxs = short[g:g + self.batch_size]
            seqs = [all_ids[k] for k in idxs]
            maxlen = max(len(s) for s in seqs)
            arr = np.zeros((len(seqs), maxlen), dtype=np.int64)
            am = np.zeros((len(seqs), maxlen), dtype=np.int64)
            for r, s in enumerate(seqs):
                arr[r, :len(s)] = s
                am[r, :len(s)] = 1
            lh_all = _run(arr, am)
            for r, k in enumerate(idxs):
                out[k] = _pool(lh_all[r], len(seqs[r]))

        # ---- 长序列：按 token 预算成子批 ----
        # 单条长序列按长度降序排，累计 token 达预算即切子批（单条超过预算则独占一批）。
        # 子批内右填充到组内最长、屏蔽 padding 池化；避免把一整批长文拼成一次超长前向而卡死。
        long_.sort(key=lambda i: lengths[i], reverse=True)
        i = 0
        while i < len(long_):
            group = [long_[i]]
            budget = lengths[long_[i]]
            i += 1
            while i < len(long_) and budget + lengths[long_[i]] <= self.max_tokens_per_forward:
                budget += lengths[long_[i]]
                group.append(long_[i])
                i += 1
            seqs = [all_ids[k] for k in group]
            maxlen = max(len(s) for s in seqs)
            arr = np.zeros((len(seqs), maxlen), dtype=np.int64)
            am = np.zeros((len(seqs), maxlen), dtype=np.int64)
            for r, s in enumerate(seqs):
                arr[r, :len(s)] = s
                am[r, :len(s)] = 1
            lh_all = _run(arr, am)
            for r, k in enumerate(group):
                out[k] = _pool(lh_all[r], len(seqs[r]))

        return np.stack(out), sum(lengths)

    def embed_multimodal(self, docs: list, input_type: str | None = None,
                         title: str | None = None):
        """图文音交错编码：每篇文档（list of parts）→ 一个向量。

        docs: list[list[dict]]，每个 part 是
              {"type":"text","text":str}、
              {"type":"image","image":PIL.Image | str}、
              {"type":"audio","audio":ndarray|bytes|str}
        返回 (np.ndarray[len(docs), out_dim], truncated:bool)。

        条件加载：只有出现 image part 才 _ensure_vision()，只有出现 audio part 才
        _ensure_audio()；纯文本文档全程不碰任何旁路编码器。
        前缀（input_type/title）作为文档最前面的一个虚拟 text 段加入。

        采用官方 processor 的包裹格式：图像 {boi}{IMG×n}{eoi}、音频 {boa}{AUD×n}{eoa}，
        真实特征分别按出现顺序累加到 image_features / audio_features 两个旁路张量。
        """
        n = len(docs)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float32), False

        has_image = any(p.get("type") == "image" for d in docs for p in d)
        has_audio = any(p.get("type") == "audio" for d in docs for p in d)
        if has_image:
            self._ensure_vision()
        if has_audio:
            self._ensure_audio()

        prefix = apply_input_prefix(self.spec, "", input_type, title)
        max_len = self.max_seq_tokens
        empty_vid = np.zeros((0, DEFAULT_MODALITY_DIM), dtype=np.float32)

        tok = self.tok_mm  # 初始化时已配置 no_padding + no_truncation，运行期只读 → 并发安全

        truncated = False
        out = []
        total = 0
        for parts in docs:
            ids = [self.BOS]
            img_feats = []
            aud_feats = []
            if prefix:
                ids += tok.encode(prefix, add_special_tokens=False).ids
            for p in parts:
                kind = p.get("type")
                if kind == "text":
                    ids += tok.encode(p["text"], add_special_tokens=False).ids
                elif kind == "image":
                    img = p["image"]
                    if isinstance(img, str):  # 兜底：允许直接传图片规格（path/data-url/base64）
                        import base64 as _b64
                        import io as _io

                        from PIL import Image as _Image
                        spec = img
                        if spec.startswith("data:"):
                            spec = spec.split(",", 1)[1]
                        if os.path.isabs(spec) and os.path.exists(spec):
                            img = _Image.open(spec).convert("RGB")
                        else:
                            img = _Image.open(_io.BytesIO(_b64.b64decode(spec))).convert("RGB")
                    pv = self._ip(images=[img], return_tensors="np")
                    pixel_values = np.asarray(pv["pixel_values"], dtype=np.float32)
                    pos_ids = np.asarray(pv["image_position_ids"], dtype=np.int64)
                    f = self.s_vis.run(None, {"pixel_values": pixel_values,
                                              "pixel_position_ids": pos_ids})[0]
                    f = np.asarray(f, dtype=np.float32)
                    ids += [self.BOI_TOKEN_ID] + [self.IMAGE_TOKEN_ID] * f.shape[0] + [self.EOI_TOKEN_ID]
                    img_feats.append(f)
                elif kind == "audio":
                    a = p["audio"]
                    if isinstance(a, np.ndarray) and a.ndim == 2:  # 已算好的 (n,dim) 特征，直接复用
                        f = np.asarray(a, dtype=np.float32)
                    else:
                        f = self._audio_features(self._coerce_waveform(a))
                    ids += [self.BOA_TOKEN_ID] + [self.AUDIO_TOKEN_ID] * f.shape[0] + [self.EOA_TOKEN_ID]
                    aud_feats.append(f)
                else:
                    raise ValueError(f"unknown part type {kind!r}; expected 'text', 'image' or 'audio'")
            ids += [self.EOS]

            # 按 token 截断并保留 EOS；按剩余占位 token 数裁剪各自特征行。
            if len(ids) > max_len:
                truncated = True
                keep = ids[: max_len - 1] + [self.EOS]
                n_img_keep = sum(1 for x in keep if x == self.IMAGE_TOKEN_ID)
                n_aud_keep = sum(1 for x in keep if x == self.AUDIO_TOKEN_ID)
                if img_feats:
                    allf = np.concatenate(img_feats, axis=0)
                    img_feats = [allf[:n_img_keep]] if n_img_keep else []
                if aud_feats:
                    allf = np.concatenate(aud_feats, axis=0)
                    aud_feats = [allf[:n_aud_keep]] if n_aud_keep else []
                ids = keep

            total += len(ids)
            check_tokens(total, self.max_total_tokens)
            arr = np.array([ids], dtype=np.int64)
            am = np.ones_like(arr)
            F = np.concatenate(img_feats, axis=0) if img_feats else np.zeros((0, DEFAULT_MODALITY_DIM), dtype=np.float32)
            A = np.concatenate(aud_feats, axis=0) if aud_feats else np.zeros((0, DEFAULT_MODALITY_DIM), dtype=np.float32)
            res = self.s_txt.run(None, {
                "input_ids": arr, "attention_mask": am,
                "image_features": F, "video_features": empty_vid, "audio_features": A,
            })
            lh = res[self._txt_out.index("last_hidden_state")][0]
            out.append(self._finalize(lh, len(ids)))

        return (np.stack(out) if out else np.zeros((0, 0), dtype=np.float32)), truncated

    def embed_images(self, images: list) -> np.ndarray:
        self._ensure_vision()
        out = []
        _empty_img, empty_vid, empty_aud = self._empty_modalities()
        total = 0
        for img in images:
            pv = self._ip(images=[img], return_tensors="np")
            pixel_values = np.asarray(pv["pixel_values"], dtype=np.float32)
            pos_ids = np.asarray(pv["image_position_ids"], dtype=np.int64)
            feats = self.s_vis.run(None, {"pixel_values": pixel_values, "pixel_position_ids": pos_ids})[0]
            feats = np.asarray(feats, dtype=np.float32)
            n = feats.shape[0]
            ids = np.array([[self.BOS] + [self.IMAGE_TOKEN_ID] * n + [self.EOS]], dtype=np.int64)
            total += ids.shape[1]
            check_tokens(total, self.max_total_tokens)
            am = np.ones_like(ids)
            res = self.s_txt.run(None, {
                "input_ids": ids, "attention_mask": am,
                "image_features": feats, "video_features": empty_vid, "audio_features": empty_aud,
            })
            lh = res[self._txt_out.index("last_hidden_state")][0]
            out.append(self._finalize(lh, ids.shape[1]))
        return np.stack(out) if out else np.zeros((0, 0), dtype=np.float32)

    def _audio_features(self, waveform: np.ndarray) -> np.ndarray:
        """16kHz 单声道波形 → (n_soft_tokens, DEFAULT_MODALITY_DIM) 音频特征。"""
        self._ensure_audio()
        out = self._afe(waveform[None, :], sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="np")
        inp = np.asarray(out["input_features"], dtype=np.float32)
        mask = np.asarray(out["input_features_mask"], dtype=bool)
        feats = self.s_aud.run(None, {"input_features": inp, "input_features_mask": mask})[0]
        return np.asarray(feats, dtype=np.float32)

    @staticmethod
    def _coerce_waveform(a) -> np.ndarray:
        """把 part 的音频值统一成 16kHz 单声道 float32 波形。"""
        if isinstance(a, np.ndarray):
            return a.astype(np.float32).reshape(-1)
        if isinstance(a, (bytes, bytearray)):
            return decode_wav_to_waveform(bytes(a))
        if isinstance(a, str):
            import base64 as _b64
            spec = a
            if spec.startswith("data:"):
                spec = spec.split(",", 1)[1]
            if os.path.isabs(spec) and os.path.exists(spec):
                with open(spec, "rb") as fh:
                    return decode_wav_to_waveform(fh.read())
            return decode_wav_to_waveform(_b64.b64decode(spec))
        raise ValueError(f"unsupported audio value type: {type(a)!r}")

    def embed_audio(self, audios: list) -> np.ndarray:
        """纯音频编码：每个元素可为 16kHz float32 波形(ndarray) / WAV bytes / path|b64|data-url 字符串。"""
        self._ensure_audio()
        out = []
        empty_img, empty_vid, _ = self._empty_modalities()
        total = 0
        for a in audios:
            feats = self._audio_features(self._coerce_waveform(a))
            n = feats.shape[0]
            ids = np.array([[self.BOS, self.BOA_TOKEN_ID] + [self.AUDIO_TOKEN_ID] * n
                            + [self.EOA_TOKEN_ID, self.EOS]], dtype=np.int64)
            total += ids.shape[1]
            check_tokens(total, self.max_total_tokens)
            am = np.ones_like(ids)
            res = self.s_txt.run(None, {
                "input_ids": ids, "attention_mask": am,
                "image_features": empty_img, "video_features": empty_vid, "audio_features": feats,
            })
            lh = res[self._txt_out.index("last_hidden_state")][0]
            out.append(self._finalize(lh, ids.shape[1]))
        return np.stack(out) if out else np.zeros((0, 0), dtype=np.float32)
