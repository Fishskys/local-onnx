import numpy as np

from shared import apply_input_prefix

from .onnx import OnnxBackend


class EmbeddingBackend(OnnxBackend):
    def modalities(self):
        return ["text"]

    def dim(self):
        width = self.session.get_outputs()[0].shape[-1]
        if not isinstance(width, int):
            _, batch = next(self._batches(["dimension probe"]))
            width = self._forward(batch)[0].shape[-1]
        return width

    def embed(self, texts, input_type=None, title=None):
        return self._embed_prefixed([apply_input_prefix(self.spec, t, input_type, title) for t in texts])

    def _embed_prefixed(self, texts):
        rows = None
        tokens = 0
        for indices, batch in self._batches(texts):
            vectors, mask, count = self._forward(batch)
            tokens += count
            if vectors.ndim == 3:
                if self.spec["pooling"] == "mean":
                    vectors = np.einsum("bth,bt->bh", vectors, mask.astype(np.float32))
                    vectors /= np.maximum(mask.sum(axis=1, keepdims=True), 1)
                else:
                    vectors = vectors[:, 0]
            if vectors.ndim != 2:
                raise ValueError(f"Unexpected embedding shape: {vectors.shape}")
            vectors = vectors[:, : self.spec["dimension"]]
            if rows is None:
                rows = np.empty((len(texts), vectors.shape[1]), dtype=vectors.dtype)
            rows[indices] = vectors
            del vectors
        if rows is None:
            raise ValueError('Empty embedding batch')
        return rows, tokens
