from .onnx import OnnxBackend


class RerankBackend(OnnxBackend):
    ranker = True

    def modalities(self):
        return ["rerank"]

    def rerank(self, query, documents):
        scores = [0.0] * len(documents)
        for indices, batch in self._batches([(query, doc) for doc in documents]):
            logits, _, _ = self._forward(batch)
            if logits.ndim == 2:
                logits = logits[:, 0]
            if logits.ndim != 1:
                raise ValueError(f"Unexpected reranker shape: {logits.shape}")
            for index, score in zip(indices, logits.tolist(), strict=True):
                scores[index] = score
        return scores
