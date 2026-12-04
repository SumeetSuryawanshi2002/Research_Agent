"""
Embedding-based reranker backed by an Ollama server (open-weight embedding models such as
qwen3-embedding:0.6b or bge-m3). Drop-in alternative to the Infinity server: no extra service.
"""

from __future__ import annotations

import os
from typing import List

import requests
import torch

from .base_reranker import BaseSemanticSearcher


class OllamaSemanticSearcher(BaseSemanticSearcher):
    def __init__(self, api_base: str | None = None, model_name: str | None = None, timeout: float = 120.0):
        self.api_base = (api_base or os.getenv("ODS_EMBED_API_BASE") or os.getenv("OLLAMA_HOST_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.model_name = model_name or os.getenv("ODS_EMBED_MODEL", "qwen3-embedding:0.6b")
        self.timeout = timeout

    def _get_embeddings(self, texts: List[str]) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, 1))
        # Ollama embeds a whole batch in one call; keep batches moderate for long web chunks.
        vectors: List[List[float]] = []
        for start in range(0, len(texts), 64):
            batch = [t[:8000] for t in texts[start:start + 64]]
            response = requests.post(
                f"{self.api_base}/api/embed", json={"model": self.model_name, "input": batch}, timeout=self.timeout
            )
            response.raise_for_status()
            vectors.extend(response.json()["embeddings"])
        emb = torch.tensor(vectors, dtype=torch.float32)
        return torch.nn.functional.normalize(emb, dim=-1)
