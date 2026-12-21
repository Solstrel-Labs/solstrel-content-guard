"""Zero-PyTorch ONNX Runtime engine for Solstrel Content Guard (7-head multi-label)."""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

LABELS = ("unsafe", "harassment", "hate", "violence", "self_harm", "sexual", "fraud_cyber")
CATEGORIES = LABELS[1:]

TIER_REPOS = {
    "pro": "Solstrel-Labs/solstrel-content-guard-pro",
    "small": "Solstrel-Labs/solstrel-content-guard-small",
    "nano": "Solstrel-Labs/solstrel-content-guard-nano",
}

DEFAULT_CATEGORY_THRESHOLDS = {
    "harassment": 0.50,
    "hate": 0.50,
    "violence": 0.50,
    "self_harm": 0.50,
    "sexual": 0.50,
    "fraud_cyber": 0.50,
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


@dataclass
class ModerationResult:
    """OpenAI Moderation API-compatible result from a single local CPU forward pass."""

    flagged: bool
    score: float
    categories: dict[str, bool]
    category_scores: dict[str, float]
    flagged_categories: list[str]
    latency_ms: float

    @property
    def is_safe(self) -> bool:
        return not self.flagged

    def to_dict(self) -> dict:
        return asdict(self)


class ContentGuard:
    """Local CPU multilingual content moderation classifier (7-head multi-label QUInt8 ONNX).

    Heads:
        - ``unsafe`` (generalist safety score — used as default ``score`` and ``flagged`` decision)
        - ``harassment``
        - ``hate``
        - ``violence``
        - ``self_harm``
        - ``sexual``
        - ``fraud_cyber``
    """

    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer_path: str | Path,
        *,
        threshold: float = 0.50,
        category_thresholds: Mapping[str, float] | None = None,
        mode: str = "balanced",
        max_length: int = 384,
        num_threads: int | None = None,
    ) -> None:
        if mode not in ("balanced", "strict"):
            raise ValueError("mode must be 'balanced' (overall unsafe head) or 'strict' (overall OR any category)")
        self.threshold = float(threshold)
        self.category_thresholds = dict(DEFAULT_CATEGORY_THRESHOLDS)
        if category_thresholds:
            for k, v in category_thresholds.items():
                if k not in CATEGORIES:
                    raise ValueError(f"Unknown category '{k}'. Expected one of {CATEGORIES}.")
                self.category_thresholds[k] = float(v)
        self.mode = mode
        self.max_length = int(max_length)

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="<pad>")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads or min(8, os.cpu_count() or 4)
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path = "small",
        *,
        threshold: float = 0.50,
        category_thresholds: Mapping[str, float] | None = None,
        mode: str = "balanced",
        max_length: int = 384,
        num_threads: int | None = None,
        token: str | None = None,
        revision: str | None = None,
    ) -> "ContentGuard":
        """Load a Solstrel Content Guard tier ('pro', 'small', 'nano'), HF repo ID, or local folder."""
        raw = str(model_id_or_path)
        local_dir = Path(raw)
        if local_dir.is_dir():
            onnx_file = local_dir / "onnx" / "model_quantized.onnx"
            if not onnx_file.exists():
                onnx_file = local_dir / "model_quantized.onnx"
            tok_file = local_dir / "tokenizer.json"
            if not onnx_file.exists() or not tok_file.exists():
                raise FileNotFoundError(f"Missing model_quantized.onnx or tokenizer.json in {local_dir}")
            return cls(
                onnx_file,
                tok_file,
                threshold=threshold,
                category_thresholds=category_thresholds,
                mode=mode,
                max_length=max_length,
                num_threads=num_threads,
            )

        repo_id = TIER_REPOS.get(raw.lower(), raw)
        try:
            onnx_path = hf_hub_download(
                repo_id=repo_id,
                filename="onnx/model_quantized.onnx",
                token=token,
                revision=revision,
            )
        except Exception:
            onnx_path = hf_hub_download(
                repo_id=repo_id,
                filename="model_quantized.onnx",
                token=token,
                revision=revision,
            )
        tok_path = hf_hub_download(
            repo_id=repo_id,
            filename="tokenizer.json",
            token=token,
            revision=revision,
        )
        return cls(
            onnx_path,
            tok_path,
            threshold=threshold,
            category_thresholds=category_thresholds,
            mode=mode,
            max_length=max_length,
            num_threads=num_threads,
        )

    def _probs_batch(self, texts: list[str]) -> np.ndarray:
        encs = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        logits = self.session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        return _sigmoid(logits)

    def _build_result(self, probs: np.ndarray, latency_ms: float) -> ModerationResult:
        p_unsafe = float(probs[0])
        cat_scores = {cat: round(float(probs[i]), 4) for i, cat in enumerate(CATEGORIES, start=1)}
        cat_flags = {cat: bool(cat_scores[cat] >= self.category_thresholds[cat]) for cat in CATEGORIES}
        flagged_cats = [cat for cat in CATEGORIES if cat_flags[cat]]

        if self.mode == "strict":
            score = max(p_unsafe, max(cat_scores.values()))
            flagged = bool(p_unsafe >= self.threshold or any(cat_flags.values()))
        else:
            score = p_unsafe
            flagged = bool(p_unsafe >= self.threshold)

        return ModerationResult(
            flagged=flagged,
            score=round(score, 4),
            categories=cat_flags,
            category_scores=cat_scores,
            flagged_categories=flagged_cats,
            latency_ms=round(latency_ms, 2),
        )

    def scan(self, text: str) -> ModerationResult:
        """Moderate a single string on local CPU."""
        t0 = time.perf_counter()
        probs = self._probs_batch([text])[0]
        lat = (time.perf_counter() - t0) * 1000.0
        return self._build_result(probs, lat)

    def scan_batch(self, texts: Iterable[str], batch_size: int = 32) -> list[ModerationResult]:
        """Moderate a batch of strings on local CPU."""
        items = list(texts)
        if not items:
            return []
        results: list[ModerationResult] = []
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            t0 = time.perf_counter()
            probs = self._probs_batch(chunk)
            per_item_ms = ((time.perf_counter() - t0) * 1000.0) / len(chunk)
            for row in probs:
                results.append(self._build_result(row, per_item_ms))
        return results
