"""Local FinBERT (ProsusAI/finbert) sentiment, CPU only. The model is downloaded once with
`imrl models` into storage/models/ and then loaded with local_files_only, so routine runs make no
network calls. If torch/transformers or the model are missing, `load()` returns None with a reason
and the event pipeline records sentiment as unavailable instead of failing."""
from __future__ import annotations

import os
from pathlib import Path


def model_dir(settings) -> Path:
    return settings.root / "storage" / "models" / "hf"


def _env(settings) -> None:
    os.environ.setdefault("HF_HOME", str(model_dir(settings)))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


def download(settings, repo_id: str) -> str:
    """One-time download of the model snapshot (~440 MB). Returns the local path."""
    _env(settings)
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id, allow_patterns=["*.json", "*.txt", "*.safetensors"],
                             ignore_patterns=["*.h5", "*.msgpack", "*.ot", "tf_*", "flax_*"])


class FinBert:
    def __init__(self, path: str, threads: int):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
        self.labels = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.revision = Path(path).name                 # snapshot folder = commit hash

    def score(self, texts: list[str], batch: int = 32) -> list[dict]:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=128, return_tensors="pt")
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1).tolist()
                for p in probs:
                    d = {self.labels[j]: float(v) for j, v in enumerate(p)}
                    d["label"] = max(("positive", "negative", "neutral"), key=lambda k: d.get(k, 0.0))
                    out.append(d)
        return out


def load(settings, repo_id: str, threads: int = 4) -> tuple[FinBert | None, str]:
    """-> (model or None, description). Never downloads."""
    _env(settings)
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(repo_id, local_files_only=True)
    except ImportError as e:
        return None, f"unavailable: nlp extra not installed ({e.name})"
    except Exception:  # noqa: BLE001 - LocalEntryNotFoundError and friends
        return None, f"unavailable: model {repo_id} not downloaded (run `imrl models`)"
    try:
        m = FinBert(path, threads)
    except Exception as e:  # noqa: BLE001
        return None, f"unavailable: {type(e).__name__}: {e}"
    return m, f"{repo_id}@{m.revision[:12]}"
