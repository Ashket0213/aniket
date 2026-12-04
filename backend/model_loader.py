# backend/model_loader.py
"""
Embedding model loading, architecture/dimension validation, device detection,
and reproducible model-bound index management for LawBot 2.0.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - optional heavy dependency
    torch = None

try:
    from sentence_transformers import SentenceTransformer
except Exception as _st_err:  # pragma: no cover - optional heavy dependency
    SentenceTransformer = None
    _ST_IMPORT_ERROR = _st_err
else:
    _ST_IMPORT_ERROR = None


ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
DEFAULT_FALLBACK_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_LEGALBERT_BASE = "nlpaueb/legal-bert-base-uncased"
EXPECTED_LEGALBERT_DIM = 768
EXPECTED_MINILM_DIM = 384


@dataclass
class ModelStatus:
    """Structured status describing the active embedding model and fallback state."""

    active_model: str | None
    model_source: str
    retrieval_backend: str
    is_fine_tuned_legalbert: bool
    local_weights_present: bool
    local_weights_path: str | None
    embedding_dimension: int | None
    architecture: str | None
    device: str
    fallback_active: bool
    fallback_reason: str | None = None
    verified_probe: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(preferred: str | None = None) -> str:
    """Select execution device supporting CPU, CUDA, and Apple Silicon MPS."""
    pref = (preferred or os.getenv("EMBEDDING_DEVICE", "auto")).strip().lower()
    if pref in ("cpu", "mps", "cuda"):
        if pref == "mps" and (
            torch is None
            or not hasattr(torch.backends, "mps")
            or not torch.backends.mps.is_available()
        ):
            return "cpu"
        if pref == "cuda" and (torch is None or not torch.cuda.is_available()):
            return "cpu"
        return pref

    if torch is not None:
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    return "cpu"


def detect_local_weights(model_dir: Path | str | None = None) -> tuple[bool, Path | None]:
    """Check whether fine-tuned model weights exist in the target directory."""
    env_dir = os.getenv("LEGALBERT_MODEL_PATH", "").strip()
    target = Path(model_dir) if model_dir else (Path(env_dir) if env_dir else ROOT_DIR)
    if not target.exists():
        return False, None
    for filename in LOCAL_WEIGHT_FILES:
        candidate = target / filename
        if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 0:
            return True, candidate
    return False, None


def read_local_model_config(model_dir: Path | str | None = None) -> dict[str, Any]:
    """Read local SentenceTransformer/Transformers config metadata if present."""
    env_dir = os.getenv("LEGALBERT_MODEL_PATH", "").strip()
    target = Path(model_dir) if model_dir else (Path(env_dir) if env_dir else ROOT_DIR)
    info: dict[str, Any] = {}
    cfg_path = target / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            info["architectures"] = cfg.get("architectures", [])
            info["hidden_size"] = cfg.get("hidden_size")
            info["model_type"] = cfg.get("model_type")
            info["max_position_embeddings"] = cfg.get("max_position_embeddings")
        except (OSError, json.JSONDecodeError):
            pass
    pool_path = target / "1_Pooling" / "config.json"
    if pool_path.exists():
        try:
            pool_cfg = json.loads(pool_path.read_text(encoding="utf-8"))
            info["pooling_dimension"] = pool_cfg.get("word_embedding_dimension")
            info["pooling_mean"] = pool_cfg.get("pooling_mode_mean_tokens")
        except (OSError, json.JSONDecodeError):
            pass
    return info


def get_model_embedding_dim(model: Any) -> int | None:
    """Safely inspect the embedding dimension of a SentenceTransformer model."""
    if model is None:
        return None
    for attr in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        fn = getattr(model, attr, None)
        if callable(fn):
            try:
                dim = fn()
                if dim is not None:
                    return int(dim)
            except Exception:
                pass
    return None


def get_model_architecture(model: Any) -> str | None:
    """Extract underlying transformer architecture class name when available."""
    if model is None:
        return None
    try:
        first_mod = model[0]
        auto_model = getattr(first_mod, "auto_model", None)
        if auto_model is not None and hasattr(auto_model, "config"):
            archs = getattr(auto_model.config, "architectures", None)
            if archs:
                return str(archs[0])
            return type(auto_model).__name__
    except Exception:
        pass
    return type(model).__name__


def validate_loaded_model(
    model: Any,
    expected_dim: int | None = None,
    expected_arch_substring: str | None = None,
) -> tuple[bool, int | None, str | None, str | None]:
    """
    Validate a loaded SentenceTransformer model by checking its architecture,
    embedding dimension, and executing a test encoding probe.
    Returns (ok, dim, architecture, error_message).
    """
    if model is None:
        return False, None, None, "Model instance is None"

    dim = get_model_embedding_dim(model)
    arch = get_model_architecture(model)

    if expected_dim is not None and dim is not None and dim != expected_dim:
        return (
            False,
            dim,
            arch,
            f"Expected embedding dimension {expected_dim}, got {dim}",
        )

    if expected_arch_substring and arch and not arch.lower().startswith(expected_arch_substring.lower()):
        return (
            False,
            dim,
            arch,
            f"Expected architecture starting with '{expected_arch_substring}', got '{arch}'",
        )

    try:
        probe = model.encode(
            ["Whoever commits theft shall be punished."],
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        probe_arr = np.asarray(probe)
        if probe_arr.ndim != 2 or probe_arr.shape[0] != 1:
            return False, dim, arch, f"Unexpected probe output shape: {probe_arr.shape}"
        actual_dim = int(probe_arr.shape[1])
        if expected_dim is not None and actual_dim != expected_dim:
            return (
                False,
                actual_dim,
                arch,
                f"Probe output dim {actual_dim} != expected {expected_dim}",
            )
        if not np.all(np.isfinite(probe_arr)) or np.linalg.norm(probe_arr[0]) == 0:
            return False, actual_dim, arch, "Probe embedding contains non-finite or zero values"
        return True, actual_dim, arch, None
    except Exception as exc:
        return False, dim, arch, f"Probe encoding failed: {type(exc).__name__}: {exc}"


def load_embedding_model_with_status(
    legalbert_dir: Path | str | None = None,
    device: str | None = None,
) -> tuple[Any | None, ModelStatus]:
    """
    Attempt to load the fine-tuned LegalBERT model first; fall back cleanly to
    EMBEDDING_MODEL / all-MiniLM-L6-v2, and finally TF-IDF if unavailable.
    Never claims LegalBERT is active when a fallback is loaded.
    """
    resolved_device = resolve_device(device)
    weights_found, weights_path = detect_local_weights(legalbert_dir)
    env_dir = os.getenv("LEGALBERT_MODEL_PATH", "").strip()
    target_dir = Path(legalbert_dir) if legalbert_dir else (Path(env_dir) if env_dir else ROOT_DIR)

    if SentenceTransformer is None:
        reason = f"sentence-transformers unavailable: {_ST_IMPORT_ERROR}"
        status = ModelStatus(
            active_model=None,
            model_source="tfidf_fallback",
            retrieval_backend="tfidf",
            is_fine_tuned_legalbert=False,
            local_weights_present=weights_found,
            local_weights_path=str(weights_path) if weights_path else None,
            embedding_dimension=None,
            architecture=None,
            device="cpu",
            fallback_active=True,
            fallback_reason=reason,
            verified_probe=False,
        )
        _log_model_status(status)
        return None, status

    candidates: list[tuple[str, str, int | None, str | None]] = []
    seen: set[str] = set()

    def add_candidate(
        name: str,
        source: str,
        expected_dim: int | None,
        expected_arch: str | None,
    ) -> None:
        if name and name not in seen:
            seen.add(name)
            candidates.append((name, source, expected_dim, expected_arch))

    if weights_found:
        add_candidate(
            str(target_dir),
            "local_fine_tuned_legalbert",
            EXPECTED_LEGALBERT_DIM,
            "Bert",
        )

    env_model = os.getenv("EMBEDDING_MODEL", "").strip()
    if env_model:
        is_legalbert_id = "legal-bert" in env_model.lower()
        add_candidate(
            env_model,
            "configured_embedding_model",
            EXPECTED_LEGALBERT_DIM if is_legalbert_id else None,
            "Bert" if is_legalbert_id else None,
        )

    fallback_model = os.getenv("FALLBACK_EMBEDDING_MODEL", DEFAULT_FALLBACK_MODEL).strip()
    add_candidate(fallback_model, "minilm_fallback", None, None)

    failure_reasons: list[str] = []
    if not weights_found:
        failure_reasons.append(
            f"Fine-tuned LegalBERT weights ({'/'.join(LOCAL_WEIGHT_FILES)}) not found in {target_dir}"
        )

    for model_name, source, exp_dim, exp_arch in candidates:
        try:
            print(
                f"[model_loader] Attempting to load '{model_name}' "
                f"(source={source}, device={resolved_device})..."
            )
            model = SentenceTransformer(model_name, device=resolved_device)
            ok, dim, arch, err = validate_loaded_model(
                model,
                expected_dim=exp_dim,
                expected_arch_substring=exp_arch,
            )
            if not ok:
                reason = f"Validation failed for {model_name}: {err}"
                print(f"[model_loader] WARNING: {reason}")
                failure_reasons.append(reason)
                continue

            is_legalbert = source == "local_fine_tuned_legalbert" and dim == EXPECTED_LEGALBERT_DIM
            status = ModelStatus(
                active_model=model_name,
                model_source=source,
                retrieval_backend="sentence-transformers",
                is_fine_tuned_legalbert=is_legalbert,
                local_weights_present=weights_found,
                local_weights_path=str(weights_path) if weights_path else None,
                embedding_dimension=dim,
                architecture=arch,
                device=resolved_device,
                fallback_active=not is_legalbert,
                fallback_reason="; ".join(failure_reasons) if not is_legalbert and failure_reasons else None,
                verified_probe=True,
            )
            _log_model_status(status)
            return model, status
        except Exception as exc:
            reason = f"Failed to load '{model_name}': {type(exc).__name__}: {exc}"
            print(f"[model_loader] {reason}")
            failure_reasons.append(reason)

    status = ModelStatus(
        active_model=None,
        model_source="tfidf_fallback",
        retrieval_backend="tfidf",
        is_fine_tuned_legalbert=False,
        local_weights_present=weights_found,
        local_weights_path=str(weights_path) if weights_path else None,
        embedding_dimension=None,
        architecture=None,
        device="cpu",
        fallback_active=True,
        fallback_reason="; ".join(failure_reasons) if failure_reasons else "No neural model available",
        verified_probe=False,
    )
    _log_model_status(status)
    return None, status


def _log_model_status(status: ModelStatus) -> None:
    print(
        f"[model_loader] active_model={status.active_model} | "
        f"source={status.model_source} | backend={status.retrieval_backend} | "
        f"legalbert_active={status.is_fine_tuned_legalbert} | "
        f"dim={status.embedding_dimension} | arch={status.architecture} | "
        f"device={status.device} | fallback={status.fallback_active}"
    )
    if status.fallback_reason:
        print(f"[model_loader] fallback_reason={status.fallback_reason}")


def compute_corpus_hash(ids: list[str], texts: list[str]) -> str:
    """Compute a deterministic SHA-256 hash over ordered IDs and texts."""
    h = hashlib.sha256()
    for doc_id, text in zip(ids, texts):
        h.update(str(doc_id).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(text).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def validate_embedding_dimensions(query_emb: np.ndarray, corpus_embs: np.ndarray) -> None:
    """Ensure query and corpus embeddings share the exact same vector dimensionality."""
    if query_emb is None or corpus_embs is None:
        raise ValueError("Embeddings cannot be None for similarity calculation.")
    q_arr = np.asarray(query_emb)
    c_arr = np.asarray(corpus_embs)
    if c_arr.ndim != 2:
        raise ValueError(f"Corpus embeddings must be 2D, got shape {c_arr.shape}.")
    q_dim = q_arr.shape[-1] if q_arr.ndim >= 1 else None
    if q_dim != c_arr.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: query has dim {q_dim}, "
            f"but index has dim {c_arr.shape[1]}. Rebuild the index for the active model."
        )


def check_index_compatibility(
    emb_path: Path,
    meta_path: Path,
    expected_model: str | None,
    expected_dim: int | None,
    expected_count: int,
    expected_corpus_hash: str | None = None,
) -> tuple[bool, str]:
    """
    Verify that an on-disk embedding index matches the active model, dimension,
    row count, and optional corpus hash so embeddings from different models are never mixed.
    """
    if not emb_path.exists():
        return False, "embedding file missing"
    if not meta_path.exists():
        return False, "index metadata missing (legacy or unverified index)"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"corrupt index metadata: {exc}"

    if meta.get("model_name") != expected_model:
        return (
            False,
            f"model mismatch (index={meta.get('model_name')} vs active={expected_model})",
        )
    if expected_dim is not None and meta.get("embedding_dim") != expected_dim:
        return (
            False,
            f"dimension mismatch (index={meta.get('embedding_dim')} vs active={expected_dim})",
        )
    if meta.get("count") != expected_count:
        return (
            False,
            f"row count mismatch (index={meta.get('count')} vs corpus={expected_count})",
        )
    if expected_corpus_hash and meta.get("corpus_hash") != expected_corpus_hash:
        return False, "corpus content hash changed"

    try:
        arr = np.load(emb_path, mmap_mode="r")
        if arr.ndim != 2 or arr.shape[0] != expected_count:
            return False, f"array shape {arr.shape} does not match expected count {expected_count}"
        if expected_dim is not None and arr.shape[1] != expected_dim:
            return False, f"array dim {arr.shape[1]} != expected {expected_dim}"
    except Exception as exc:
        return False, f"failed to inspect numpy array: {exc}"

    return True, "compatible"


def save_embedding_index(
    emb_path: Path,
    meta_path: Path,
    embeddings: np.ndarray,
    ids: list[str],
    status: ModelStatus,
    corpus_hash: str,
    ids_path: Path | None = None,
) -> dict[str, Any]:
    """Persist numpy embeddings along with strict model provenance metadata."""
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(embeddings, dtype=np.float32)
    np.save(emb_path, arr)

    if ids_path is not None:
        with open(ids_path, "w", encoding="utf-8") as f:
            for item_id in ids:
                f.write(f"{item_id}\n")

    metadata = {
        "model_name": status.active_model,
        "model_source": status.model_source,
        "is_fine_tuned_legalbert": status.is_fine_tuned_legalbert,
        "architecture": status.architecture,
        "embedding_dim": int(arr.shape[1]) if arr.ndim == 2 else None,
        "count": int(arr.shape[0]) if arr.ndim >= 1 else 0,
        "corpus_hash": corpus_hash,
        "device": status.device,
        "dtype": str(arr.dtype),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
