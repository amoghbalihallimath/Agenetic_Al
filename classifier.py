"""Hybrid species classifier: calibrated CLIP linear probe + zero-shot text + negative-prompt OOD gate."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from validators import check_image_quality

REPO_ROOT = Path(__file__).resolve().parent


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)


def load_linear_artifacts(weights_path: Path, config_path: Path, metadata_path: Path) -> Dict[str, Any]:
    """Load non-pickle model weights, config, and species metadata."""
    data = np.load(weights_path, allow_pickle=True)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    with open(metadata_path, "r", encoding="utf-8") as f:
        meta_list = json.load(f)
    metadata = {entry["name"]: entry for entry in meta_list}
    return {
        "weights": data["weights"].astype(np.float32),
        "bias": data["bias"].astype(np.float32),
        "classes": [str(c) for c in data["classes"]],
        "temperature": float(data["temperature"]),
        "config": config,
        "metadata": metadata,
    }


def score_embedding(
    embedding: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    classes: List[str],
    temperature: float,
    rejection_threshold: float,
    uncertain_upper_threshold: float,
    uncertain_margin_threshold: float,
    metadata: Dict[str, Dict[str, Any]],
    pos_prototypes: Optional[np.ndarray] = None,
    neg_prototypes: Optional[np.ndarray] = None,
    neg_prompts: Optional[List[str]] = None,
    ref_embeddings: Optional[np.ndarray] = None,
    ref_labels: Optional[List[str]] = None,
    ref_paths: Optional[List[str]] = None,
    ood_margin_threshold: float = 0.0,
    hybrid_alpha: float = 0.5,
    mode: str = "zeroshot",
) -> Dict[str, Any]:
    """Score a single normalized CLIP embedding.

    Modes:
      - "zeroshot" (default): zero-shot CLIP text classifier + negative-prompt OOD gate (best on real web photos)
      - "hybrid": 50/50 blend of calibrated linear probe and zero-shot CLIP + negative-prompt OOD gate
      - "linear": calibrated linear probe only (best on NA_Fish_Dataset studio trays; weak on web OOD)
    """
    mode = mode.lower().strip()
    if mode not in {"zeroshot", "hybrid", "linear"}:
        mode = "zeroshot"

    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm

    logits = (vec @ weights + bias) / max(temperature, 1e-6)
    lin_probs = softmax(logits)

    ood_passed = True
    ood_margin: Optional[float] = None
    ood_closest_neg: Optional[str] = None
    zs_probs: Optional[np.ndarray] = None
    has_text = pos_prototypes is not None and neg_prototypes is not None

    if has_text:
        pos_sim = vec @ pos_prototypes.T
        neg_sim = vec @ neg_prototypes.T
        max_pos = float(pos_sim.max())
        neg_idx = int(neg_sim.argmax())
        max_neg = float(neg_sim[neg_idx])
        ood_margin = round(max_pos - max_neg, 4)
        ood_passed = (max_pos - max_neg) >= ood_margin_threshold
        if neg_prompts and neg_idx < len(neg_prompts):
            ood_closest_neg = neg_prompts[neg_idx]
        zs_probs = softmax(pos_sim * 50.0)

    if mode == "zeroshot" and zs_probs is not None:
        final_probs = zs_probs
        score_type = "zeroshot_probability"
        use_ood_gate = True
    elif mode == "hybrid" and zs_probs is not None:
        final_probs = (1.0 - hybrid_alpha) * lin_probs + hybrid_alpha * zs_probs
        score_type = "hybrid_probability"
        use_ood_gate = True
    else:
        final_probs = lin_probs
        score_type = "calibrated_probability"
        use_ood_gate = False
        mode = "linear"

    # Quick preview of what each mode predicts (great for spotting domain shift)
    mode_comparison: Dict[str, Dict[str, Any]] = {
        "linear": {
            "species": classes[int(lin_probs.argmax())],
            "probability": round(float(lin_probs.max()), 4),
        }
    }
    if zs_probs is not None:
        hy_probs = (1.0 - hybrid_alpha) * lin_probs + hybrid_alpha * zs_probs
        mode_comparison["zeroshot"] = {
            "species": classes[int(zs_probs.argmax())] if ood_passed else "Unknown Species",
            "probability": round(float(zs_probs.max()), 4),
        }
        mode_comparison["hybrid"] = {
            "species": classes[int(hy_probs.argmax())] if ood_passed else "Unknown Species",
            "probability": round(float(hy_probs.max()), 4),
        }

    order = np.argsort(-final_probs)
    top_candidates = []
    for i in order[:3]:
        idx = int(i)
        entry = {
            "species": classes[idx],
            "probability": round(float(final_probs[idx]), 4),
            "linear_probability": round(float(lin_probs[idx]), 4),
        }
        if zs_probs is not None:
            entry["zeroshot_probability"] = round(float(zs_probs[idx]), 4)
        top_candidates.append(entry)

    top1_species = top_candidates[0]["species"]
    top1_idx = int(order[0])
    top1_prob = float(final_probs[top1_idx])
    top2_prob = float(final_probs[int(order[1])]) if len(order) > 1 else 0.0
    margin = top1_prob - top2_prob

    # Retrieve closest reference photos for visual explainability
    similar_examples: List[Dict[str, Any]] = []
    if ref_embeddings is not None and ref_labels is not None and ref_paths is not None:
        sims = ref_embeddings @ vec
        top_ref = np.argsort(-sims)[:3]
        for ri in top_ref:
            ridx = int(ri)
            similar_examples.append({
                "index": ridx,
                "species": ref_labels[ridx],
                "cosine_similarity": round(float(sims[ridx]), 4),
                "image_url": f"/reference-image/{ridx}",
            })

    # Rejection rule:
    # - With OOD gate active (zeroshot / hybrid): reject if negative prompts beat positive species prompts
    # - Linear mode: fall back to calibrated probability threshold
    if use_ood_gate:
        rejected = not ood_passed
        is_uncertain = (not rejected) and (
            top1_prob < uncertain_upper_threshold or margin < uncertain_margin_threshold
        )
    else:
        rejected = top1_prob < rejection_threshold
        is_uncertain = (not rejected) and (
            top1_prob < uncertain_upper_threshold or margin < uncertain_margin_threshold
        )

    base_fields = {
        "mode": mode,
        "score": round(top1_prob, 4),
        "score_type": score_type,
        "confidence": round(top1_prob * 100.0, 2),
        "linear_score": round(float(lin_probs[top1_idx]), 4),
        "zeroshot_score": round(float(zs_probs[top1_idx]), 4) if zs_probs is not None else None,
        "margin": round(margin, 4),
        "ood_passed": ood_passed,
        "ood_margin": ood_margin,
        "ood_closest_negative": ood_closest_neg,
        "rejected": rejected,
        "is_uncertain": is_uncertain,
        "top_candidates": top_candidates,
        "similar_examples": similar_examples,
        "mode_comparison": mode_comparison,
    }

    if rejected:
        reason = (
            f"Image matched out-of-distribution prompt '{ood_closest_neg}' more closely than any listed species (OOD margin {ood_margin:+.3f})."
            if (not ood_passed and ood_closest_neg is not None)
            else f"Score ({top1_prob:.2f}) is below rejection threshold ({rejection_threshold:.2f})."
        )
        return {
            **base_fields,
            "species": "Unknown Species",
            "scientific_name": "",
            "habitat": "",
            "diet": "",
            "type": "unknown",
            "explanation": f"{reason} Closest listed species was {top1_species}.",
        }

    meta = metadata.get(top1_species, {})
    return {
        **base_fields,
        "species": top1_species,
        "scientific_name": meta.get("scientific_name", ""),
        "habitat": meta.get("habitat", ""),
        "diet": meta.get("diet", ""),
        "type": meta.get("type", "unknown"),
        "explanation": (
            f"Predicted {top1_species} ({score_type.replace('_', ' ')}: {top1_prob:.2f}, "
            f"margin over 2nd candidate: {margin:.2f})."
        ),
    }


class SpeciesClassifier:
    """Single-instance CLIP ViT-B/32 + hybrid linear/zero-shot classifier + OOD gate + explainability."""

    def __init__(
        self,
        weights_path: str | Path = REPO_ROOT / "data" / "linear_classifier.npz",
        config_path: str | Path = REPO_ROOT / "data" / "model_config.json",
        metadata_path: str | Path = REPO_ROOT / "species.json",
        text_proto_path: str | Path = REPO_ROOT / "data" / "clip_text_prototypes.npz",
        ref_index_path: str | Path = REPO_ROOT / "data" / "reference_vectors.npz",
        device: str = "cpu",
    ) -> None:
        import clip
        import torch

        self.device = device
        self._torch = torch
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        self.model.eval()

        artifacts = load_linear_artifacts(Path(weights_path), Path(config_path), Path(metadata_path))
        self.weights = artifacts["weights"]
        self.bias = artifacts["bias"]
        self.classes = artifacts["classes"]
        self.temperature = artifacts["temperature"]
        self.config = artifacts["config"]
        self.metadata = artifacts["metadata"]

        # Load zero-shot text prototypes for OOD gate & hybrid scoring
        self.pos_prototypes: Optional[np.ndarray] = None
        self.neg_prototypes: Optional[np.ndarray] = None
        self.neg_prompts: Optional[List[str]] = None
        tp_path = Path(text_proto_path)
        if tp_path.exists():
            tp = np.load(tp_path, allow_pickle=True)
            tp_classes = [str(c) for c in tp["classes"]]
            if tp_classes == self.classes:
                self.pos_prototypes = tp["pos_prototypes"].astype(np.float32)
                self.neg_prototypes = tp["neg_prototypes"].astype(np.float32)
                self.neg_prompts = [str(p) for p in tp["neg_prompts"]]

        # Load reference embeddings for "closest known examples" explainability
        self.ref_embeddings: Optional[np.ndarray] = None
        self.ref_labels: Optional[List[str]] = None
        self.ref_paths: Optional[List[str]] = None
        rp_path = Path(ref_index_path)
        if rp_path.exists():
            rp = np.load(rp_path, allow_pickle=True)
            self.ref_embeddings = rp["embeddings"].astype(np.float32)
            self.ref_labels = [str(x) for x in rp["labels"]]
            self.ref_paths = [str(x) for x in rp["rel_paths"]]

    def get_reference_image_path(self, idx: int) -> Optional[Path]:
        if self.ref_paths is None or idx < 0 or idx >= len(self.ref_paths):
            return None
        candidate = (REPO_ROOT / self.ref_paths[idx]).resolve()
        try:
            candidate.relative_to(REPO_ROOT.resolve())
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def encode_image(self, image_bytes: bytes) -> np.ndarray:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_rgb = img.convert("RGB")
            tensor = self.preprocess(img_rgb).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            feat = self.model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().reshape(-1).astype(np.float32)

    def predict(self, image_bytes: bytes, mode: str = "zeroshot") -> Dict[str, Any]:
        t0 = time.perf_counter()
        quality_warnings = check_image_quality(image_bytes)
        emb = self.encode_image(image_bytes)
        res = score_embedding(
            emb,
            self.weights,
            self.bias,
            self.classes,
            self.temperature,
            float(self.config["rejection_threshold"]),
            float(self.config["uncertain_upper_threshold"]),
            float(self.config["uncertain_margin_threshold"]),
            self.metadata,
            pos_prototypes=self.pos_prototypes,
            neg_prototypes=self.neg_prototypes,
            neg_prompts=self.neg_prompts,
            ref_embeddings=self.ref_embeddings,
            ref_labels=self.ref_labels,
            ref_paths=self.ref_paths,
            mode=mode,
        )
        res["quality_warnings"] = quality_warnings
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res
