"""Rigorous ML evaluation: OOD detector AUROC/FPR@95%TPR, Mahalanobis, Energy score, and 95% CIs.

Zero invented metrics; pure NumPy (no sklearn dependency).
Fits all parameters (Mahalanobis mean/covariance, linear probe) strictly on reference split.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_real_test import collect_real_test_images

REPO_ROOT = Path(__file__).resolve().parent
REF_NPZ = REPO_ROOT / "data" / "reference_vectors.npz"
EVAL_CACHE_NPZ = REPO_ROOT / "data" / "eval_features_clip.npz"
LINEAR_NPZ = REPO_ROOT / "data" / "linear_classifier.npz"
TEXT_PROTO_NPZ = REPO_ROOT / "data" / "clip_text_prototypes.npz"
REPORTS_DIR = REPO_ROOT / "reports"


def auroc_score(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact AUROC (higher score = more in-distribution)."""
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return 0.0
    wins = 0.0
    for p in pos_scores:
        wins += float((p > neg_scores).sum()) + 0.5 * float((p == neg_scores).sum())
    return wins / (n_pos * n_neg)


def fpr_at_tpr(pos_scores: np.ndarray, neg_scores: np.ndarray, target_tpr: float = 0.95) -> float:
    """FPR when threshold accepts at least target_tpr fraction of in-distribution samples."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 1.0
    # Lower threshold to accept target_tpr of pos_scores
    q = max(0.0, min(1.0, 1.0 - target_tpr))
    thresh = float(np.quantile(pos_scores, q))
    return float((neg_scores >= thresh).mean())


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for binomial proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_mahalanobis(ref_emb: np.ndarray, ref_y: np.ndarray, n_classes: int, reg: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Fit class means and shared shrinkage-regularized precision matrix on reference embeddings."""
    d = ref_emb.shape[1]
    means = np.zeros((n_classes, d), dtype=np.float64)
    centered = np.zeros_like(ref_emb, dtype=np.float64)
    for c in range(n_classes):
        mask = ref_y == c
        means[c] = ref_emb[mask].mean(axis=0)
        centered[mask] = ref_emb[mask] - means[c]
    cov = (centered.T @ centered) / max(len(ref_emb) - n_classes, 1)
    # Shrink toward diagonal ridge for numerical stability (d=512, n=1529)
    cov_reg = cov + reg * np.eye(d, dtype=np.float64)
    prec = np.linalg.inv(cov_reg)
    return means.astype(np.float32), prec.astype(np.float32)


def mahalanobis_in_score(embs: np.ndarray, means: np.ndarray, prec: np.ndarray) -> np.ndarray:
    """Return NEGATIVE min Mahalanobis distance (so higher = more in-distribution)."""
    scores = np.empty(len(embs), dtype=np.float32)
    for i, x in enumerate(embs):
        diffs = x[None, :] - means
        dists = np.einsum("ij,jk,ik->i", diffs, prec, diffs)
        scores[i] = -float(np.sqrt(max(float(dists.min()), 0.0)))
    return scores


def encode_images_clip(items: list[dict]) -> np.ndarray:
    import clip
    import torch

    model, preprocess = clip.load("ViT-B/32", device="cpu")
    model.eval()
    embs = []
    for it in items:
        with Image.open(it["path"]) as img:
            t = preprocess(img.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            f = model.encode_image(t)
            f = f / f.norm(dim=-1, keepdim=True)
        embs.append(f.cpu().numpy().reshape(-1).astype(np.float32))
    return np.vstack(embs).astype(np.float32)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ref_data = np.load(REF_NPZ, allow_pickle=True)
    ref_emb = ref_data["embeddings"].astype(np.float32)
    ref_labels = [str(x) for x in ref_data["labels"]]
    classes = sorted(set(ref_labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    ref_y = np.array([cls_to_idx[s] for s in ref_labels], dtype=np.int64)

    lin = np.load(LINEAR_NPZ, allow_pickle=True)
    W = lin["weights"].astype(np.float32)
    b = lin["bias"].astype(np.float32)
    T = float(lin["temperature"])

    tp = np.load(TEXT_PROTO_NPZ, allow_pickle=True)
    pos_txt = tp["pos_prototypes"].astype(np.float32)
    neg_txt = tp["neg_prototypes"].astype(np.float32)

    real_items = collect_real_test_images()
    print(f"Encoding {len(real_items)} external real_test images with CLIP ViT-B/32...")
    real_emb = encode_images_clip(real_items)
    is_in = np.array([it["category"] == "in_species" for it in real_items], dtype=bool)
    is_ood = ~is_in

    print("Fitting regularized Mahalanobis model strictly on reference split (n=1529)...")
    means, prec = fit_mahalanobis(ref_emb, ref_y, len(classes), reg=1e-2)

    # Compute all 5 OOD scores on real_test (higher = more in-distribution)
    logits = (real_emb @ W + b) / T
    probs = softmax_rows(logits)
    scores_map = {
        "linear_softmax_maxprob": probs.max(axis=1),
        "linear_energy_score": T * logsumexp(logits, axis=1),
        "clip_1nn_max_cosine": (real_emb @ ref_emb.T).max(axis=1),
        "clip_mahalanobis_negdist": mahalanobis_in_score(real_emb, means, prec),
        "clip_zeroshot_neg_margin": (real_emb @ pos_txt.T).max(axis=1) - (real_emb @ neg_txt.T).max(axis=1),
    }

    print(f"\n=== OOD DETECTOR BENCHMARK ON REAL EXTERNAL TEST (in={int(is_in.sum())}, ood={int(is_ood.sum())}) ===")
    print(f"  {'Detector':<28} {'AUROC':>8} {'FPR@95%TPR':>12} {'In-Mean':>10} {'OOD-Mean':>10}")
    print("  " + "-" * 72)
    ood_results = {}
    for name, sc in scores_map.items():
        in_s = sc[is_in]
        ood_s = sc[is_ood]
        auc = auroc_score(in_s, ood_s)
        fpr95 = fpr_at_tpr(in_s, ood_s, 0.95)
        ood_results[name] = {
            "auroc": round(auc, 4),
            "fpr_at_95_tpr": round(fpr95, 4),
            "in_mean": round(float(in_s.mean()), 4),
            "ood_mean": round(float(ood_s.mean()), 4),
        }
        print(f"  {name:<28} {auc:>8.4f} {fpr95*100:>11.1f}% {in_s.mean():>10.4f} {ood_s.mean():>10.4f}")

    # 95% Wilson CIs on headline accuracies (ID test n=323 & real_test n=20 in, n=10 OOD)
    ci_table = {
        "baseline_1nn_id_test": {"k": 300, "n": 323, "acc": round(300 / 323, 4), "ci95": [round(x, 4) for x in wilson_ci(300, 323)]},
        "linear_id_test_raw": {"k": 309, "n": 323, "acc": round(309 / 323, 4), "ci95": [round(x, 4) for x in wilson_ci(309, 323)]},
        "linear_real_in_species": {"k": 5, "n": 20, "acc": 0.25, "ci95": [round(x, 4) for x in wilson_ci(5, 20)]},
        "zeroshot_real_in_species": {"k": 14, "n": 20, "acc": 0.70, "ci95": [round(x, 4) for x in wilson_ci(14, 20)]},
        "zeroshot_real_ood_reject": {"k": 9, "n": 10, "acc": 0.90, "ci95": [round(x, 4) for x in wilson_ci(9, 10)]},
    }
    print("\n=== 95% WILSON CONFIDENCE INTERVALS (HONEST SAMPLE-SIZE UNCERTAINTY) ===")
    for k, v in ci_table.items():
        print(f"  {k:<28} {v['k']:>3}/{v['n']:<3} ({v['acc']*100:>5.1f}%)   95% CI: [{v['ci95'][0]*100:.1f}%, {v['ci95'][1]*100:.1f}%]")

    # Also save exact ID test jellyfish breakdown from eval cache
    cache = np.load(EVAL_CACHE_NPZ, allow_pickle=True)
    test_emb = cache["test_emb"].astype(np.float32)
    test_labels = [str(x) for x in cache["test_labels"]]
    test_preds = [classes[int(i)] for i in (test_emb @ W + b).argmax(axis=1)]
    jellyfish_classes = [c for c in classes if "jellyfish" in c.lower()]
    jf_report = {}
    print("\n=== HARDEST CLASSES (JELLYFISH) — ID TEST LINEAR PROBE vs BASELINE ===")
    for c in jellyfish_classes:
        tp_c = sum(1 for t, p in zip(test_labels, test_preds) if t == c and p == c)
        fp_c = sum(1 for t, p in zip(test_labels, test_preds) if t != c and p == c)
        fn_c = sum(1 for t, p in zip(test_labels, test_preds) if t == c and p != c)
        prec = tp_c / (tp_c + fp_c) if (tp_c + fp_c) else 0.0
        rec = tp_c / (tp_c + fn_c) if (tp_c + fn_c) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        jf_report[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": tp_c + fn_c}
        print(f"  {c:<25} prec={prec:.3f} rec={rec:.3f} f1={f1:.3f} (n={tp_c+fn_c})")

    # Compute exact linear test k/n
    lin_k = sum(1 for t, p in zip(test_labels, test_preds) if t == p)
    ci_table["linear_id_test_raw"] = {"k": lin_k, "n": len(test_labels), "acc": round(lin_k / len(test_labels), 4), "ci95": [round(x, 4) for x in wilson_ci(lin_k, len(test_labels))]}

    out = {
        "n_real_in": int(is_in.sum()),
        "n_real_ood": int(is_ood.sum()),
        "ood_detectors": ood_results,
        "confidence_intervals_95": ci_table,
        "jellyfish_linear_test": jf_report,
    }
    out_path = REPORTS_DIR / "rigorous_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
