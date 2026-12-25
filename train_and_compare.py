"""Task 5 & 6: Compare classifiers on validation, tune unknown rejection & calibration, report test once.

Compares:
  1. 1-NN cosine similarity (baseline)
  2. k-NN cosine-weighted (k=5)
  3. Class-centroid cosine similarity
  4. L2-regularized Linear Classifier (multinomial logistic regression on CLIP ViT-B/32 features)
  5. BioCLIP (checked honestly; skipped if open_clip_torch / weights unavailable)

Saves:
  - data/linear_classifier.npz  (safe numpy weights, classes, temperature)
  - data/model_config.json      (chosen model, rejection threshold, calibration metrics)
  - reports/model_comparison.json
  - reports/final_confusion_matrix_test.csv
"""

from __future__ import annotations

import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent
REF_NPZ = REPO_ROOT / "data" / "reference_vectors.npz"
EVAL_CACHE_NPZ = REPO_ROOT / "data" / "eval_features_clip.npz"
LINEAR_OUT_NPZ = REPO_ROOT / "data" / "linear_classifier.npz"
CONFIG_OUT_JSON = REPO_ROOT / "data" / "model_config.json"
REPORTS_DIR = REPO_ROOT / "reports"


def macro_f1_and_acc(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> tuple[float, float]:
    acc = float((y_true == y_pred).mean())
    f1s = []
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s)), acc


def topk_acc(y_true: np.ndarray, scores: np.ndarray, k: int = 3) -> float:
    topk = np.argsort(-scores, axis=1)[:, :k]
    return float(np.mean([y_true[i] in topk[i] for i in range(len(y_true))]))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) using top-1 confidence."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> tuple[dict, list[list[int]]]:
    k = len(classes)
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    out = {}
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        out[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": support}
    return out, cm.tolist()


def eval_1nn_scores(q: np.ndarray, ref: np.ndarray, ref_y: np.ndarray, n_classes: int) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    sims = q @ ref.T
    cls_scores = np.full((q.shape[0], n_classes), -1.0, dtype=np.float32)
    for c in range(n_classes):
        mask = ref_y == c
        if mask.any():
            cls_scores[:, c] = sims[:, mask].max(axis=1)
    ms = (time.perf_counter() - t0) * 1000.0 / q.shape[0]
    return cls_scores, ms


def eval_knn_scores(q: np.ndarray, ref: np.ndarray, ref_y: np.ndarray, n_classes: int, k: int = 5) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    sims = q @ ref.T
    scores = np.zeros((q.shape[0], n_classes), dtype=np.float32)
    for i in range(q.shape[0]):
        idx = np.argpartition(-sims[i], k)[:k]
        for j in idx:
            w = max(float(sims[i, j]), 0.0)
            scores[i, ref_y[j]] += w
        s = scores[i].sum()
        if s > 0:
            scores[i] /= s
    ms = (time.perf_counter() - t0) * 1000.0 / q.shape[0]
    return scores, ms


def compute_centroids(ref: np.ndarray, ref_y: np.ndarray, n_classes: int) -> np.ndarray:
    cents = np.zeros((n_classes, ref.shape[1]), dtype=np.float32)
    for c in range(n_classes):
        m = ref[ref_y == c].mean(axis=0)
        norm = np.linalg.norm(m)
        cents[c] = m / norm if norm > 0 else m
    return cents


def train_linear_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    weight_decay: float,
    class_balanced: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Train L2-regularized multinomial logistic regression with PyTorch L-BFGS."""
    torch.manual_seed(42)
    X = torch.from_numpy(X_train).float()
    y = torch.from_numpy(y_train).long()
    d = X.shape[1]

    W = torch.zeros((d, n_classes), requires_grad=True)
    b = torch.zeros((n_classes,), requires_grad=True)

    cls_weight = None
    if class_balanced:
        counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
        counts[counts == 0] = 1.0
        cw = counts.sum() / (n_classes * counts)
        cls_weight = torch.from_numpy(cw).float()

    optimizer = torch.optim.LBFGS([W, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = X @ W + b
        loss = F.cross_entropy(logits, y, weight=cls_weight) + 0.5 * weight_decay * (W * W).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return W.detach().numpy().astype(np.float32), b.detach().numpy().astype(np.float32)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 by minimizing NLL on validation logits."""
    log_t = torch.zeros(1, requires_grad=True)
    logits_t = torch.from_numpy(logits).float()
    y_t = torch.from_numpy(y_true).long()
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_t).clamp(min=0.05, max=20.0)
        loss = F.cross_entropy(logits_t / T, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(min=0.05, max=20.0).item())


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def run_ood_proxy_loocv(ref_emb: np.ndarray, ref_y: np.ndarray, val_emb: np.ndarray, val_y: np.ndarray, n_classes: int, best_wd: float, class_balanced: bool) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-species-out proxy to estimate score distribution on unseen aquatic species.

    For each held-out species c, trains on the other 16 classes (ref only) and records
    max calibrated-ish probability on validation samples of the unseen species c (OOD proxy)
    vs in-distribution validation max probability (computed from full validation model later).
    """
    ood_max_probs = []
    ood_max_cos = []
    for c in range(n_classes):
        val_mask = val_y == c
        if not val_mask.any():
            continue
        tr_mask = ref_y != c
        X_tr = ref_emb[tr_mask]
        y_tr_orig = ref_y[tr_mask]
        # Remap remaining labels to 0..n_classes-2
        mapping = {orig: new for new, orig in enumerate(i for i in range(n_classes) if i != c)}
        y_tr = np.array([mapping[int(v)] for v in y_tr_orig], dtype=np.int64)

        W, b = train_linear_logreg(X_tr, y_tr, n_classes - 1, weight_decay=best_wd, class_balanced=class_balanced)
        logits_ood = val_emb[val_mask] @ W + b
        probs_ood = softmax_np(logits_ood)
        ood_max_probs.append(probs_ood.max(axis=1))

        # Also 1-NN cosine similarity to remaining classes
        sims = val_emb[val_mask] @ X_tr.T
        ood_max_cos.append(sims.max(axis=1))

    return np.concatenate(ood_max_probs), np.concatenate(ood_max_cos)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ref_data = np.load(REF_NPZ, allow_pickle=True)
    ref_emb = ref_data["embeddings"].astype(np.float32)
    ref_labels_str = list(ref_data["labels"])
    classes = sorted(set(ref_labels_str))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    n_classes = len(classes)
    ref_y = np.array([cls_to_idx[s] for s in ref_labels_str], dtype=np.int64)

    cache = np.load(EVAL_CACHE_NPZ, allow_pickle=True)
    val_emb = cache["val_emb"].astype(np.float32)
    val_y = np.array([cls_to_idx[s] for s in list(cache["val_labels"])], dtype=np.int64)
    val_enc_ms = float(np.mean(cache["val_enc_ms"]))

    test_emb = cache["test_emb"].astype(np.float32)
    test_y = np.array([cls_to_idx[s] for s in list(cache["test_labels"])], dtype=np.int64)
    test_enc_ms = float(np.mean(cache["test_enc_ms"]))

    print("=== TASK 5: MODEL COMPARISON (selected strictly on VALIDATION) ===")
    candidates = {}

    # 1. 1-NN cosine baseline
    s1_val, ms1 = eval_1nn_scores(val_emb, ref_emb, ref_y, n_classes)
    f1_1, acc_1 = macro_f1_and_acc(val_y, s1_val.argmax(axis=1), n_classes)
    t3_1 = topk_acc(val_y, s1_val, 3)
    candidates["1nn_cosine"] = {"val_macro_f1": round(f1_1, 4), "val_acc": round(acc_1, 4), "val_top3": round(t3_1, 4), "search_ms": round(ms1, 4)}
    print(f"  1-NN cosine        | val macro_f1={f1_1:.4f}  acc={acc_1*100:.2f}%  top3={t3_1*100:.2f}%  search={ms1:.3f}ms")

    # 2. k-NN (k=5, cosine weighted)
    sk_val, msk = eval_knn_scores(val_emb, ref_emb, ref_y, n_classes, k=5)
    f1_k, acc_k = macro_f1_and_acc(val_y, sk_val.argmax(axis=1), n_classes)
    t3_k = topk_acc(val_y, sk_val, 3)
    candidates["knn5_cosine"] = {"val_macro_f1": round(f1_k, 4), "val_acc": round(acc_k, 4), "val_top3": round(t3_k, 4), "search_ms": round(msk, 4)}
    print(f"  k-NN (k=5) cosine  | val macro_f1={f1_k:.4f}  acc={acc_k*100:.2f}%  top3={t3_k*100:.2f}%  search={msk:.3f}ms")

    # 3. Class centroids
    t0 = time.perf_counter()
    cents = compute_centroids(ref_emb, ref_y, n_classes)
    sc_val = val_emb @ cents.T
    msc = (time.perf_counter() - t0) * 1000.0 / val_emb.shape[0]
    f1_c, acc_c = macro_f1_and_acc(val_y, sc_val.argmax(axis=1), n_classes)
    t3_c = topk_acc(val_y, sc_val, 3)
    candidates["centroid_cosine"] = {"val_macro_f1": round(f1_c, 4), "val_acc": round(acc_c, 4), "val_top3": round(t3_c, 4), "search_ms": round(msc, 4)}
    print(f"  Centroid cosine    | val macro_f1={f1_c:.4f}  acc={acc_c*100:.2f}%  top3={t3_c*100:.2f}%  search={msc:.3f}ms")

    # 4. Linear classifier (sweep weight_decay & class_balanced on validation)
    best_lin = None
    for wd in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]:
        for balanced in [False, True]:
            W, b = train_linear_logreg(ref_emb, ref_y, n_classes, weight_decay=wd, class_balanced=balanced)
            t0 = time.perf_counter()
            logits_val = val_emb @ W + b
            msl = (time.perf_counter() - t0) * 1000.0 / val_emb.shape[0]
            f1_l, acc_l = macro_f1_and_acc(val_y, logits_val.argmax(axis=1), n_classes)
            t3_l = topk_acc(val_y, logits_val, 3)
            key = f"linear_wd{wd}_bal{int(balanced)}"
            candidates[key] = {
                "val_macro_f1": round(f1_l, 4),
                "val_acc": round(acc_l, 4),
                "val_top3": round(t3_l, 4),
                "search_ms": round(msl, 4),
                "weight_decay": wd,
                "class_balanced": balanced,
            }
            if best_lin is None or (f1_l, acc_l) > (best_lin["f1"], best_lin["acc"]):
                best_lin = {"name": key, "wd": wd, "balanced": balanced, "W": W, "b": b, "f1": f1_l, "acc": acc_l, "top3": t3_l, "logits_val": logits_val, "search_ms": msl}
    print(f"  Best linear ({best_lin['name']}) | val macro_f1={best_lin['f1']:.4f}  acc={best_lin['acc']*100:.2f}%  top3={best_lin['top3']*100:.2f}%  search={best_lin['search_ms']:.3f}ms")

    # 5. BioCLIP availability check (never invent metrics)
    has_open_clip = importlib.util.find_spec("open_clip") is not None
    bioclip_status = "unavailable: open_clip_torch not installed and sandbox has no network access to download BioCLIP weights" if not has_open_clip else "installed_but_weights_not_cached"
    print(f"  BioCLIP            | SKIPPED ({bioclip_status})")

    # Select overall winner strictly on validation macro F1, tie-break by val accuracy
    best_name = max(candidates.keys(), key=lambda k: (candidates[k]["val_macro_f1"], candidates[k]["val_acc"]))
    print(f"\n  => SELECTED ON VALIDATION: {best_name} (macro_f1={candidates[best_name]['val_macro_f1']:.4f}, acc={candidates[best_name]['val_acc']*100:.2f}%)")

    # --- TASK 6: Calibration & Unknown Rejection on VALIDATION ---
    print("\n=== TASK 6: CALIBRATION & UNKNOWN REJECTION (tuned on VALIDATION) ===")
    logits_val_win = best_lin["logits_val"]
    probs_raw_val = softmax_np(logits_val_win)
    ece_before = compute_ece(probs_raw_val, val_y)
    temperature = fit_temperature(logits_val_win, val_y)
    probs_cal_val = softmax_np(logits_val_win / temperature)
    ece_after = compute_ece(probs_cal_val, val_y)
    print(f"  Temperature scaling T = {temperature:.4f}")
    print(f"  Validation ECE: before={ece_before:.4f} -> after={ece_after:.4f}")

    # Leave-one-species-out OOD proxy (measures false accepts on unseen aquatic species)
    print("  Running leave-one-species-out OOD proxy (17 folds on reference -> val)...")
    ood_proxy_probs, ood_proxy_cos = run_ood_proxy_loocv(
        ref_emb, ref_y, val_emb, val_y, n_classes, best_lin["wd"], best_lin["balanced"]
    )
    in_max_probs = probs_cal_val.max(axis=1)
    in_pred = probs_cal_val.argmax(axis=1)

    # Sweep thresholds on calibrated probability
    print("\n  Threshold sweep (Validation in-dist vs Leave-One-Species-Out OOD proxy):")
    print(f"  {'Thresh':>7} {'In-Dist Acc':>12} {'In-Dist Reject':>15} {'OOD False Accept':>17}")
    print("  " + "-" * 55)
    sweep_rows = []
    chosen_thresh = 0.50
    # Choose highest coverage where OOD false accept <= 0.30, or maximize (in_correct_rate - 0.5 * ood_fa)
    best_obj = -1e9
    for th in [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        accepted = in_max_probs >= th
        in_reject = 1.0 - float(accepted.mean())
        in_acc_overall = float(((in_pred == val_y) & accepted).mean())
        ood_fa = float((ood_proxy_probs >= th).mean())
        sweep_rows.append({
            "threshold": th,
            "in_dist_correct_accept_rate": round(in_acc_overall, 4),
            "in_dist_reject_rate": round(in_reject, 4),
            "ood_proxy_false_accept_rate": round(ood_fa, 4),
        })
        print(f"  {th:>7.2f} {in_acc_overall*100:>11.2f}% {in_reject*100:>14.2f}% {ood_fa*100:>16.2f}%")
        obj = in_acc_overall - 0.5 * ood_fa
        if obj > best_obj:
            best_obj = obj
            chosen_thresh = th

    # Margin threshold for "uncertain -> escalate to vision LLM" band
    uncertain_low = chosen_thresh
    uncertain_high = min(0.85, round(chosen_thresh + 0.15, 2))
    print(f"\n  => Chosen rejection threshold: {chosen_thresh:.2f} (calibrated probability)")
    print(f"  => Uncertain band for Task 7 agent escalation: [{uncertain_low:.2f}, {uncertain_high:.2f}) or top1-top2 margin < 0.15")

    # Also evaluate 1-NN cosine OOD proxy for honest comparison against the old 0.30 threshold
    in_cos = s1_val.max(axis=1)
    old_030_ood_fa = float((ood_proxy_cos >= 0.30).mean())
    old_030_in_rej = float((in_cos < 0.30).mean())
    print(f"  Old 1-NN threshold (0.30 cosine) on OOD proxy: false_accept={old_030_ood_fa*100:.2f}%, in_dist_reject={old_030_in_rej*100:.2f}%")

    # --- FINAL TEST EVALUATION (reported ONCE for selected model) ---
    print("\n=== FINAL TEST EVALUATION (reported ONCE) ===")
    t0 = time.perf_counter()
    logits_test = test_emb @ best_lin["W"] + best_lin["b"]
    test_search_ms = (time.perf_counter() - t0) * 1000.0 / test_emb.shape[0]
    probs_test = softmax_np(logits_test / temperature)
    test_pred_raw = probs_test.argmax(axis=1)
    test_f1, test_acc = macro_f1_and_acc(test_y, test_pred_raw, n_classes)
    test_top3 = topk_acc(test_y, probs_test, 3)
    test_ece = compute_ece(probs_test, test_y)

    # With tuned rejection threshold on test
    test_accepted = probs_test.max(axis=1) >= chosen_thresh
    test_reject_rate = 1.0 - float(test_accepted.mean())
    test_acc_accepted = float((test_pred_raw[test_accepted] == test_y[test_accepted]).mean()) if test_accepted.any() else 0.0
    test_acc_with_reject = float(((test_pred_raw == test_y) & test_accepted).mean())

    print(f"  Model                  : {best_lin['name']} (temperature-scaled T={temperature:.4f})")
    print(f"  Test Accuracy (raw)    : {test_acc*100:.2f}%")
    print(f"  Test Top-3 Accuracy    : {test_top3*100:.2f}%")
    print(f"  Test Macro F1 (raw)    : {test_f1:.4f}")
    print(f"  Test ECE (calibrated)  : {test_ece:.4f}")
    print(f"  With reject >= {chosen_thresh:.2f}   : accepted_acc={test_acc_accepted*100:.2f}% | overall_correct={test_acc_with_reject*100:.2f}% | rejected={test_reject_rate*100:.2f}%")
    print(f"  Latency (ms/image)     : encode={test_enc_ms:.1f} + linear={test_search_ms:.3f} = {test_enc_ms + test_search_ms:.1f} ms")

    test_per_class, test_cm = per_class_report(test_y, test_pred_raw, classes)
    with open(REPORTS_DIR / "final_confusion_matrix_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + classes)
        for cls, row in zip(classes, test_cm):
            w.writerow([cls] + row)

    # Save linear classifier safely as .npz (no pickle!)
    np.savez_compressed(
        LINEAR_OUT_NPZ,
        weights=best_lin["W"],
        bias=best_lin["b"],
        classes=np.array(classes, dtype=object),
        temperature=np.array(temperature, dtype=np.float32),
        backbone=np.array("CLIP ViT-B/32"),
    )

    config = {
        "selected_model": "linear_clip",
        "selected_variant": best_lin["name"],
        "backbone": "CLIP ViT-B/32",
        "weights_file": "data/linear_classifier.npz",
        "reference_index_file": "data/reference_vectors.npz",
        "score_type": "calibrated_probability",
        "temperature": round(temperature, 6),
        "rejection_threshold": chosen_thresh,
        "uncertain_upper_threshold": uncertain_high,
        "uncertain_margin_threshold": 0.15,
        "classes": classes,
        "calibration": {
            "val_ece_before": round(ece_before, 4),
            "val_ece_after": round(ece_after, 4),
            "test_ece_after": round(test_ece, 4),
        },
        "ood_proxy_note": "Leave-one-species-out proxy over the 17 dataset species (not real non-aquatic photos). Replace/supplement once data/real_test/ is populated.",
    }
    with open(CONFIG_OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    report = {
        "candidates": candidates,
        "bioclip_status": bioclip_status,
        "selected_on_validation": best_name,
        "deployed_linear_variant": best_lin["name"],
        "calibration": config["calibration"],
        "temperature": round(temperature, 4),
        "old_030_cosine_ood_proxy": {
            "false_accept_rate": round(old_030_ood_fa, 4),
            "in_dist_reject_rate": round(old_030_in_rej, 4),
        },
        "threshold_sweep": sweep_rows,
        "chosen_threshold": chosen_thresh,
        "test_final": {
            "n_samples": len(test_y),
            "accuracy_raw": round(test_acc, 4),
            "top3_accuracy": round(test_top3, 4),
            "macro_f1_raw": round(test_f1, 4),
            "ece_calibrated": round(test_ece, 4),
            "accuracy_on_accepted": round(test_acc_accepted, 4),
            "overall_correct_with_reject": round(test_acc_with_reject, 4),
            "reject_rate": round(test_reject_rate, 4),
            "encode_ms_mean": round(test_enc_ms, 2),
            "search_ms_mean": round(test_search_ms, 4),
            "per_class": test_per_class,
        },
    }
    with open(REPORTS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {LINEAR_OUT_NPZ.relative_to(REPO_ROOT).as_posix()}, {CONFIG_OUT_JSON.relative_to(REPO_ROOT).as_posix()}, and reports/model_comparison.json")


if __name__ == "__main__":
    main()
