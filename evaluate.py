"""Baseline evaluation script for CLIP ViT-B/32 1-NN against reference_vectors.npz.

Reports:
  - Accuracy & Top-3 accuracy
  - Per-class precision, recall, F1, support
  - Macro F1
  - Confusion matrix (saved as CSV)
  - Latency (single-image encoding + matching)

Also caches validation & test CLIP embeddings to data/eval_features_clip.npz
so Task 5 & 6 can compare classifiers without re-encoding every image.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
SPLIT_JSON = REPO_ROOT / "data" / "clean_split.json"
REF_NPZ = REPO_ROOT / "data" / "reference_vectors.npz"
EVAL_CACHE_NPZ = REPO_ROOT / "data" / "eval_features_clip.npz"
REPORTS_DIR = REPO_ROOT / "reports"


def encode_split_items(items: list[dict], model, preprocess, device: str = "cpu") -> tuple[np.ndarray, list[float]]:
    import torch

    embs = []
    latencies_ms = []
    for idx, item in enumerate(items, 1):
        full_path = REPO_ROOT / item["rel_path"]
        t0 = time.perf_counter()
        with Image.open(full_path) as img:
            img_rgb = img.convert("RGB")
            tensor = preprocess(img_rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        embs.append(feat.cpu().numpy().reshape(-1).astype(np.float32))
        latencies_ms.append(dt_ms)
        if idx % 100 == 0 or idx == len(items):
            print(f"    Encoded {idx}/{len(items)} images...")
    return np.vstack(embs).astype(np.float32), latencies_ms


def load_or_build_eval_cache(splits: dict) -> dict:
    if EVAL_CACHE_NPZ.exists():
        print(f"Loading cached eval embeddings from {EVAL_CACHE_NPZ.relative_to(REPO_ROOT).as_posix()}...")
        data = np.load(EVAL_CACHE_NPZ, allow_pickle=True)
        return {
            "val_emb": data["val_emb"],
            "val_labels": list(data["val_labels"]),
            "val_paths": list(data["val_paths"]),
            "val_enc_ms": list(data["val_enc_ms"]),
            "test_emb": data["test_emb"],
            "test_labels": list(data["test_labels"]),
            "test_paths": list(data["test_paths"]),
            "test_enc_ms": list(data["test_enc_ms"]),
        }

    import clip

    print("Loading CLIP ViT-B/32 to encode validation and test splits...")
    model, preprocess = clip.load("ViT-B/32", device="cpu")
    model.eval()

    print(f"  Encoding validation split ({len(splits['validation'])} images)...")
    val_emb, val_enc_ms = encode_split_items(splits["validation"], model, preprocess)
    print(f"  Encoding test split ({len(splits['test'])} images)...")
    test_emb, test_enc_ms = encode_split_items(splits["test"], model, preprocess)

    val_labels = [x["label"] for x in splits["validation"]]
    val_paths = [x["rel_path"] for x in splits["validation"]]
    test_labels = [x["label"] for x in splits["test"]]
    test_paths = [x["rel_path"] for x in splits["test"]]

    np.savez_compressed(
        EVAL_CACHE_NPZ,
        val_emb=val_emb,
        val_labels=np.array(val_labels, dtype=object),
        val_paths=np.array(val_paths, dtype=object),
        val_enc_ms=np.array(val_enc_ms, dtype=np.float32),
        test_emb=test_emb,
        test_labels=np.array(test_labels, dtype=object),
        test_paths=np.array(test_paths, dtype=object),
        test_enc_ms=np.array(test_enc_ms, dtype=np.float32),
    )
    print(f"Saved eval cache to {EVAL_CACHE_NPZ.relative_to(REPO_ROOT).as_posix()}")
    return {
        "val_emb": val_emb,
        "val_labels": val_labels,
        "val_paths": val_paths,
        "val_enc_ms": val_enc_ms,
        "test_emb": test_emb,
        "test_labels": test_labels,
        "test_paths": test_paths,
        "test_enc_ms": test_enc_ms,
    }


def compute_metrics(y_true: list[str], y_pred: list[str], top3_preds: list[list[str]], classes: list[str]) -> dict:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[cls_to_idx[t], cls_to_idx[p]] += 1

    per_class = {}
    f1s = []
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    top3_acc = sum(1 for t, ps in zip(y_true, top3_preds) if t in ps) / len(y_true)
    macro_f1 = float(np.mean(f1s))

    return {
        "n_samples": len(y_true),
        "accuracy": round(acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }


def predict_1nn(query_emb: np.ndarray, ref_emb: np.ndarray, ref_labels: list[str]) -> tuple[list[str], list[list[str]], np.ndarray, list[float]]:
    y_pred = []
    top3_preds = []
    best_scores = []
    search_ms = []

    for i in range(query_emb.shape[0]):
        t0 = time.perf_counter()
        sims = ref_emb @ query_emb[i]
        order = np.argsort(-sims)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        search_ms.append(dt_ms)

        best_idx = int(order[0])
        y_pred.append(ref_labels[best_idx])
        best_scores.append(float(sims[best_idx]))

        seen = []
        for idx in order:
            lbl = ref_labels[int(idx)]
            if lbl not in seen:
                seen.append(lbl)
                if len(seen) == 3:
                    break
        top3_preds.append(seen)

    return y_pred, top3_preds, np.array(best_scores, dtype=np.float32), search_ms


def save_confusion_matrix_csv(cm: list[list[int]], classes: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + classes)
        for cls, row in zip(classes, cm):
            writer.writerow([cls] + row)


def print_summary(name: str, metrics: dict, enc_ms: list[float], search_ms: list[float]) -> None:
    total_ms = [e + s for e, s in zip(enc_ms, search_ms)]
    print(f"\n=== {name} (n={metrics['n_samples']}) ===")
    print(f"  Accuracy      : {metrics['accuracy']*100:.2f}%")
    print(f"  Top-3 Accuracy: {metrics['top3_accuracy']*100:.2f}%")
    print(f"  Macro F1      : {metrics['macro_f1']:.4f}")
    print(f"  Latency (ms)  : encode mean={np.mean(enc_ms):.1f} | search mean={np.mean(search_ms):.2f} | total mean={np.mean(total_ms):.1f} (p95={np.percentile(total_ms, 95):.1f})")
    print(f"\n  {'Class':<25} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Supp':>5}")
    print("  " + "-" * 52)
    for cls, m in metrics["per_class"].items():
        print(f"  {cls:<25} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {m['support']:>5}")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_JSON, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    ref_data = np.load(REF_NPZ, allow_pickle=True)
    ref_emb = ref_data["embeddings"].astype(np.float32)
    ref_labels = list(ref_data["labels"])
    classes = sorted(set(ref_labels))

    cache = load_or_build_eval_cache(split_data["splits"])

    # Validation
    val_pred, val_top3, val_scores, val_search_ms = predict_1nn(cache["val_emb"], ref_emb, ref_labels)
    val_metrics = compute_metrics(cache["val_labels"], val_pred, val_top3, classes)
    print_summary("Baseline CLIP ViT-B/32 1-NN — VALIDATION", val_metrics, cache["val_enc_ms"], val_search_ms)

    # Test
    test_pred, test_top3, test_scores, test_search_ms = predict_1nn(cache["test_emb"], ref_emb, ref_labels)
    test_metrics = compute_metrics(cache["test_labels"], test_pred, test_top3, classes)
    print_summary("Baseline CLIP ViT-B/32 1-NN — TEST", test_metrics, cache["test_enc_ms"], test_search_ms)

    save_confusion_matrix_csv(test_metrics["confusion_matrix"], classes, REPORTS_DIR / "baseline_confusion_matrix_test.csv")

    report = {
        "model": "CLIP ViT-B/32 1-NN cosine similarity",
        "index_file": "data/reference_vectors.npz",
        "n_reference": len(ref_labels),
        "validation": {
            **{k: v for k, v in val_metrics.items() if k != "confusion_matrix"},
            "encode_ms_mean": round(float(np.mean(cache["val_enc_ms"])), 2),
            "search_ms_mean": round(float(np.mean(val_search_ms)), 3),
            "total_ms_p95": round(float(np.percentile([e + s for e, s in zip(cache["val_enc_ms"], val_search_ms)], 95)), 2),
        },
        "test": {
            **{k: v for k, v in test_metrics.items() if k != "confusion_matrix"},
            "encode_ms_mean": round(float(np.mean(cache["test_enc_ms"])), 2),
            "search_ms_mean": round(float(np.mean(test_search_ms)), 3),
            "total_ms_p95": round(float(np.percentile([e + s for e, s in zip(cache["test_enc_ms"], test_search_ms)], 95)), 2),
        },
    }
    out_json = REPORTS_DIR / "baseline_eval.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_json.relative_to(REPO_ROOT).as_posix()} and reports/baseline_confusion_matrix_test.csv")


if __name__ == "__main__":
    main()
