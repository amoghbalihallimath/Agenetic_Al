"""Evaluate the current model on the external real-world test set (data/real_test/).

Never invents metrics: if folders are empty, reports 0 images found and exits cleanly.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
REAL_TEST_DIR = REPO_ROOT / "data" / "real_test"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_real_test_images() -> list[dict]:
    items: list[dict] = []
    in_dir = REAL_TEST_DIR / "in_species"
    if in_dir.exists():
        for sp_dir in sorted(in_dir.iterdir()):
            if not sp_dir.is_dir():
                continue
            for p in sorted(sp_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    items.append({"path": p, "category": "in_species", "expected": sp_dir.name})

    for ood_cat in ("unlisted_aquatic", "non_aquatic"):
        ood_dir = REAL_TEST_DIR / ood_cat
        if ood_dir.exists():
            for p in sorted(ood_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    items.append({"path": p, "category": ood_cat, "expected": "Unknown Species"})
    return items


def main() -> None:
    items = collect_real_test_images()
    print(f"Found {len(items)} external test image(s) in {REAL_TEST_DIR.relative_to(REPO_ROOT).as_posix()}")
    if not items:
        print("Status: NO_IMAGES_YET. Add photos per data/real_test/README.md and re-run.")
        return

    from classifier import SpeciesClassifier

    clf = SpeciesClassifier()
    in_total = in_correct = 0
    ood_total = ood_false_accept = 0
    latencies_ms = []
    details = []

    for item in items:
        img_bytes = item["path"].read_bytes()
        t0 = time.perf_counter()
        pred = clf.predict(img_bytes)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        predicted = pred["species"]
        ok = predicted == item["expected"]
        if item["category"] == "in_species":
            in_total += 1
            in_correct += int(ok)
        else:
            ood_total += 1
            if predicted != "Unknown Species":
                ood_false_accept += 1

        details.append({
            "file": item["path"].relative_to(REPO_ROOT).as_posix(),
            "category": item["category"],
            "expected": item["expected"],
            "predicted": predicted,
            "score": pred["score"],
            "score_type": pred["score_type"],
            "latency_ms": round(dt_ms, 1),
            "correct": ok,
        })

    print(f"In-species accuracy: {in_correct}/{in_total}" if in_total else "In-species accuracy: N/A (0 images)")
    print(
        f"OOD false accepts:   {ood_false_accept}/{ood_total}"
        if ood_total
        else "OOD false accepts:   N/A (0 images)"
    )
    print(f"Mean latency (ms):   {np.mean(latencies_ms):.1f} (p95={np.percentile(latencies_ms, 95):.1f})")

    out_path = REPO_ROOT / "reports" / "real_test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "in_total": in_total,
                "in_correct": in_correct,
                "ood_total": ood_total,
                "ood_false_accept": ood_false_accept,
                "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
                "details": details,
            },
            f,
            indent=2,
        )
    print(f"Saved report to {out_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
