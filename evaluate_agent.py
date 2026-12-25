"""Task 7: Measure accuracy, failures, escalation rate, and latency WITH vs WITHOUT the vision agent."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from agentic_controller import SelectiveVisionAgent
from classifier import load_linear_artifacts, score_embedding

REPO_ROOT = Path(__file__).resolve().parent
EVAL_CACHE_NPZ = REPO_ROOT / "data" / "eval_features_clip.npz"
LINEAR_NPZ = REPO_ROOT / "data" / "linear_classifier.npz"
CONFIG_JSON = REPO_ROOT / "data" / "model_config.json"
SPECIES_JSON = REPO_ROOT / "species.json"
REPORTS_DIR = REPO_ROOT / "reports"


class _CachedEmbeddingClassifier:
    """Thin adapter so SelectiveVisionAgent can benchmark on cached test embeddings without re-encoding."""

    def __init__(self) -> None:
        art = load_linear_artifacts(LINEAR_NPZ, CONFIG_JSON, SPECIES_JSON)
        self.weights = art["weights"]
        self.bias = art["bias"]
        self.classes = art["classes"]
        self.temperature = art["temperature"]
        self.config = art["config"]
        self.metadata = art["metadata"]
        self._current_emb: np.ndarray | None = None
        self._current_enc_ms: float = 0.0

    def set_sample(self, emb: np.ndarray, enc_ms: float) -> None:
        self._current_emb = emb
        self._current_enc_ms = enc_ms

    def predict(self, image_bytes: bytes) -> dict:
        res = score_embedding(
            self._current_emb,
            self.weights,
            self.bias,
            self.classes,
            self.temperature,
            float(self.config["rejection_threshold"]),
            float(self.config["uncertain_upper_threshold"]),
            float(self.config["uncertain_margin_threshold"]),
            self.metadata,
        )
        res["latency_ms"] = round(self._current_enc_ms, 2)
        return res


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cache = np.load(EVAL_CACHE_NPZ, allow_pickle=True)
    test_emb = cache["test_emb"].astype(np.float32)
    test_labels = [str(x) for x in cache["test_labels"]]
    test_paths = [str(x) for x in cache["test_paths"]]
    test_enc_ms = [float(x) for x in cache["test_enc_ms"]]

    clf = _CachedEmbeddingClassifier()
    agent_off = SelectiveVisionAgent(classifier=clf, llm_enabled=False)
    agent_on = SelectiveVisionAgent(classifier=clf, llm_enabled=True)

    # 1. Without agent (deterministic calibrated classifier only)
    off_correct = 0
    off_rejected = 0
    off_uncertain = 0
    off_lat_ms = []
    for emb, lbl, enc_ms in zip(test_emb, test_labels, test_enc_ms):
        clf.set_sample(emb, enc_ms)
        r = agent_off.run(b"")
        off_correct += int(r["species"] == lbl)
        off_rejected += int(r["rejected"])
        off_uncertain += int(r["is_uncertain"])
        off_lat_ms.append(enc_ms + r["total_latency_ms"])

    n = len(test_labels)
    print(f"=== TASK 7: AGENT ABLATION ON TEST SET (n={n}) ===")
    print(f"  WITHOUT agent (classifier only):")
    print(f"    overall_correct={off_correct}/{n} ({100*off_correct/n:.2f}%) | rejected={off_rejected} ({100*off_rejected/n:.2f}%) | uncertain={off_uncertain} ({100*off_uncertain/n:.2f}%) | mean_lat={np.mean(off_lat_ms):.1f}ms")

    # 2. WITH agent (probe on uncertain cases only; real bytes loaded from disk)
    on_correct = 0
    on_escalated = 0
    on_failures = 0
    on_lat_ms = []
    first_error = None
    for emb, lbl, rel_path, enc_ms in zip(test_emb, test_labels, test_paths, test_enc_ms):
        clf.set_sample(emb, enc_ms)
        img_bytes = (REPO_ROOT / rel_path).read_bytes() if off_uncertain > 0 else b""
        t0 = time.perf_counter()
        r = agent_on.run(img_bytes)
        extra_ms = (time.perf_counter() - t0) * 1000.0
        on_correct += int(r["species"] == lbl)
        if r["agent_used"]:
            on_escalated += 1
        if r["llm_error"] is not None:
            on_failures += 1
            if first_error is None:
                first_error = r["llm_error"]
        on_lat_ms.append(enc_ms + extra_ms)

    print(f"  WITH selective vision agent:")
    print(f"    overall_correct={on_correct}/{n} ({100*on_correct/n:.2f}%) | escalated={on_escalated} ({100*on_escalated/n:.2f}%) | llm_failures={on_failures} | mean_lat={np.mean(on_lat_ms):.1f}ms")
    if first_error:
        print(f"    first_llm_error: {first_error}")

    report = {
        "n_test": n,
        "without_agent": {
            "overall_correct": off_correct,
            "accuracy_with_reject": round(off_correct / n, 4),
            "rejected_count": off_rejected,
            "uncertain_count": off_uncertain,
            "escalation_rate": round(off_uncertain / n, 4),
            "mean_latency_ms": round(float(np.mean(off_lat_ms)), 2),
        },
        "with_agent": {
            "overall_correct": on_correct,
            "accuracy_with_reject": round(on_correct / n, 4),
            "escalated_count": on_escalated,
            "llm_failures": on_failures,
            "first_llm_error": first_error,
            "mean_latency_ms": round(float(np.mean(on_lat_ms)), 2),
        },
    }
    out_path = REPORTS_DIR / "agent_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
