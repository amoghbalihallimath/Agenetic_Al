"""Unit tests for safe uploads, calibrated scoring, selective agent, and FastAPI routes."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
import importlib.util
from unittest.mock import patch

import numpy as np
from PIL import Image

import main
from agentic_controller import SelectiveVisionAgent, parse_vision_decision
from classifier import load_linear_artifacts, score_embedding
from validators import InvalidUploadError, check_image_quality, validate_image_upload

HAS_HTTPX = importlib.util.find_spec("httpx") is not None
if HAS_HTTPX:
    from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_png_bytes(w: int = 32, h: int = 32, color=(40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=color).save(buf, format="PNG")
    return buf.getvalue()


class TestUploadValidation(unittest.TestCase):
    def test_valid_png(self) -> None:
        w, h, fmt = validate_image_upload(_make_png_bytes(64, 48), filename="fish.png", content_type="image/png")
        self.assertEqual((w, h, fmt), (64, 48, "PNG"))

    def test_quality_warnings_low_res_and_dark(self) -> None:
        warnings = check_image_quality(_make_png_bytes(64, 64, color=(5, 5, 5)))
        self.assertTrue(any("Low resolution" in w for w in warnings))
        self.assertTrue(any("dark" in w for w in warnings))

    def test_ood_gate_rejects_when_negative_wins(self) -> None:
        W = np.eye(4, 2, dtype=np.float32)
        b = np.zeros(2, dtype=np.float32)
        pos = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        neg = np.array([[0, 0, 1, 0]], dtype=np.float32)
        emb = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        res = score_embedding(
            emb, W, b, ["A", "B"], 1.0, 0.65, 0.80, 0.15, {},
            pos_prototypes=pos, neg_prototypes=neg, neg_prompts=["a photo of a car"],
            mode="zeroshot",
        )
        self.assertTrue(res["rejected"])
        self.assertFalse(res["ood_passed"])
        self.assertEqual(res["ood_closest_negative"], "a photo of a car")
        self.assertIn("zeroshot", res["mode_comparison"])
        self.assertIn("linear", res["mode_comparison"])

    def test_mode_switching_zeroshot_vs_linear(self) -> None:
        W = np.array([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        b = np.zeros(2, dtype=np.float32)
        # Linear prefers class A; text prototypes prefer class B
        pos = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        neg = np.array([[0.0, 0.0]], dtype=np.float32)
        emb = np.array([1.0, 0.0], dtype=np.float32)
        r_zs = score_embedding(emb, W, b, ["A", "B"], 1.0, 0.65, 0.80, 0.15, {}, pos, neg, ["bg"], mode="zeroshot")
        r_lin = score_embedding(emb, W, b, ["A", "B"], 1.0, 0.65, 0.80, 0.15, {}, pos, neg, ["bg"], mode="linear")
        self.assertEqual(r_zs["species"], "B")
        self.assertEqual(r_lin["species"], "A")

    def test_reject_empty(self) -> None:
        with self.assertRaises(InvalidUploadError):
            validate_image_upload(b"", filename="a.png", content_type="image/png")

    def test_reject_bad_extension(self) -> None:
        with self.assertRaises(InvalidUploadError):
            validate_image_upload(_make_png_bytes(), filename="script.exe", content_type="image/png")

    def test_reject_non_image_bytes(self) -> None:
        with self.assertRaises(InvalidUploadError):
            validate_image_upload(b"not an image", filename="fake.png", content_type="image/png")

    def test_reject_too_large(self) -> None:
        with self.assertRaises(InvalidUploadError):
            validate_image_upload(b"x" * 2048, filename="big.png", content_type="image/png", max_bytes=1024)


class TestCalibratedArtifactsAndScoring(unittest.TestCase):
    def test_artifacts_load_without_pickle_file(self) -> None:
        art = load_linear_artifacts(
            REPO_ROOT / "data" / "linear_classifier.npz",
            REPO_ROOT / "data" / "model_config.json",
            REPO_ROOT / "species.json",
        )
        self.assertEqual(len(art["classes"]), 17)
        self.assertEqual(art["weights"].shape, (512, 17))
        self.assertGreater(art["temperature"], 0.0)

    def test_rejection_below_threshold(self) -> None:
        W = np.eye(4, 2, dtype=np.float32)
        b = np.zeros(2, dtype=np.float32)
        emb = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        res = score_embedding(emb, W, b, ["A", "B"], 1.0, 0.65, 0.80, 0.15, {})
        self.assertTrue(res["rejected"])
        self.assertEqual(res["species"], "Unknown Species")
        self.assertEqual(res["score_type"], "calibrated_probability")

    def test_uncertain_band_sets_flag(self) -> None:
        W = np.eye(2, dtype=np.float32)
        b = np.zeros(2, dtype=np.float32)
        # Softmax([0.8, 0.0]) ~ [0.69, 0.31] -> in [0.65, 0.80)
        emb = np.array([0.8, 0.0], dtype=np.float32)
        emb /= np.linalg.norm(emb)
        res = score_embedding(emb, W, b, ["A", "B"], 1.0, 0.65, 0.80, 0.15, {"A": {"type": "fish"}})
        self.assertFalse(res["rejected"])
        self.assertTrue(res["is_uncertain"])
        self.assertEqual(res["species"], "A")


class TestSelectiveAgent(unittest.TestCase):
    def test_parse_vision_decision(self) -> None:
        parsed = parse_vision_decision(
            'Sure: {"species": "Sea Bass", "reason": "clear lateral line"}',
            {"Sea Bass", "Trout"},
        )
        self.assertEqual(parsed, {"species": "Sea Bass", "reason": "clear lateral line"})
        unclear = parse_vision_decision('{"species": "UNCLEAR", "reason": "blurry"}', {"Sea Bass"})
        self.assertEqual(unclear["species"], "Unknown Species")
        invalid = parse_vision_decision('{"species": "Shark", "reason": "not allowed"}', {"Sea Bass"})
        self.assertIsNone(invalid)

    def test_confident_skips_llm(self) -> None:
        class FakeClf:
            metadata = {"octopus": {"type": "cephalopod"}}

            def predict(self, _bytes: bytes) -> dict:
                return {
                    "species": "octopus",
                    "score": 0.99,
                    "score_type": "calibrated_probability",
                    "rejected": False,
                    "is_uncertain": False,
                    "top_candidates": [{"species": "octopus", "probability": 0.99}],
                }

        called = False

        def boom(**_kwargs):
            nonlocal called
            called = True
            return ""

        agent = SelectiveVisionAgent(FakeClf(), llm_enabled=True, vision_fn=boom)
        res = agent.run(b"img")
        self.assertFalse(called)
        self.assertFalse(res["agent_used"])

    def test_uncertain_calls_llm_and_falls_back_on_error(self) -> None:
        class FakeClf:
            metadata = {"A": {"type": "fish"}, "B": {"type": "fish"}}

            def predict(self, _bytes: bytes) -> dict:
                return {
                    "species": "A",
                    "score": 0.70,
                    "score_type": "calibrated_probability",
                    "rejected": False,
                    "is_uncertain": True,
                    "top_candidates": [
                        {"species": "A", "probability": 0.70},
                        {"species": "B", "probability": 0.30},
                    ],
                }

        def fail(**_kwargs):
            raise ConnectionError("LLM offline")

        agent = SelectiveVisionAgent(FakeClf(), llm_enabled=True, vision_fn=fail)
        res = agent.run(b"img")
        self.assertTrue(res["agent_used"])
        self.assertEqual(res["species"], "A")
        self.assertEqual(res["agent_reason"], "llm_error_fallback")
        self.assertIn("offline", res["llm_error"])


@unittest.skipUnless(HAS_HTTPX, "httpx not installed in local venv (installed in CI)")
class TestFastAPI(unittest.TestCase):
    def test_health(self) -> None:
        client = TestClient(main.app)
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")

    def test_upload_rejects_bad_file(self) -> None:
        client = TestClient(main.app)
        resp = client.post("/upload", files={"file": ("evil.txt", b"hello", "text/plain")})
        self.assertEqual(resp.status_code, 400)

    def test_upload_returns_agent_result(self) -> None:
        class FakeAgent:
            def run(self, image_bytes: bytes, mode: str = "zeroshot") -> dict:
                return {"species": "Sea Turtle", "score": 0.98, "score_type": "zeroshot_probability", "mode": mode, "agent_used": False}

        with patch.object(main, "get_agent", return_value=FakeAgent()):
            client = TestClient(main.app)
            resp = client.post("/upload", files={"file": ("turtle.png", _make_png_bytes(), "image/png")})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["species"], "Sea Turtle")


if __name__ == "__main__":
    unittest.main()
