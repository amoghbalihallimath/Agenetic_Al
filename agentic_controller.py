"""Selective agent controller: invokes a vision LLM ONLY on uncertain cases."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Callable, Dict, Optional

from llm_client import ask_vision_llm

LOGGER = logging.getLogger("aquatic_species.agentic_controller")


def parse_vision_decision(text: str, allowed_species: set[str]) -> Optional[Dict[str, str]]:
    """Extract JSON decision {"species": ..., "reason": ...} from vision LLM output."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    species = str(obj.get("species", "")).strip()
    reason = str(obj.get("reason", "")).strip()
    if species == "UNCLEAR":
        return {"species": "Unknown Species", "reason": reason or "Vision model requested a clearer photo."}
    if species in allowed_species:
        return {"species": species, "reason": reason}
    return None


class SelectiveVisionAgent:
    """Runs the fast calibrated classifier first; escalates to a vision LLM only when uncertain."""

    def __init__(
        self,
        classifier: Any,
        llm_enabled: Optional[bool] = None,
        vision_fn: Callable[..., str] = ask_vision_llm,
    ) -> None:
        self.classifier = classifier
        env_flag = os.getenv("AGENT_LLM_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
        self.llm_enabled = env_flag if llm_enabled is None else llm_enabled
        self.vision_fn = vision_fn

    def run(self, image_bytes: bytes, mode: str = "zeroshot") -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            result = self.classifier.predict(image_bytes, mode=mode)
        except TypeError:
            result = self.classifier.predict(image_bytes)
        result["agent_used"] = False
        result["agent_reason"] = "confident_or_rejected"
        result["llm_error"] = None

        if not result["is_uncertain"]:
            result["total_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return result

        if not self.llm_enabled:
            result["agent_reason"] = "uncertain_but_llm_disabled"
            result["total_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return result

        candidates = [c["species"] for c in result["top_candidates"]]
        cand_list = "\n".join(
            f"- {c['species']} (calibrated probability: {c['probability']:.2f})"
            for c in result["top_candidates"]
        )
        prompt = (
            "You are inspecting an uncertain aquatic animal photo. "
            "Compare ONLY these top candidates:\n"
            f"{cand_list}\n\n"
            "If the photo clearly matches one of them, choose it. "
            "If the photo is too blurry, ambiguous, or shows something else, reply with \"UNCLEAR\".\n"
            'Respond ONLY with JSON: {"species": "<exact candidate name or UNCLEAR>", "reason": "<one short sentence>"}'
        )

        result["agent_used"] = True
        try:
            raw = self.vision_fn(prompt=prompt, image_bytes=image_bytes)
            decision = parse_vision_decision(raw, set(candidates))
            if decision is None:
                result["agent_reason"] = "llm_unparseable_fallback"
            else:
                chosen = decision["species"]
                result["agent_reason"] = f"vision_llm_chose_{chosen}"
                if chosen == "Unknown Species":
                    result["species"] = "Unknown Species"
                    result["scientific_name"] = ""
                    result["habitat"] = ""
                    result["type"] = "unknown"
                    result["rejected"] = True
                    result["explanation"] = f"Vision check requested a clearer photo: {decision['reason']}"
                else:
                    meta = self.classifier.metadata.get(chosen, {})
                    result["species"] = chosen
                    result["scientific_name"] = meta.get("scientific_name", "")
                    result["habitat"] = meta.get("habitat", "")
                    result["type"] = meta.get("type", "unknown")
                    result["explanation"] = (
                        f"Uncertain case resolved by vision check: {chosen}. {decision['reason']}"
                    )
        except Exception as exc:
            LOGGER.warning("Vision LLM escalation failed (%s); keeping classifier result.", exc)
            result["llm_error"] = str(exc)
            result["agent_reason"] = "llm_error_fallback"

        result["total_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return result
