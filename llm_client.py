"""LLM client supporting local Ollama and hostable OpenAI-compatible vision APIs.

Configuration via environment variables:
  LLM_PROVIDER      : "ollama" (default) or "openai_compat"
  LLM_MODEL         : model name (default: "llava" for ollama, "gpt-4o-mini" for openai_compat)
  LLM_TIMEOUT_S     : HTTP timeout in seconds (default: 15)
  OPENAI_BASE_URL   : base URL for OpenAI-compatible API (e.g. https://api.openai.com/v1)
  OPENAI_API_KEY    : API key for OpenAI-compatible API
"""

from __future__ import annotations

import base64
import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

logger = logging.getLogger("aquatic_species.llm")


def _encode_image_b64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("ascii")


def ask_vision_llm(
    prompt: str,
    image_bytes: bytes,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    temperature: float = 0.1,
    timeout_s: float | None = None,
) -> str:
    """Send an image + prompt to the configured vision-capable LLM and return its text response."""
    prov = (provider or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()
    timeout = float(timeout_s if timeout_s is not None else os.getenv("LLM_TIMEOUT_S", "15"))

    if prov == "openai_compat":
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai_compat.")
        mdl = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        b64 = _encode_image_b64(image_bytes)
        payload = {
            "model": mdl,
            "temperature": temperature,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    if prov == "ollama":
        import ollama

        mdl = model or os.getenv("LLM_MODEL", "llava")
        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": prompt, "images": [image_bytes]}
        ]
        response = ollama.chat(
            model=mdl,
            messages=messages,
            options={"temperature": temperature},
        )
        return str(response["message"]["content"])

    raise ValueError(f"Unsupported LLM_PROVIDER: {prov!r}. Use 'ollama' or 'openai_compat'.")
