from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from aci.benchmark.runtime_health import base_url
from aci.models import RuntimeProfile


@dataclass
class PromptBenchmarkResult:
    ok: bool
    endpoint: str
    prompt: str
    response_text: str
    elapsed_ms: float
    completion_tokens: Optional[int]
    tokens_per_second: Optional[float]
    error: Optional[str] = None
    raw: Optional[Dict[str, Any]] = None
    response_status: str = "unknown"
    reasoning_text: str = ""
    finish_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def post_json(url: str, payload: Dict[str, Any], timeout_s: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as response:
        raw = response.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw else {}


def run_prompt_benchmark(
    profile: RuntimeProfile,
    prompt: str = "Erkläre Photosynthese in zwei kurzen Sätzen.",
    max_tokens: int = 96,
    timeout_s: float = 180.0,
) -> PromptBenchmarkResult:
    url = base_url(profile)

    chat_payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": "Antworte kurz, klar und sachlich."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }

    start = time.perf_counter()
    try:
        raw = post_json(url + "/v1/chat/completions", chat_payload, timeout_s=timeout_s)
        elapsed_ms = (time.perf_counter() - start) * 1000
        text = _extract_chat_text(raw)
        reasoning = _extract_reasoning_text(raw)
        finish_reason = _extract_finish_reason(raw)
        status = _classify_response(text, reasoning, finish_reason)
        tokens = _extract_completion_tokens(raw, text or reasoning)
        return PromptBenchmarkResult(
            ok=status in {"content_ok", "reasoning_only", "reasoning_only_length"},
            endpoint="/v1/chat/completions",
            prompt=prompt,
            response_text=text,
            elapsed_ms=round(elapsed_ms, 2),
            completion_tokens=tokens,
            tokens_per_second=_tokens_per_second(tokens, elapsed_ms),
            raw=raw,
            response_status=status,
            reasoning_text=reasoning[:2000],
            finish_reason=finish_reason,
        )
    except Exception as chat_exc:
        # llama.cpp also exposes the legacy /completion endpoint. Use it as a safe fallback.
        completion_payload = {"prompt": prompt, "temperature": 0, "n_predict": max_tokens}
        start = time.perf_counter()
        try:
            raw = post_json(url + "/completion", completion_payload, timeout_s=timeout_s)
            elapsed_ms = (time.perf_counter() - start) * 1000
            text = str(raw.get("content") or raw.get("response") or raw.get("text") or "")
            status = "content_ok" if text.strip() else "empty_output"
            tokens = _extract_completion_tokens(raw, text)
            return PromptBenchmarkResult(
                ok=bool(text.strip()),
                endpoint="/completion",
                prompt=prompt,
                response_text=text,
                elapsed_ms=round(elapsed_ms, 2),
                completion_tokens=tokens,
                tokens_per_second=_tokens_per_second(tokens, elapsed_ms),
                raw=raw,
                response_status=status,
            )
        except urllib.error.HTTPError as exc:
            try:
                error_body = exc.read(1024).decode("utf-8", errors="replace")
            except Exception:
                error_body = str(exc)
            elapsed_ms = (time.perf_counter() - start) * 1000
            return PromptBenchmarkResult(False, "/completion", prompt, "", round(elapsed_ms, 2), None, None, error=error_body)
        except Exception as completion_exc:
            elapsed_ms = (time.perf_counter() - start) * 1000
            return PromptBenchmarkResult(
                False,
                "/v1/chat/completions + /completion",
                prompt,
                "",
                round(elapsed_ms, 2),
                None,
                None,
                error=f"chat endpoint failed: {chat_exc}; completion endpoint failed: {completion_exc}",
            )


def _extract_chat_text(raw: Dict[str, Any]) -> str:
    try:
        choices = raw.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        return str(message.get("content") or choices[0].get("text") or "")
    except Exception:
        return ""


def _extract_completion_tokens(raw: Dict[str, Any], text: str) -> int:
    usage = raw.get("usage") or {}
    for key in ("completion_tokens", "tokens_predicted", "predicted_n", "n_predict"):
        value = usage.get(key) if key in usage else raw.get(key)
        if isinstance(value, int) and value >= 0:
            return value
    # Fallback: rough, but better than returning nothing for basic throughput evidence.
    return max(1, len(text.split())) if text.strip() else 0


def _tokens_per_second(tokens: Optional[int], elapsed_ms: float) -> Optional[float]:
    if tokens is None or tokens <= 0 or elapsed_ms <= 0:
        return None
    return round(tokens / (elapsed_ms / 1000.0), 2)


def _extract_reasoning_text(raw: Dict[str, Any]) -> str:
    try:
        choices = raw.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        return str(message.get("reasoning_content") or message.get("reasoning") or "")
    except Exception:
        return ""


def _extract_finish_reason(raw: Dict[str, Any]) -> Optional[str]:
    try:
        choices = raw.get("choices") or []
        if not choices:
            return None
        value = choices[0].get("finish_reason")
        return str(value) if value is not None else None
    except Exception:
        return None


def _classify_response(text: str, reasoning: str, finish_reason: Optional[str]) -> str:
    if text and text.strip():
        return "content_ok"
    if reasoning and reasoning.strip():
        if finish_reason == "length":
            return "reasoning_only_length"
        return "reasoning_only"
    if finish_reason == "length":
        return "empty_length"
    return "empty_output"
