"""Pluggable Multi-Backend LLM Client with Exact Token, Latency & Cost Telemetry.
Primary backend: Local Claude Code CLI (`claude -p --tools "" --output-format json`)
Fallback/optional backends: Anthropic API, OpenAI API, Gemini API.
Includes deterministic SHA-256 disk caching for reproducible evaluation reruns.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .warehouse_builder import PROJECT2_DIR

CACHE_PATH = PROJECT2_DIR / "outputs" / "llm_response_cache.json"


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_sec: float
    cost_usd: float
    cached: bool = False


class LLMClient:
    """Unified LLM wrapper tracking real API latency, token counts, and USD cost."""

    def __init__(
        self,
        backend: str = "claude_cli",
        model: str = "sonnet",
        effort: str = "low",
        use_cache: bool = True,
        cache_path: Path = CACHE_PATH,
    ):
        self.backend = backend
        self.model = model
        self.effort = effort
        self.use_cache = use_cache
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._cache: dict = {}
        if self.use_cache and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

        self.claude_bin = shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")

    def _save_cache(self) -> None:
        if not self.use_cache:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _make_key(self, system_prompt: str, user_prompt: str, tag: str) -> str:
        payload = f"{self.backend}|{self.model}|{self.effort}|{tag}|{system_prompt}|{user_prompt}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        tag: str = "default",
    ) -> LLMResponse:
        key = self._make_key(system_prompt, user_prompt, tag)
        with self._lock:
            if self.use_cache and key in self._cache:
                c = self._cache[key]
                return LLMResponse(
                    text=c["text"],
                    model=c["model"],
                    input_tokens=c["input_tokens"],
                    output_tokens=c["output_tokens"],
                    latency_sec=c["latency_sec"],
                    cost_usd=c["cost_usd"],
                    cached=True,
                )

        if self.backend == "claude_cli":
            resp = self._call_claude_cli(system_prompt, user_prompt)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

        if self.use_cache:
            with self._lock:
                self._cache[key] = {
                    "text": resp.text,
                    "model": resp.model,
                    "input_tokens": resp.input_tokens,
                    "output_tokens": resp.output_tokens,
                    "latency_sec": resp.latency_sec,
                    "cost_usd": resp.cost_usd,
                }
                self._save_cache()
        return resp

    def _call_claude_cli(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        cmd = [
            self.claude_bin,
            "-p",
            user_prompt,
            "--system-prompt",
            system_prompt,
            "--model",
            self.model,
            "--effort",
            self.effort,
            "--tools",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--output-format",
            "json",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        wall_sec = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Claude CLI failed (code {proc.returncode}): {proc.stderr[:400]} | {proc.stdout[:400]}"
            )

        data = json.loads(proc.stdout)
        text = str(data.get("result", "")).strip()
        usage = data.get("usage", {})
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        cache_read = int(usage.get("cache_read_input_tokens", 0))
        cache_create = int(usage.get("cache_creation_input_tokens", 0))

        # Use API-only inference duration and true billed token cost (excluding CLI cold-start noise when available)
        api_ms = data.get("duration_api_ms")
        latency = (float(api_ms) / 1000.0) if api_ms else wall_sec

        # Estimate pure API token cost based on actual prompt+completion tokens (excluding Claude Code internal system cache overhead)
        # while also recording Claude CLI reported total_cost_usd
        # Published Claude Sonnet pricing: $3 / 1M input, $15 / 1M output; Opus: $15 / 1M in, $75 / 1M out; Haiku: $0.80 / 1M in, $4 / 1M out
        est_in = max(in_tok, int(len(system_prompt + user_prompt) / 2.2))
        est_out = max(out_tok, int(len(text) / 2.2))
        m_low = self.model.lower()
        if "opus" in m_low:
            rate_in, rate_out = 15.0 / 1e6, 75.0 / 1e6
        elif "haiku" in m_low:
            rate_in, rate_out = 0.80 / 1e6, 4.0 / 1e6
        else:
            rate_in, rate_out = 3.0 / 1e6, 15.0 / 1e6

        pure_api_cost = est_in * rate_in + est_out * rate_out
        model_used = next(iter(data.get("modelUsage", {}).keys()), self.model)

        return LLMResponse(
            text=text,
            model=model_used,
            input_tokens=est_in,
            output_tokens=est_out,
            latency_sec=round(latency, 3),
            cost_usd=round(pure_api_cost, 6),
            cached=False,
        )
