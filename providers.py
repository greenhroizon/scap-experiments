"""Minimal LLM provider clients used by the experiments and the dashboard.

Keys are read ONLY from environment variables and are never printed, logged
or written to disk:

    GEMINI_API_KEY (or GOOGLE_API_KEY)   Google AI Studio / Gemini API
    OPENROUTER_API_KEY                   OpenRouter (free ":free" models and paid ones)
    ANTHROPIC_API_KEY                    Claude API (or an `ant auth login` profile)
    OPENAI_API_KEY [+ OPENAI_BASE_URL]   OpenAI, or any OpenAI-compatible endpoint
                                         (OpenRouter, Groq, Together, vLLM, Ollama ...)

Each client offers ask(prompt) -> Answer and count(text) -> int | None.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class Answer:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_s: float
    model: str
    stop: str | None = None


class ProviderError(RuntimeError):
    pass


class DailyLimitError(ProviderError):
    """The provider's per-day quota is used up; retrying today will not help."""


def _post(url, body, headers, timeout=180, retries=5):
    data = json.dumps(body).encode()
    delay = 4.0
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            msg = e.read()[:1500].decode("utf-8", "replace")
            low = msg.lower()
            if e.code == 429 and ("per day" in low or "per-day" in low or "daily" in low):
                raise DailyLimitError(f"HTTP 429 daily limit: {msg[:300]}") from None
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(delay)
                delay = min(delay * 2, 90)
                continue
            raise ProviderError(f"HTTP {e.code}: {msg}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                time.sleep(delay)
                delay = min(delay * 2, 90)
                continue
            raise ProviderError(str(e)) from None


class Gemini:
    name = "gemini"
    BASE = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, model="gemini-3.5-flash-lite"):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ProviderError("GEMINI_API_KEY is not set")
        self._h = {"x-goog-api-key": key}      # header, so the key never appears in URLs
        self.model = model

    @staticmethod
    def available():
        return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    def list_models(self):
        req = urllib.request.Request(f"{self.BASE}/models?pageSize=200", headers=self._h)
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.load(r)
        return [dict(name=m["name"].split("/", 1)[1], version=m.get("version"),
                     input_limit=m.get("inputTokenLimit"))
                for m in d.get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])]

    def ask(self, prompt, max_tokens=4096):
        t0 = time.perf_counter()
        d = _post(f"{self.BASE}/models/{self.model}:generateContent",
                  {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                   "generationConfig": {"maxOutputTokens": max_tokens}}, self._h)
        dt = time.perf_counter() - t0
        cands = d.get("candidates") or [{}]
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = d.get("usageMetadata", {})
        out = (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)
        return Answer(text, u.get("promptTokenCount"), out, dt,
                      d.get("modelVersion", self.model), cands[0].get("finishReason"))

    def count(self, text):
        d = _post(f"{self.BASE}/models/{self.model}:countTokens",
                  {"contents": [{"role": "user", "parts": [{"text": text}]}]}, self._h)
        return d.get("totalTokens")


class Claude:
    name = "anthropic"

    def __init__(self, model="claude-opus-5-5"):
        try:
            import anthropic
        except ImportError:
            raise ProviderError("pip install anthropic") from None
        self.client = anthropic.Anthropic()
        self.model = model

    @staticmethod
    def available():
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def ask(self, prompt, max_tokens=4096):
        t0 = time.perf_counter()
        r = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}])
        dt = time.perf_counter() - t0
        text = "".join(b.text for b in r.content if b.type == "text")
        return Answer(text, r.usage.input_tokens, r.usage.output_tokens, dt, r.model, r.stop_reason)

    def count(self, text):
        return self.client.messages.count_tokens(
            model=self.model, messages=[{"role": "user", "content": text}]).input_tokens


class OpenAICompatible:
    name = "openai"

    def __init__(self, model="gpt-4o-mini"):
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise ProviderError("OPENAI_API_KEY is not set")
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = model

    @staticmethod
    def available():
        return bool(os.environ.get("OPENAI_API_KEY"))

    def ask(self, prompt, max_tokens=4096):
        t0 = time.perf_counter()
        d = _post(f"{self.base}/chat/completions",
                  {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "max_completion_tokens": max_tokens},
                  {"authorization": f"Bearer {self.key}"})
        dt = time.perf_counter() - t0
        c = d["choices"][0]
        u = d.get("usage", {})
        return Answer(c["message"].get("content") or "", u.get("prompt_tokens"),
                      u.get("completion_tokens"), dt, d.get("model", self.model),
                      c.get("finish_reason"))

    def count(self, text):
        return None   # no public counting endpoint; use local tiktoken counts


class OpenRouter(OpenAICompatible):
    """OpenRouter's OpenAI-compatible API. Free models end in ':free' and are
    limited to 20 requests/minute and 50 requests/day (1000/day once the account
    has bought at least 10 credits); see https://openrouter.ai/docs/api/reference/limits"""
    name = "openrouter"
    BASE = "https://openrouter.ai/api/v1"

    def __init__(self, model="auto-free"):
        self.key = os.environ.get("OPENROUTER_API_KEY")
        if not self.key:
            raise ProviderError("OPENROUTER_API_KEY is not set")
        self.base = os.environ.get("OPENROUTER_BASE_URL", self.BASE).rstrip("/")
        self.model = model

    @staticmethod
    def available():
        return bool(os.environ.get("OPENROUTER_API_KEY"))

    def _get(self, path):
        req = urllib.request.Request(self.base + path,
                                     headers={"authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)

    def key_info(self):
        """Limits of this key (no secret in the answer): daily free-model quota etc."""
        return self._get("/key").get("data", {})

    def list_models(self, free_only=True):
        out = []
        for m in self._get("/models").get("data", []):
            mid = m.get("id", "")
            pr = m.get("pricing") or {}
            free = mid.endswith(":free") or (str(pr.get("prompt")) in ("0", "0.0")
                                             and str(pr.get("completion")) in ("0", "0.0"))
            if free_only and not free:
                continue
            arch = m.get("architecture") or {}
            out.append(dict(name=mid, context=m.get("context_length") or 0,
                            input=arch.get("input_modalities") or [],
                            output=arch.get("output_modalities") or [],
                            created=m.get("created")))
        return out

    def ask(self, prompt, max_tokens=4096):
        t0 = time.perf_counter()
        d = _post(f"{self.base}/chat/completions",
                  {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "temperature": 0,
                   "usage": {"include": True}},
                  {"authorization": f"Bearer {self.key}", "X-Title": "SCAP experiments"},
                  retries=6)
        dt = time.perf_counter() - t0
        if "error" in d and not d.get("choices"):
            raise ProviderError(str(d["error"])[:300])
        c = d["choices"][0]
        u = d.get("usage", {})
        return Answer(c["message"].get("content") or "", u.get("prompt_tokens"),
                      u.get("completion_tokens"), dt, d.get("model", self.model),
                      c.get("finish_reason"))


PROVIDERS = {"gemini": Gemini, "anthropic": Claude, "openai": OpenAICompatible,
             "openrouter": OpenRouter}
DEFAULT_MODEL = {"gemini": "gemini-3.5-flash-lite", "anthropic": "claude-opus-5-5",
                 "openai": "gpt-4o-mini", "openrouter": "meta-llama/llama-3.3-70b-instruct:free"}


def make(spec: str):
    """'gemini', 'gemini:gemini-3.5-flash', 'anthropic:claude-sonnet-5-5', ..."""
    prov, _, model = spec.partition(":")
    if prov not in PROVIDERS:
        raise ProviderError(f"unknown provider {prov!r}; choose from {list(PROVIDERS)}")
    return PROVIDERS[prov](model or DEFAULT_MODEL[prov])


def detected():
    return {k: v.available() for k, v in PROVIDERS.items()}
