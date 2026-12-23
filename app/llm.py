"""Minimal Ollama chat client with tool-calling support."""

import time

import httpx


class LLMUnavailable(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout: float = 180.0):
        self.base_url, self.model, self.timeout = base_url, model, timeout

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Send a chat request and return the assistant message (may contain tool_calls)."""
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        }
        if tools:
            body["tools"] = tools
        try:
            resp = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMUnavailable(f"Ollama returned {exc.response.status_code}: {exc.response.text[:200]}")
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Cannot reach Ollama at {self.base_url}: {exc}")
        return resp.json()["message"]


class OpenAICompatClient:
    """Chat client for OpenAI-compatible APIs (Groq by default)."""

    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 60.0):
        self.base_url, self.model, self.api_key, self.timeout = base_url, model, api_key, timeout

    @staticmethod
    def _clean(message: dict) -> dict:
        """Keep only the fields the OpenAI schema allows for each role."""
        allowed = {"assistant": ("tool_calls",), "tool": ("tool_call_id",)}.get(message["role"], ())
        out = {"role": message["role"], "content": message.get("content") or ""}
        out.update({k: message[k] for k in allowed if message.get(k)})
        return out

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        body = {
            "model": self.model,
            "messages": [self._clean(m) for m in messages],
            "temperature": 0,
        }
        if tools:
            body["tools"] = tools
        try:
            for attempt in range(3):
                resp = httpx.post(
                    f"{self.base_url}/chat/completions",
                    json=body,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=self.timeout,
                )
                if resp.status_code != 429 or attempt == 2:
                    break
                # free tiers are rate limited per minute: wait as told, within reason
                try:
                    wait = float(resp.headers.get("retry-after", 5))
                except ValueError:
                    wait = 5.0
                time.sleep(min(max(wait, 1.0), 20.0))
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMUnavailable(f"LLM API returned {exc.response.status_code}: {exc.response.text[:200]}")
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Cannot reach LLM API at {self.base_url}: {exc}")
        return resp.json()["choices"][0]["message"]


def make_llm(settings):
    if settings.llm_provider == "groq":
        if not settings.llm_api_key:
            raise RuntimeError("GROQ_API_KEY is required when POLICYLENS_LLM_PROVIDER=groq")
        return OpenAICompatClient(settings.llm_api_url, settings.llm_model, settings.llm_api_key)
    return OllamaClient(settings.ollama_url, settings.llm_model)
