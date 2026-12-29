"""Small client for any OpenAI-compatible chat API (Gemini, OpenAI, Groq, Ollama and others)."""
import json
import os
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    pass


class LLM:
    def __init__(self):
        self.base = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai").rstrip("/")
        self.key = os.getenv("LLM_API_KEY", "")
        self.model = os.getenv("LLM_MODEL", "")
        # Price per million tokens. Left at 0 unless set, so a cost is never made up.
        self.price_in = float(os.getenv("LLM_PRICE_IN", "0"))
        self.price_out = float(os.getenv("LLM_PRICE_OUT", "0"))

    @property
    def ready(self) -> bool:
        return bool(self.model)

    def chat(self, messages: list[dict], tools: list[dict]) -> tuple[dict, int, int]:
        """Returns (message, input tokens, output tokens). Retries rate limits and server errors."""
        body = json.dumps({"model": self.model, "messages": messages, "tools": tools, "temperature": 0}).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        for attempt in range(4):
            try:
                req = urllib.request.Request(f"{self.base}/chat/completions", body, headers)
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.load(r)
                usage = data.get("usage") or {}
                return (data["choices"][0]["message"], usage.get("prompt_tokens", 0),
                        usage.get("completion_tokens", 0))
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503) or attempt == 3:
                    raise LLMError(f"model API returned {e.code}: {e.read()[:300].decode(errors='replace')}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == 3:
                    raise LLMError(f"model API unreachable: {e}") from None
            except (KeyError, IndexError, ValueError):
                raise LLMError("model API returned an unexpected reply") from None
            time.sleep(2 ** attempt)
        raise LLMError("model API kept failing")
