"""Model clients for the agent.

``OpenAICompatible`` talks to any chat-completions endpoint (OpenRouter,
Together, DeepInfra, a vLLM server). It uses only the standard library, so the
loop has no dependencies. The API key is read from an environment variable
whose name the config gives, and never from a file in the repo.

``Scripted`` replays fixed responses, for tests and dry runs.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Completion:
    text: str
    reasoning: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: Dict = field(default_factory=dict)


class LLM:
    name: str = "llm"

    def complete(self, messages: List[Dict[str, str]]) -> Completion:
        raise NotImplementedError


class OpenAICompatible(LLM):
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str,
        temperature: float = 0.6,
        max_tokens: int = 4096,
        timeout: float = 300.0,
        retries: int = 4,
        extra_body: Optional[Dict] = None,
    ):
        self.name = model
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.extra_body = extra_body or {}

    def complete(self, messages: List[Dict[str, str]]) -> Completion:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"environment variable {self.api_key_env} is not set")
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        delay = 5.0
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                status = getattr(e, "code", None)
                if attempt == self.retries or (status is not None and status < 500 and status != 429):
                    raise
                time.sleep(delay)
                delay *= 2
        msg = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        # Providers put the reasoning trace of thinking models in one of these.
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        return Completion(
            text=msg.get("content") or "",
            reasoning=reasoning,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            raw=data,
        )


class Scripted(LLM):
    """Returns the given responses in order, then repeats the last one."""

    def __init__(self, responses: List[str]):
        self.name = "scripted"
        self.responses = list(responses)
        self.calls: List[List[Dict[str, str]]] = []

    def complete(self, messages: List[Dict[str, str]]) -> Completion:
        self.calls.append(messages)
        i = min(len(self.calls) - 1, len(self.responses) - 1)
        return Completion(text=self.responses[i])
