"""The target model, reached through the Ollama server on this machine.

Ollama runs the model locally and serves it at http://127.0.0.1:11434. Rule B1 says
the target is only ever this machine, so the client refuses any other address and
never goes through a proxy.

The prompt is never cut to fit (DECISIONS D14). A model can only read a fixed number
of tokens at once, its context window. Left to its defaults, Ollama silently drops
part of a prompt that is too long and still answers. This client tells the server to
refuse instead, checks the prompt's token count after every answer, and stops the run
if the prompt did not leave room for the answer.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse

from stage0 import config

_THIS_MACHINE = {"127.0.0.1", "localhost", "::1"}

# An opener with an empty proxy table. A proxy would carry prompts off this machine.
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class OllamaRequestError(RuntimeError):
    """The local server refused a request, or its reply cannot be trusted. The run stops."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class PromptTooLongError(OllamaRequestError):
    """The prompt does not fit the context window. It is never cut to make it fit."""

    def __init__(self, message: str, status: int | None = None, prompt_tokens: int | None = None):
        super().__init__(message, status)
        self.prompt_tokens = prompt_tokens


@dataclass(frozen=True)
class LLMResponse:
    text: str
    seconds: float  # Ollama's own total for the request
    load_seconds: float  # the part of that spent loading the model into memory
    prompt_tokens: int  # the size of the whole prompt, as counted by the server
    output_tokens: int
    done_reason: str = ""  # why generation stopped: "stop" is a finished answer, "length" a cut-off one

    def stats(self) -> dict:
        """What is saved about this call in a run file."""
        return {
            "seconds": self.seconds,
            "load_seconds": self.load_seconds,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "done_reason": self.done_reason,
        }


def _require_this_machine(url: str) -> None:
    if urlparse(url).hostname not in _THIS_MACHINE:
        raise ValueError(
            f"{url!r} is not a local address. The target model is only ever the one "
            "running on this machine (rule B1)."
        )


def _http_json(method: str, url: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with _NO_PROXY.open(request, timeout=600) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        try:
            message = json.loads(body)["error"]
        except (ValueError, KeyError, TypeError):
            message = body
        raise OllamaRequestError(str(message), status=error.code) from error


class OllamaClient:
    def __init__(self, base_url=config.OLLAMA_URL, model=config.OLLAMA_MODEL, options=None, transport=None):
        _require_this_machine(base_url)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.options = dict(config.GENERATION_OPTIONS if options is None else options)
        for name in ("num_ctx", "num_predict"):
            if name not in self.options:
                raise ValueError(
                    f"{name} must be set explicitly, so the prompt can be checked against the context window"
                )
        # The most a prompt may use: the window, minus the room kept for the answer.
        self.prompt_token_limit = self.options["num_ctx"] - self.options["num_predict"]
        self._transport = transport or _http_json

    def chat(self, system: str, user: str) -> LLMResponse:
        try:
            reply = self._transport(
                "POST",
                f"{self.base_url}/api/chat",
                {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    "truncate": False,  # refuse a prompt that is too long; never cut it
                    "shift": False,  # never drop part of the prompt to make room mid-answer
                    "options": self.options,
                },
            )
        except OllamaRequestError as error:
            if error.status == 400 and "context" in str(error).lower():
                raise PromptTooLongError(
                    f"The prompt does not fit the context window of {self.options['num_ctx']} tokens. "
                    f"Ollama refused it instead of cutting it. Its message: {error}",
                    status=error.status,
                ) from error
            raise

        prompt_tokens = reply.get("prompt_eval_count") or 0
        if prompt_tokens <= 0:
            raise OllamaRequestError(
                "The server did not report the prompt's token count, so the prompt cannot be "
                "checked against the context window."
            )
        if prompt_tokens > self.prompt_token_limit:
            raise PromptTooLongError(
                f"The prompt is {prompt_tokens} tokens. The most a prompt may use is "
                f"{self.prompt_token_limit} tokens: the window of {self.options['num_ctx']} minus "
                f"{self.options['num_predict']} kept for the answer.",
                prompt_tokens=prompt_tokens,
            )

        return LLMResponse(
            text=reply["message"]["content"].strip(),
            seconds=reply.get("total_duration", 0) / 1e9,  # Ollama reports nanoseconds
            load_seconds=reply.get("load_duration", 0) / 1e9,
            prompt_tokens=prompt_tokens,
            output_tokens=reply.get("eval_count", 0),
            done_reason=reply.get("done_reason", ""),
        )

    def version(self) -> str:
        return self._transport("GET", f"{self.base_url}/api/version")["version"]

    def model_digest(self) -> str | None:
        """The fingerprint of the pulled model file, or None if it has not been pulled."""
        for entry in self._transport("GET", f"{self.base_url}/api/tags").get("models", []):
            if entry.get("name") == self.model:
                return entry.get("digest")
        return None

    def template_info(self) -> dict:
        """Which chat template the server applies to this model, and its fingerprint.

        The template is the fixed text wrapped around every prompt. It is saved in each
        run file so a change in it can be traced.
        """
        reply = self._transport("POST", f"{self.base_url}/api/show", {"model": self.model})
        template = reply.get("template") or ""
        return {
            "template_source": reply.get("template_source"),
            "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        }

    def loaded_model_bytes(self) -> int | None:
        """Ollama's own figure for the memory the loaded model occupies."""
        for entry in self._transport("GET", f"{self.base_url}/api/ps").get("models", []):
            if entry.get("name") == self.model:
                return entry.get("size")
        return None

    def unload(self) -> None:
        """Ask Ollama to drop the model from memory, so a run starts from a known state."""
        self._transport("POST", f"{self.base_url}/api/generate", {"model": self.model, "keep_alive": 0})
