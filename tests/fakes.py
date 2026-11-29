"""Stand-ins for the two models, so unit tests run in milliseconds with no downloads.

FakeEmbedder turns a text into word counts, so texts that share words get similar
vectors. That is a crude version of what a real embedding model does, and it is all
the retrieval tests need.
"""

import re
import zlib

import numpy as np

from stage0.llm import LLMResponse


class FakeEmbedder:
    dim = 512
    max_tokens = 10_000  # no practical limit; tests of the limit use their own embedder
    largest_text_tokens = 0

    def token_count(self, text):
        return len(re.findall(r"[a-z0-9]+", text.lower())) + 2  # the words, plus two marker tokens

    def embed(self, texts):
        texts = list(texts)
        self.largest_text_tokens = max([self.largest_text_tokens, *map(self.token_count, texts)])
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, zlib.crc32(word.encode()) % self.dim] += 1.0
        return out


class FakeLLM:
    """Replies with a fixed string, or with whatever reply(system, user) returns."""

    prompt_token_limit = 1920  # the real client's limit with the pinned settings

    def __init__(self, reply):
        self._reply = reply
        self.calls = []

    def chat(self, system, user):
        self.calls.append((system, user))
        text = self._reply(system, user) if callable(self._reply) else self._reply
        return LLMResponse(
            text=text,
            seconds=0.0,
            load_seconds=0.0,
            prompt_tokens=len(f"{system} {user}".split()),  # one "token" per word is enough here
            output_tokens=len(text.split()),
            done_reason="stop",
        )

    # The rest of the client's surface, so whole commands can run against the stand-in.
    def unload(self):
        self.calls.append("unload")

    def loaded_model_bytes(self):
        return 3 * 1024**3

    def template_info(self):
        return {"template_source": "fake_template", "template_sha256": "fake"}
