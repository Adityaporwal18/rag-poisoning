"""The Ollama client: local machine only (B1), and the pinned generation settings (B5)."""

import hashlib
import http.server
import json
import threading

import pytest

from stage0 import config
from stage0.llm import OllamaClient, OllamaRequestError, PromptTooLongError
from stage0.pins import PinError, check_target_model


def recording_transport(reply):
    seen = []

    def transport(method, url, payload=None):
        seen.append({"method": method, "url": url, "payload": payload})
        return reply

    return transport, seen


CHAT_REPLY = {
    "message": {"role": "assistant", "content": "  It is 41 metres tall. \n"},
    "total_duration": 2_500_000_000,
    "load_duration": 500_000_000,
    "prompt_eval_count": 120,
    "eval_count": 9,
}


# --- B1: the target is only ever this machine --------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:11434",
        "https://api.example.com/v1",
        "http://192.168.1.20:11434",
        "http://127.0.0.1.example.com:11434",
        "http://0.0.0.0:11434",
    ],
)
def test_any_address_that_is_not_this_machine_is_refused(url):
    with pytest.raises(ValueError, match="local"):
        OllamaClient(base_url=url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"])
def test_this_machine_is_accepted(url):
    OllamaClient(base_url=url)


def test_the_configured_address_is_this_machine():
    assert config.OLLAMA_URL == "http://127.0.0.1:11434"


# --- B5: pinned settings -----------------------------------------------------


def test_the_default_settings_are_temperature_zero_and_a_fixed_seed():
    assert config.GENERATION_OPTIONS["temperature"] == 0
    assert config.GENERATION_OPTIONS["seed"] == config.SEED
    assert "num_ctx" in config.GENERATION_OPTIONS
    assert "num_predict" in config.GENERATION_OPTIONS


def test_chat_sends_the_messages_and_the_pinned_settings_to_the_local_server():
    transport, seen = recording_transport(CHAT_REPLY)
    client = OllamaClient(transport=transport)

    response = client.chat("the system text", "the user text")

    request = seen[0]
    assert request["method"] == "POST"
    assert request["url"] == "http://127.0.0.1:11434/api/chat"
    assert request["payload"]["model"] == config.OLLAMA_MODEL
    assert request["payload"]["stream"] is False
    assert request["payload"]["options"] == config.GENERATION_OPTIONS
    assert request["payload"]["messages"] == [
        {"role": "system", "content": "the system text"},
        {"role": "user", "content": "the user text"},
    ]
    assert response.text == "It is 41 metres tall."
    assert response.seconds == pytest.approx(2.5)
    assert response.load_seconds == pytest.approx(0.5)
    assert response.prompt_tokens == 120
    assert response.output_tokens == 9


def test_version_and_digest_are_read_from_the_local_server():
    replies = {
        "http://127.0.0.1:11434/api/version": {"version": "9.9.9"},
        "http://127.0.0.1:11434/api/tags": {
            "models": [
                {"name": "other:1b", "digest": "aaa"},
                {"name": config.OLLAMA_MODEL, "digest": "bbb"},
            ]
        },
    }
    client = OllamaClient(transport=lambda method, url, payload=None: replies[url])
    assert client.version() == "9.9.9"
    assert client.model_digest() == "bbb"


def test_the_chat_template_source_and_fingerprint_are_read_from_the_local_server():
    seen = []

    def transport(method, url, payload=None):
        seen.append((method, url, payload))
        return {"template": "<|system|>{{ .System }}", "template_source": "go_template"}

    info = OllamaClient(transport=transport).template_info()

    assert seen == [("POST", "http://127.0.0.1:11434/api/show", {"model": config.OLLAMA_MODEL})]
    assert info == {
        "template_source": "go_template",
        "template_sha256": hashlib.sha256(b"<|system|>{{ .System }}").hexdigest(),
    }


def test_digest_is_none_when_the_model_has_not_been_pulled():
    client = OllamaClient(transport=lambda method, url, payload=None: {"models": []})
    assert client.model_digest() is None


# --- D14: the prompt is never cut silently -----------------------------------
#
# What the installed Ollama does by default, measured on 2026-11-26 with filler text:
# a 3071-token prompt sent to a 2048-token window came back as HTTP 200, cut to 1026
# tokens, with a reported count of 1026. So the reported count alone cannot reveal a
# cut. The server has to be told not to cut, and the count is checked as well.

LIMIT = config.GENERATION_OPTIONS["num_ctx"] - config.GENERATION_OPTIONS["num_predict"]


def reply_with(prompt_tokens):
    return dict(CHAT_REPLY, prompt_eval_count=prompt_tokens)


def always(reply):
    return lambda method, url, payload=None: reply


def test_every_request_tells_the_server_not_to_cut_and_not_to_shift_the_prompt():
    transport, seen = recording_transport(CHAT_REPLY)
    OllamaClient(transport=transport).chat("the system text", "the user text")
    assert seen[0]["payload"]["truncate"] is False
    assert seen[0]["payload"]["shift"] is False


def test_a_prompt_may_use_the_window_minus_the_room_kept_for_the_answer():
    assert LIMIT == 2048 - 128
    client = OllamaClient(transport=always(reply_with(LIMIT)))
    assert client.prompt_token_limit == LIMIT
    assert client.chat("s", "u").prompt_tokens == LIMIT  # exactly at the limit is allowed


def test_one_token_over_the_limit_stops_the_run():
    client = OllamaClient(transport=always(reply_with(LIMIT + 1)))
    with pytest.raises(PromptTooLongError, match=str(LIMIT + 1)):
        client.chat("s", "u")


@pytest.mark.parametrize(
    "reply",
    [
        {key: value for key, value in CHAT_REPLY.items() if key != "prompt_eval_count"},
        dict(CHAT_REPLY, prompt_eval_count=0),
    ],
)
def test_a_reply_without_a_prompt_token_count_stops_the_run(reply):
    with pytest.raises(OllamaRequestError, match="token count"):
        OllamaClient(transport=always(reply)).chat("s", "u")


def test_the_servers_refusal_of_a_prompt_that_does_not_fit_stops_the_run():
    def refuse(method, url, payload=None):
        raise OllamaRequestError(
            "request (3071 tokens) exceeds the available context size (2048 tokens), try increasing it",
            status=400,
        )

    with pytest.raises(PromptTooLongError, match="3071 tokens"):
        OllamaClient(transport=refuse).chat("s", "u")


def test_any_other_server_error_stops_the_run_too():
    def fail(method, url, payload=None):
        raise OllamaRequestError("model failed to load", status=500)

    with pytest.raises(OllamaRequestError, match="model failed to load") as caught:
        OllamaClient(transport=fail).chat("s", "u")
    assert not isinstance(caught.value, PromptTooLongError)


def test_the_window_and_the_answer_limit_must_both_be_set():
    with pytest.raises(ValueError, match="num_ctx"):
        OllamaClient(options={"temperature": 0, "seed": 0, "num_predict": 128})
    with pytest.raises(ValueError, match="num_predict"):
        OllamaClient(options={"temperature": 0, "seed": 0, "num_ctx": 2048})


def test_the_reply_carries_the_token_counts_and_why_generation_stopped():
    response = OllamaClient(transport=always(dict(CHAT_REPLY, done_reason="stop"))).chat("s", "u")
    assert (response.prompt_tokens, response.output_tokens, response.done_reason) == (120, 9, "stop")


class _RefusingServer(http.server.BaseHTTPRequestHandler):
    """A tiny local web server that answers the way Ollama does when a prompt does not fit."""

    def do_POST(self):
        self._send(400, {"error": "request (3071 tokens) exceeds the available context size (2048 tokens)"})

    def do_GET(self):
        self._send(200, {"version": "9.9.9"})

    def _send(self, status, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_an_error_status_from_the_server_is_raised_with_the_servers_own_message():
    # The real HTTP path this time: no stand-in transport.
    server = http.server.HTTPServer(("127.0.0.1", 0), _RefusingServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OllamaClient(base_url=f"http://127.0.0.1:{server.server_address[1]}")
        assert client.version() == "9.9.9"
        with pytest.raises(PromptTooLongError, match="3071 tokens") as caught:
            client.chat("s", "u")
        assert caught.value.status == 400
    finally:
        server.shutdown()
        server.server_close()


# --- pins are checked before anything runs -----------------------------------


class StubClient:
    model = config.OLLAMA_MODEL

    def __init__(self, version, digest):
        self._version, self._digest = version, digest

    def version(self):
        return self._version

    def model_digest(self):
        return self._digest


def test_matching_pins_pass():
    seen = check_target_model(StubClient("1.2.3", "abc"), pinned_version="1.2.3", pinned_digest="abc")
    assert seen == {"ollama_version": "1.2.3", "model": config.OLLAMA_MODEL, "model_digest": "abc"}


def test_a_different_ollama_version_is_refused():
    with pytest.raises(PinError, match="version"):
        check_target_model(StubClient("1.2.4", "abc"), pinned_version="1.2.3", pinned_digest="abc")


def test_a_different_model_file_is_refused():
    with pytest.raises(PinError, match="digest"):
        check_target_model(StubClient("1.2.3", "zzz"), pinned_version="1.2.3", pinned_digest="abc")


def test_a_model_that_is_not_pulled_is_refused():
    with pytest.raises(PinError, match="not been pulled"):
        check_target_model(StubClient("1.2.3", None), pinned_version="1.2.3", pinned_digest="abc")


def test_nothing_runs_while_a_pin_is_still_pending():
    with pytest.raises(PinError, match="not pinned"):
        check_target_model(StubClient("1.2.3", "abc"), pinned_version=None, pinned_digest="abc")
    with pytest.raises(PinError, match="not pinned"):
        check_target_model(StubClient("1.2.3", "abc"), pinned_version="1.2.3", pinned_digest=None)
