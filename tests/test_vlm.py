"""vlm-line: a vision-language model in a local Ollama server, tested with a fake server."""
import argparse
import base64
import io
import urllib.error

import pytest
from PIL import Image

from trilium_hwr import __main__ as cli
from trilium_hwr.baselines import (VLM_MODEL, VLM_PROMPT, RecogniserUnavailable, VlmLine, clean_vlm_reply,
                                   get_baseline)
from trilium_hwr.ink import Stroke

TAGS = {"models": [{"name": "qwen2.5vl:3b", "model": "qwen2.5vl:3b", "digest": "abc123def4567890"},
                   {"name": "llava:latest", "model": "llava:latest", "digest": "fff000"}]}


class FakeOllama:
    def __init__(self, reply="hello world", tags=TAGS, version="0.13.5"):
        self.reply, self.tags, self.version, self.calls = reply, tags, version, []

    def __call__(self, method, path, body):
        self.calls.append((method, path, body))
        if path == "/api/tags":
            return self.tags
        if path == "/api/version":
            if self.version is None:
                raise OSError("down")
            return {"version": self.version}
        if path == "/api/chat":
            return {"message": {"role": "assistant", "content": self.reply}}
        raise AssertionError(path)


def line():
    return [Stroke(points=[(0, 0, 0.5), (10, 20, 0.5), (20, 0, 0.5)], width=1.0),
            Stroke(points=[(30, 0, 0.5), (40, 20, 0.5)], width=1.0)]


def test_sends_the_line_as_one_png_with_the_fixed_prompt_and_no_randomness():
    fake = FakeOllama()
    rec = VlmLine(transport=fake)
    assert rec.recognise_line(line()) == "hello world"
    method, path, body = fake.calls[-1]
    assert (method, path) == ("POST", "/api/chat")
    assert body["model"] == VLM_MODEL and body["stream"] is False
    assert body["options"]["temperature"] == 0 and body["options"]["seed"] == 0
    msg = body["messages"][0]
    assert msg["content"] == VLM_PROMPT and len(msg["images"]) == 1
    img = Image.open(io.BytesIO(base64.b64decode(msg["images"][0])))
    assert img.format == "PNG" and img.height == 96


def test_an_empty_line_is_not_sent():
    fake = FakeOllama()
    rec = VlmLine(transport=fake)
    assert rec.recognise_line([]) == ""
    assert rec.recognise_line([Stroke(points=[], width=1.0)]) == ""
    assert [c[1] for c in fake.calls] == ["/api/tags"]


@pytest.mark.parametrize("reply, text", [
    ("hello world", "hello world"),
    ("  hello \n world  ", "hello world"),
    ('"hello world"', "hello world"),
    ("\u201chello world\u201d", "hello world"),
    ("```\nhello world\n```", "hello world"),
    ("```text\nhello world\n```", "hello world"),
    ("```hello world```", "hello world"),
    ("```\nhello world```", "hello world"),
    ("Text: ```hello world```", "hello world"),
    ("Text: hello world", "hello world"),
    ('He said "no"', 'He said "no"'),
    ("it's", "it's"),
    ('"a" and "b"', '"a" and "b"'),
    ("", ""),
])
def test_reply_cleaning(reply, text):
    assert clean_vlm_reply(reply) == text


def test_no_server_or_no_model_is_unavailable():
    def refused(method, path, body):
        raise urllib.error.URLError("connection refused")
    with pytest.raises(RecogniserUnavailable, match="ollama pull"):
        VlmLine(transport=refused)
    with pytest.raises(RecogniserUnavailable, match="no model 'minicpm-v'"):
        VlmLine(model="minicpm-v", transport=FakeOllama())


def test_a_model_without_a_tag_matches_latest():
    rec = VlmLine(model="llava", transport=FakeOllama())
    assert "digest fff000" in rec.describe()


def test_describe_names_model_digest_version_and_prompt_and_never_fails():
    rec = VlmLine(transport=FakeOllama())
    d = rec.describe()
    assert d.startswith("vlm-line: qwen2.5vl:3b (digest abc123def456)") and "Ollama 0.13.5" in d
    assert "temperature 0" in d and "prompt sha256" in d
    assert "Ollama unknown" in VlmLine(transport=FakeOllama(version=None)).describe()
    assert rec.caveat and rec.unit == "line"


def test_height_must_be_sensible():
    with pytest.raises(ValueError):
        VlmLine(height=8, transport=FakeOllama())


def test_cli_flags_reach_the_baseline(monkeypatch):
    seen = {}

    def fake_get(name, **kwargs):
        seen.update(kwargs, name=name)
        return "rec"
    monkeypatch.setattr(cli, "get_baseline", fake_get)
    p = argparse.ArgumentParser()
    p.add_argument("--baseline")
    cli._add_baseline_flags(p)
    args = p.parse_args(["--baseline", "vlm-line", "--vlm-model", "llava", "--vlm-height", "128"])
    assert cli._recogniser(args) == "rec"
    assert seen == {"name": "vlm-line", "model": "llava", "url": "http://localhost:11434", "height": 128}


def test_registered_as_a_baseline():
    assert isinstance(get_baseline("vlm-line", transport=FakeOllama()), VlmLine)
