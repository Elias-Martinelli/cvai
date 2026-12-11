from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from kcalcv import llm, llm_claude
from kcalcv.llm import Estimate, EstimateCache


def _photo(tmp_path: Path) -> Path:
    path = tmp_path / "plate.png"
    Image.fromarray(np.full((40, 60, 3), 200, dtype=np.uint8)).save(path)
    return path


def test_parse_estimate_accepts_fenced_json() -> None:
    text = 'Sure:\n```json\n{"dish": "rice", "mass_g": 150, "kcal": 195, "reasoning": "x"}\n```'
    est = llm.parse_estimate(text)
    assert est.kcal == 195
    assert est.dish == "rice"


def test_parse_estimate_rejects_missing_fields() -> None:
    with pytest.raises(ValueError):
        llm.parse_estimate('{"dish": "rice"}')
    with pytest.raises(ValueError):
        llm.parse_estimate("no json here")


def test_build_prompt_appends_context() -> None:
    assert llm.build_prompt() == llm.PROMPT
    assert llm.build_prompt("The total food mass is 200 g.").endswith("200 g.")


def test_encode_image_returns_jpeg_and_hash(tmp_path: Path) -> None:
    b64, sha = llm.encode_image(_photo(tmp_path))
    assert b64.startswith("/9j/")  # JPEG magic bytes in base64
    assert len(sha) == 64


def test_estimate_photo_uses_cache(tmp_path: Path) -> None:
    calls = []

    def fake(image_b64: str, prompt: str) -> Estimate:
        calls.append(prompt)
        return Estimate(dish="rice", mass_g=100, kcal=130)

    cache_path = tmp_path / "cache.jsonl"
    photo = _photo(tmp_path)
    first = llm.estimate_photo(photo, "fake", "m1", fake, EstimateCache(cache_path))
    again = llm.estimate_photo(photo, "fake", "m1", fake, EstimateCache(cache_path))
    assert first == again
    assert len(calls) == 1  # second call served from the file cache
    llm.estimate_photo(photo, "fake", "m1", fake, EstimateCache(cache_path), context="mass 1 g")
    assert len(calls) == 2  # different prompt, new request


class _FakeMessages:
    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.kwargs: dict = {}

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.kwargs = kwargs
        return self.response


def _fake_client(response: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(beta=SimpleNamespace(messages=_FakeMessages(response)))


def test_claude_estimator_sends_image_and_parses_json() -> None:
    text = SimpleNamespace(
        type="text", text='{"dish": "egg", "mass_g": 50, "kcal": 72, "reasoning": "one egg"}'
    )
    client = _fake_client(SimpleNamespace(stop_reason="end_turn", content=[text]))
    est = llm_claude.ClaudeEstimator(client)("aGVsbG8=", "prompt")
    assert est.kcal == 72
    sent = client.beta.messages.kwargs
    assert sent["model"] == llm_claude.DEFAULT_MODEL
    assert sent["messages"][0]["content"][0]["source"]["data"] == "aGVsbG8="
    assert sent["output_config"]["format"]["type"] == "json_schema"


def test_claude_estimator_raises_on_refusal() -> None:
    client = _fake_client(SimpleNamespace(stop_reason="refusal", stop_details=None, content=[]))
    with pytest.raises(llm_claude.RefusalError):
        llm_claude.ClaudeEstimator(client)("aGVsbG8=", "prompt")
