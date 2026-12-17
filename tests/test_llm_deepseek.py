from types import SimpleNamespace

import pytest

from kcalcv import llm_deepseek


class _FakeCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.kwargs: dict = {}

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.kwargs = kwargs
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _client(content: str) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions(content)))


def test_model_id_defaults_to_vision_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KCALCV_DEEPSEEK_MODEL", raising=False)
    assert llm_deepseek.model_id() == "deepseek-flash"
    monkeypatch.setenv("KCALCV_DEEPSEEK_MODEL", "other-model")
    assert llm_deepseek.model_id() == "other-model"


def test_make_client_needs_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        llm_deepseek.make_client()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    assert str(llm_deepseek.make_client().base_url).startswith("https://api.deepseek.com")


def test_estimator_sends_image_and_parses_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KCALCV_DEEPSEEK_MODEL", raising=False)
    client = _client('{"dish": "rice", "mass_g": 150, "kcal": 195, "reasoning": "x"}')
    est = llm_deepseek.DeepSeekEstimator(client)("AAAA", "prompt")
    assert est.kcal == 195
    sent = client.chat.completions.kwargs
    assert sent["model"] == "deepseek-flash"
    assert sent["response_format"] == {"type": "json_object"}
    image = sent["messages"][0]["content"][1]
    assert image["image_url"]["url"] == "data:image/jpeg;base64,AAAA"


def test_estimator_rejects_empty_answer() -> None:
    with pytest.raises(ValueError):
        llm_deepseek.DeepSeekEstimator(_client(""))("AAAA", "prompt")
