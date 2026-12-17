"""Calorie estimate from a photo with DeepSeek (OpenAI-compatible Chat Completions API).

Credentials: ``DEEPSEEK_API_KEY``. Model: ``KCALCV_DEEPSEEK_MODEL``, default ``deepseek-flash``,
the DeepSeek model that accepts images (``deepseek-v4-pro`` does not). JSON output mode is on.
"""

import os

import openai

from kcalcv.llm import Estimate, parse_estimate

BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"


def model_id() -> str:
    """Configured DeepSeek model id (``KCALCV_DEEPSEEK_MODEL`` or the default)."""
    return os.environ.get("KCALCV_DEEPSEEK_MODEL") or DEFAULT_MODEL


def make_client() -> openai.OpenAI:
    """OpenAI SDK client pointed at the DeepSeek API.

    Raises:
        RuntimeError: If ``DEEPSEEK_API_KEY`` is not set.
    """
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("set DEEPSEEK_API_KEY (in .env), key from platform.deepseek.com")
    return openai.OpenAI(api_key=key, base_url=BASE_URL)


class DeepSeekEstimator:
    """Callable (jpeg_base64, prompt) -> Estimate backed by DeepSeek."""

    def __init__(self, client: openai.OpenAI | None = None) -> None:
        """Create the client from the environment unless one is given.

        Args:
            client: Existing client or None.
        """
        self.client = client or make_client()
        self.model = model_id()

    def __call__(self, image_b64: str, prompt: str) -> Estimate:
        """Ask the model for a JSON estimate.

        Args:
            image_b64: Base64 JPEG.
            prompt: Prompt text (must ask for JSON, which ``llm.PROMPT`` does).

        Returns:
            The parsed estimate.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                    ],
                }
            ],
            response_format={"type": "json_object"},
        )
        return parse_estimate(response.choices[0].message.content or "")
