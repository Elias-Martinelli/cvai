"""Calorie estimate from a photo with an OpenAI vision model (openai SDK, Responses API).

Credentials: ``OPENAI_API_KEY``. Model: ``KCALCV_OPENAI_MODEL`` (required, e.g. the current
GPT model you have access to). The answer is parsed leniently from the text output.
"""

import os

import openai

from kcalcv.llm import Estimate, parse_estimate


def model_id() -> str:
    """Configured OpenAI model id.

    Raises:
        RuntimeError: If ``KCALCV_OPENAI_MODEL`` is not set.
    """
    model = os.environ.get("KCALCV_OPENAI_MODEL")
    if not model:
        raise RuntimeError("set KCALCV_OPENAI_MODEL (in .env) to an OpenAI vision model id")
    return model


class OpenAIEstimator:
    """Callable (jpeg_base64, prompt) -> Estimate backed by OpenAI."""

    def __init__(self, client: openai.OpenAI | None = None) -> None:
        """Create the client from the environment unless one is given.

        Args:
            client: Existing client or None.
        """
        self.client = client or openai.OpenAI()
        self.model = model_id()

    def __call__(self, image_b64: str, prompt: str) -> Estimate:
        """Ask the model for a JSON estimate.

        Args:
            image_b64: Base64 JPEG.
            prompt: Prompt text.

        Returns:
            The parsed estimate.
        """
        response = self.client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{image_b64}",
                        },
                    ],
                }
            ],
        )
        return parse_estimate(response.output_text)
