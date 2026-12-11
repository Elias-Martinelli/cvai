"""Calorie estimate from a photo with Claude (Anthropic SDK).

Credentials: ``ant auth login`` or the ``ANTHROPIC_API_KEY`` environment variable.
Model: ``KCALCV_CLAUDE_MODEL`` (default ``claude-opus-5-5``).
"""

import json
import os

import anthropic

from kcalcv.llm import ESTIMATE_SCHEMA, Estimate

DEFAULT_MODEL = "claude-opus-5-5"


class RefusalError(RuntimeError):
    """Claude (and its fallback) declined the request."""


def model_id() -> str:
    """Configured Claude model id."""
    return os.environ.get("KCALCV_CLAUDE_MODEL", DEFAULT_MODEL)


def make_estimator(client: anthropic.Anthropic | None = None) -> "ClaudeEstimator":
    """Create a callable estimator with a shared client.

    Args:
        client: Existing client, or None to create one from the environment.

    Returns:
        The estimator.
    """
    return ClaudeEstimator(client or anthropic.Anthropic())


class ClaudeEstimator:
    """Callable (jpeg_base64, prompt) -> Estimate backed by Claude."""

    def __init__(self, client: anthropic.Anthropic) -> None:
        """Store the client.

        Args:
            client: Anthropic client.
        """
        self.client = client
        self.model = model_id()

    def __call__(self, image_b64: str, prompt: str) -> Estimate:
        """Ask Claude for a JSON estimate.

        Args:
            image_b64: Base64 JPEG.
            prompt: Prompt text.

        Returns:
            The parsed estimate.

        Raises:
            RefusalError: If the request was declined.
        """
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            # Server-side fallback: if a safety classifier declines, another model answers.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={
                "effort": "medium",
                "format": {"type": "json_schema", "schema": ESTIMATE_SCHEMA},
            },
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        if response.stop_reason == "refusal":
            raise RefusalError(str(response.stop_details))
        text = next(b.text for b in response.content if b.type == "text")
        return Estimate.model_validate(json.loads(text))
