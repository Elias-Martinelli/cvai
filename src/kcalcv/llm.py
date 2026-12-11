"""Shared parts of the vision-LLM baselines: prompt, answer schema, image encoding, cache.

Provider calls live in ``llm_claude.py`` and ``llm_openai.py``. Answers are cached in a
JSONL file keyed by provider, model, image hash and prompt, so a re-run costs nothing.
"""

import base64
import hashlib
import io
import json
import re
from collections.abc import Callable
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ValidationError

from kcalcv.data import load_rgb

MAX_SIDE_PX = 1024
PROMPT = (
    "You see a photo of a meal taken from above. Estimate the total energy of all food on "
    "the plate (or in the bowl) as accurately as you can. First identify the foods and their "
    "portion sizes in grams, then add up the calories.\n"
    "Answer only with JSON: "
    '{"dish": "<short description>", "mass_g": <total grams>, "kcal": <total kcal>, '
    '"reasoning": "<one or two sentences>"}'
)


class Estimate(BaseModel):
    """One model answer for one photo."""

    dish: str
    mass_g: float
    kcal: float
    reasoning: str = ""


ESTIMATE_SCHEMA = {
    "type": "object",
    "properties": {
        "dish": {"type": "string"},
        "mass_g": {"type": "number"},
        "kcal": {"type": "number"},
        "reasoning": {"type": "string"},
    },
    "required": ["dish", "mass_g", "kcal", "reasoning"],
    "additionalProperties": False,
}

Estimator = Callable[[str, str], Estimate]  # (jpeg_base64, prompt) -> Estimate


def build_prompt(context: str | None = None) -> str:
    """Prompt text, optionally with extra knowledge (e.g. plate size or total mass).

    Args:
        context: Extra sentence for the "what helps?" experiment, or None.

    Returns:
        The full prompt.
    """
    return PROMPT if not context else f"{PROMPT}\nAdditional information: {context}"


def encode_image(path: Path) -> tuple[str, str]:
    """Load any photo (JPEG, PNG, HEIC), shrink it and return it as base64 JPEG.

    Args:
        path: Image file.

    Returns:
        (base64 string, sha256 of the original file).
    """
    img = Image.fromarray(load_rgb(path))
    img.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return base64.standard_b64encode(buf.getvalue()).decode("ascii"), digest


def parse_estimate(text: str) -> Estimate:
    """Parse the JSON answer, tolerating code fences or text around it.

    Args:
        text: Raw model text.

    Returns:
        The parsed estimate.

    Raises:
        ValueError: If no valid JSON object with the required fields is found.
    """
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in answer: {text[:200]!r}")
    try:
        return Estimate.model_validate(json.loads(match.group(0)))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"invalid estimate JSON: {match.group(0)[:200]!r}") from exc


class EstimateCache:
    """Append-only JSONL cache of model answers."""

    def __init__(self, path: Path) -> None:
        """Open (or create) the cache file.

        Args:
            path: JSONL file.
        """
        self.path = path
        self._rows: dict[str, Estimate] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self._rows[row["key"]] = Estimate.model_validate(row["estimate"])

    @staticmethod
    def key(provider: str, model: str, image_sha: str, prompt: str) -> str:
        """Cache key for one request."""
        prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        return f"{provider}|{model}|{image_sha}|{prompt_sha}"

    def get(self, key: str) -> Estimate | None:
        """Cached answer or None."""
        return self._rows.get(key)

    def put(self, key: str, estimate: Estimate) -> None:
        """Store an answer in memory and on disk."""
        self._rows[key] = estimate
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps({"key": key, "estimate": estimate.model_dump()}) + "\n")


def estimate_photo(
    path: Path,
    provider: str,
    model: str,
    call: Estimator,
    cache: EstimateCache,
    context: str | None = None,
) -> Estimate:
    """Estimate one photo with a provider, using the cache when possible.

    Args:
        path: Photo file.
        provider: Provider name for the cache key (``claude``, ``openai``).
        model: Model id for the cache key.
        call: Provider function that takes (jpeg_base64, prompt).
        cache: Answer cache.
        context: Optional extra knowledge for the prompt.

    Returns:
        The estimate.
    """
    prompt = build_prompt(context)
    image_b64, sha = encode_image(path)
    key = EstimateCache.key(provider, model, sha, prompt)
    cached = cache.get(key)
    if cached is not None:
        return cached
    estimate = call(image_b64, prompt)
    cache.put(key, estimate)
    return estimate
