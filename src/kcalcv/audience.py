"""Audience round for the live demo: students ask their own chatbot, the app collects numbers.

Nobody needs an API key: each student pastes the benchmark prompt and their photo into their
own ChatGPT, Claude or Gemini and types the kcal answer into the demo. Only numbers are kept
(chatbot, its kcal, the CNN's kcal), never photos or names, and only in memory.
"""

import hashlib
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

CHATBOTS = ("ChatGPT", "Claude", "Gemini", "DeepSeek", "anderer")


@dataclass(frozen=True)
class Submission:
    """One audience photo: what the student's chatbot said and what the CNN said."""

    chatbot: str
    kcal_chatbot: float
    kcal_cnn: float


def photo_key(path: Path) -> str:
    """Content hash of a photo, so pressing the button twice counts once.

    Args:
        path: Uploaded photo.

    Returns:
        SHA-256 hex digest of the file bytes.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Board:
    """Thread-safe in-memory collection of audience submissions (Gradio runs callbacks in
    worker threads)."""

    def __init__(self) -> None:
        """Start with no submissions."""
        self._lock = threading.Lock()
        self._rows: dict[tuple[str, str], Submission] = {}

    def add(self, key: str, submission: Submission) -> None:
        """Store a submission; the same photo and chatbot again replaces the earlier one.

        Args:
            key: ``photo_key`` of the photo.
            submission: The numbers.

        Raises:
            ValueError: For an unknown chatbot or a non-positive kcal value.
        """
        if submission.chatbot not in CHATBOTS:
            raise ValueError(f"unknown chatbot {submission.chatbot!r}")
        if submission.kcal_chatbot <= 0:
            raise ValueError("chatbot kcal must be positive")
        with self._lock:
            self._rows[(key, submission.chatbot)] = submission

    def table(self) -> pd.DataFrame:
        """All submissions so far.

        Returns:
            Columns ``chatbot``, ``kcal_chatbot``, ``kcal_cnn`` (empty frame if none).
        """
        with self._lock:
            rows = [asdict(s) for s in self._rows.values()]
        return pd.DataFrame(rows, columns=["chatbot", "kcal_chatbot", "kcal_cnn"])

    def summary(self) -> str:
        """Markdown summary for the presenter's screen.

        Returns:
            Count and, per chatbot, the median chatbot estimate and the median CNN/chatbot ratio.
        """
        df = self.table()
        if df.empty:
            return "Noch keine Einsendungen."
        df["ratio"] = df["kcal_cnn"] / df["kcal_chatbot"]
        lines = [
            f"**{len(df)} Fotos.** Das CNN schätzt im Median "
            f"**{df['ratio'].median():.0%}** von dem, was die Chatbots sagen.",
            "",
            "| Chatbot | Fotos | Median Chatbot | Median CNN | CNN / Chatbot |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, g in df.groupby("chatbot"):
            lines.append(
                f"| {name} | {len(g)} | {g['kcal_chatbot'].median():.0f} kcal "
                f"| {g['kcal_cnn'].median():.0f} kcal | {g['ratio'].median():.0%} |"
            )
        return "\n".join(lines)
