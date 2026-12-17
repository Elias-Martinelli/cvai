from pathlib import Path

import pytest

from kcalcv.audience import Board, Submission, photo_key


def test_board_counts_same_photo_and_chatbot_once() -> None:
    board = Board()
    board.add("a", Submission("ChatGPT", 600, 200))
    board.add("a", Submission("ChatGPT", 650, 200))
    board.add("a", Submission("Claude", 500, 200))
    df = board.table()
    assert len(df) == 2
    assert df.loc[df["chatbot"] == "ChatGPT", "kcal_chatbot"].item() == 650


def test_board_rejects_bad_input() -> None:
    board = Board()
    with pytest.raises(ValueError):
        board.add("a", Submission("Siri", 600, 200))
    with pytest.raises(ValueError):
        board.add("a", Submission("Claude", 0, 200))


def test_summary_reports_cnn_to_chatbot_ratio() -> None:
    board = Board()
    assert board.summary() == "Noch keine Einsendungen."
    board.add("a", Submission("Claude", 400, 100))
    board.add("b", Submission("Claude", 800, 400))
    text = board.summary()
    assert "**2 Fotos.**" in text
    assert "38%" in text  # median of 25 % and 50 %


def test_photo_key_depends_on_content(tmp_path: Path) -> None:
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    assert photo_key(a) == photo_key(b)
    b.write_bytes(b"y")
    assert photo_key(a) != photo_key(b)
