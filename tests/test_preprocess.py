from psx_fintext_lab.preprocess import strip_boilerplate


def test_removes_letter_phrases():
    text = "The General Manager | Pakistan Stock Exchange Limited | Dear Sir, profit increased"
    out = strip_boilerplate(text).lower()
    assert "general manager" not in out
    assert "dear sir" not in out
    assert "profit increased" in out


def test_keeps_normal_text():
    assert strip_boilerplate("  Net   loss  of Rs 5m ") == "Net loss of Rs 5m"
