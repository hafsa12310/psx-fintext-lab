from psx_fintext_lab.metrics import evaluate


def test_perfect_predictions():
    y = ["positive", "neutral", "negative"]
    m = evaluate(y, y)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0


def test_always_neutral_has_low_macro_f1():
    y_true = ["neutral"] * 8 + ["positive", "negative"]
    m = evaluate(y_true, ["neutral"] * 10)
    assert m["accuracy"] == 0.8
    assert m["macro_f1"] < 0.35
