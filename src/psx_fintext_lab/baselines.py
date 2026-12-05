from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from psx_fintext_lab.data.common import INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR, ROOT
from psx_fintext_lab.metrics import evaluate, plot_confusion
from psx_fintext_lab.preprocess import strip_boilerplate

CONFIG = ROOT / "configs" / "baselines.yaml"
MODELS_DIR = ROOT / "models"
SPLITS = ["train", "val", "test"]
FENCE = "~~~"

# (name, features, model, class_weight)
EXPERIMENTS = [
    ("majority", "none", "majority", None),
    ("tfidf_nb", "raw", "nb", None),
    ("tfidf_logreg", "raw", "logreg", None),
    ("tfidf_logreg_bal", "raw", "logreg", "balanced"),
    ("tfidf_svm_bal", "raw", "svm", "balanced"),
    ("tfidf_logreg_bal_clean", "clean", "logreg", "balanced"),
    ("tfidf_svm_bal_clean", "clean", "svm", "balanced"),
    ("minilm_logreg_bal", "embed", "logreg", "balanced"),
]


def load_data() -> dict[str, pd.DataFrame]:
    return {s: pd.read_parquet(PROCESSED_DIR / f"{s}.parquet") for s in SPLITS}


def get_features(kind: str, split: str, df: pd.DataFrame, text_col: str):
    if kind == "none":
        return np.zeros((len(df), 1))
    if kind == "raw":
        return df[text_col].astype(str).tolist()
    if kind == "clean":
        return [strip_boilerplate(t) for t in df[text_col]]
    if kind == "embed":
        X = np.load(PROCESSED_DIR / f"embeddings_{split}.npy")
        assert len(X) == len(df), f"{split}: embeddings and rows don't match"
        return X
    raise ValueError(kind)


def param_grid(model: str, cfg: dict) -> list:
    if model in ("logreg", "svm"):
        return cfg["C_values"]
    if model == "nb":
        return cfg["alpha_values"]
    return [None]


def build_model(model: str, param, class_weight, use_tfidf: bool, cfg: dict):
    if model == "majority":
        return DummyClassifier(strategy="most_frequent")
    if model == "nb":
        clf = ComplementNB(alpha=param)
    elif model == "logreg":
        clf = LogisticRegression(C=param, class_weight=class_weight, max_iter=3000)
    elif model == "svm":
        clf = LinearSVC(C=param, class_weight=class_weight, random_state=cfg["seed"])
    else:
        raise ValueError(model)
    if not use_tfidf:
        return clf
    t = cfg["tfidf"]
    tfidf = TfidfVectorizer(
        ngram_range=(1, t["ngram_max"]),
        min_df=t["min_df"],
        max_features=t["max_features"],
        sublinear_tf=True,
        strip_accents="unicode",
    )
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def run_experiment(exp, data, cfg) -> dict:
    name, feats, model_kind, class_weight = exp
    X = {s: get_features(feats, s, data[s], cfg["text_col"]) for s in SPLITS}
    y = {s: data[s][cfg["label_col"]].to_numpy() for s in SPLITS}
    use_tfidf = feats in ("raw", "clean")

    best = None
    for param in param_grid(model_kind, cfg):
        model = build_model(model_kind, param, class_weight, use_tfidf, cfg)
        model.fit(X["train"], y["train"])
        val_f1 = evaluate(y["val"], model.predict(X["val"]))["macro_f1"]
        print(f"  {name:<24} param={param!s:<5} val macro F1={val_f1:.3f}")
        if best is None or val_f1 > best["val_macro_f1"]:
            best = {"val_macro_f1": val_f1, "param": param, "model": model}

    test_pred = best["model"].predict(X["test"])
    test = evaluate(y["test"], test_pred)
    return {
        "row": {
            "experiment": name,
            "param": best["param"],
            "val_macro_f1": best["val_macro_f1"],
            **{f"test_{k}": v for k, v in test.items()},
        },
        "model": best["model"],
        "test_pred": test_pred,
    }


def top_features(model, n: int = 15) -> str:
    """Words with the largest weights per class (only for TF-IDF linear models)."""
    if not isinstance(model, Pipeline) or not hasattr(model.named_steps["clf"], "coef_"):
        return "(not available for this model)"
    vocab = model.named_steps["tfidf"].get_feature_names_out()
    clf = model.named_steps["clf"]
    lines = []
    for i, label in enumerate(clf.classes_):
        idx = np.argsort(clf.coef_[i])[-n:][::-1]
        lines.append(f"{label:>8}: " + ", ".join(vocab[idx]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train classical ML baselines.")
    parser.add_argument("--only", nargs="*", help="run only these experiment names")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    data = load_data()
    print({s: len(df) for s, df in data.items()})

    experiments = [e for e in EXPERIMENTS if not args.only or e[0] in args.only]
    results = {}
    for exp in experiments:
        print(f"\n== {exp[0]}")
        results[exp[0]] = run_experiment(exp, data, cfg)

    table = pd.DataFrame([r["row"] for r in results.values()])
    table = table.sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "baselines.csv", index=False)

    # Best model is chosen by VALIDATION score, never by test.
    best_name = table.loc[0, "experiment"]
    best = results[best_name]
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best["model"], MODELS_DIR / "baseline_best.joblib")

    test_df = data["test"]
    y_test = test_df[cfg["label_col"]].to_numpy()
    plot_confusion(
        y_test,
        best["test_pred"],
        f"{best_name} (test)",
        REPORTS_DIR / "figures" / "confusion_baseline_best.png",
    )

    errors = test_df.assign(pred=best["test_pred"])
    errors = errors[errors[cfg["label_col"]] != errors["pred"]]
    keep = ["id", cfg["label_col"], "pred", "title", cfg["text_col"]]
    errors[[c for c in keep if c in errors.columns]].to_csv(
        INTERIM_DIR / "baseline_errors.csv", index=False
    )

    shown = table.drop(columns=["param"]).round(3).to_string(index=False)
    report = "\n".join(
        [
            "# Phase 3: classical baselines",
            "",
            f"Train {len(data['train'])} | val {len(data['val'])} | test {len(data['test'])} "
            "(test = human gold labels).",
            "Settings chosen on val; test reported once per experiment.",
            "",
            f"Best by val macro F1: **{best_name}** "
            f"(test macro F1 **{table.loc[0, 'test_macro_f1']:.3f}**)",
            "",
            "## Results (sorted by val macro F1)",
            "",
            FENCE,
            shown,
            FENCE,
            "",
            "## Most important words (best model)",
            "",
            FENCE,
            top_features(best["model"]),
            FENCE,
            "",
            f"Misclassified test items: {len(errors)} of {len(test_df)}",
            "",
            "![Confusion matrix](figures/confusion_baseline_best.png)",
            "",
        ]
    )
    (REPORTS_DIR / "baselines.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
