"""Сравнение на фиксированных выборках проекта."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.pipeline import make_pipeline, make_union

from news.models import normalize
from news.predict import BLENDS, KERNEL, LR, combine, component_scores

SEED = 58


def read_data():
    parts = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(f"data/{split}.csv")
        assert set(df.label) == {0, 1} and df.text.notna().all()
        df["input"] = df.text.map(normalize)
        assert df.input.str.len().min() > 0
        parts[split] = df
    all_rows = pd.concat(parts, names=["part", "row"]).reset_index()
    for key in ("parent_id", "cluster_id", "text", "canonical", "input"):
        assert all_rows[key].notna().all()
        assert all_rows.groupby(key).part.nunique().max() == 1, key
    assert all_rows.parent_id.is_unique
    print(pd.crosstab(all_rows.part, all_rows.label, margins=True)
          .rename(columns={0: "Real", 1: "Fake"}).loc[["train", "val", "test", "All"]])
    return parts["train"], parts["val"], parts["test"]


def validate(name, setting, y, scores, history):
    f1 = f1_score(y, scores >= 0.5, average="macro")
    history.append(dict(model=name, setting=setting, macro_f1=f1))
    print(f"{name:12} {setting:12} val macro-F1 = {f1:.5f}", flush=True)
    return f1


def fit_linear(train, val, history):
    vectorizers = {
        "W": TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        "C": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        "X": TfidfVectorizer(analyzer="char", ngram_range=(2, 6), min_df=2, sublinear_tf=True),
    }
    # Каждая ветвь обучается один раз, независимо от количества комбинаций.
    features = {key: (v.fit_transform(train.input), v.transform(val.input))
                for key, v in vectorizers.items()}
    best = -1
    for keys in ("WX", "WCX", "X", "WC"):
        x, v = (hstack(rows).tocsr() for rows in zip(*(features[k] for k in keys)))
        for c in (2, 8, 32):
            lr = LogisticRegression(C=c, solver="liblinear", random_state=SEED, max_iter=500)
            lr.fit(x, train.label)
            score = validate(LR, f"{keys} C={c}", val.label, lr.predict_proba(v)[:, 1], history)
            if score > best:
                best = score
                selected = make_pipeline(make_union(*(vectorizers[k] for k in keys)), lr)
    return selected


def select(models, val, history, dest):
    scores = component_scores(models, val.input)
    if KERNEL in scores:
        validate(KERNEL, "CV train", val.label, scores[KERNEL], history)
    for name, members in BLENDS.items():
        if set(members) <= scores.keys():
            setting = "weighted" if isinstance(members, dict) else "equal"
            validate(name, setting, val.label, combine(scores, members), history)
    table = pd.DataFrame(history)
    table.to_csv(dest / "validation.csv", index=False)
    winners = table.loc[table.groupby("model", sort=False).macro_f1.idxmax()]
    print(winners.to_string(index=False))
    winner = winners.loc[winners.macro_f1.idxmax(), "model"]
    print("Выбор для бота по val —", winner)
    (dest / "selected.json").write_text(json.dumps({"model": winner}))
    return winner


def evaluate(models, test, winner, dest):
    y = test.label
    predictions = test[["parent_id", "text", "label"]].copy()
    rows, matrices = [], {}
    scores = component_scores(models, test.input)
    if KERNEL in scores:
        previous = "LR + CNN + RuBERT"
        scores[previous] = combine(scores, BLENDS[previous])
    if winner in BLENDS:
        scores[winner] = combine(scores, BLENDS[winner])
    for name, score in scores.items():
        pred = (score >= .5).astype(int)
        predictions[name] = score
        matrix = confusion_matrix(y, pred, labels=[0, 1])
        matrices[name] = matrix
        rows.append([name, accuracy_score(y, pred), f1_score(y, pred, average="macro"),
                     f1_score(y, pred, average="weighted"), average_precision_score(y, score),
                     roc_auc_score(y, score)])
    table = pd.DataFrame(rows, columns=["model", "accuracy", "macro-F1", "weighted-F1",
                                        "PR-AUC (AP)", "ROC-AUC"])
    table.to_csv(dest / "test_metrics.csv", index=False)
    predictions.to_csv(dest / "test_predictions.csv", index=False)
    print(table.round(5).to_string(index=False))
    for name, matrix in matrices.items():
        print("\n", name)
        print(pd.DataFrame(matrix, index=["Факт Real", "Факт Fake"],
                           columns=["Прогноз Real", "Прогноз Fake"]))
    return predictions, matrices
