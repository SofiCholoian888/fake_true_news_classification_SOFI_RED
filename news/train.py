"""Сравнение на фиксированных выборках проекта."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, roc_auc_score)

from news.models import (BATCH, TextCNN, bert_inputs, cnn_inputs, logistic, logits,
                         normalize, probabilities, rubert, vocabulary)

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
    best = -1
    for c in (0.5, 2, 8):
        model = logistic(c).fit(train.input, train.label)
        f1 = validate("TF-IDF + LR", f"C={c}", val.label,
                      model.predict_proba(val.input)[:, 1], history)
        if f1 > best:
            best, selected = f1, model
    return selected


def fit_neural(name, model, x, y, x_val, y_val, history, lr, epochs):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    print(name, device, "обучаемых параметров", sum(p.numel() for p in params.values()))
    optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.01)
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(y)).split(BATCH):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(logits(model, x, idx), y[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            optimizer.step()
        f1 = validate(name, f"epoch={epoch}", y_val, probabilities(model, x_val), history)
        if f1 > best:
            best = f1
            state = {k: p.detach().cpu().clone() for k, p in params.items()}
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(state[k])
    return model.eval()


def fit_cnn(train, val, history):
    torch.manual_seed(SEED)
    vocab = vocabulary(train.input)
    model = fit_neural("TextCNN", TextCNN(len(vocab) + 2), cnn_inputs(train.input, vocab),
                       torch.tensor(train.label.values), cnn_inputs(val.input, vocab),
                       val.label, history, lr=0.003, epochs=8)
    return vocab, model


def fit_bert(train, val, history):
    torch.manual_seed(SEED)
    tokenizer, model = rubert()
    model = fit_neural("RuBERT-tiny2", model, bert_inputs(train.input, tokenizer),
                       torch.tensor(train.label.values), bert_inputs(val.input, tokenizer),
                       val.label, history, lr=5e-5, epochs=5)
    return tokenizer, model


def select(history, linear, cnn, bert, dest=Path("results")):
    dest.mkdir(exist_ok=True)
    table = pd.DataFrame(history)
    table.to_csv(dest / "validation.csv", index=False)
    winners = table.loc[table.groupby("model", sort=False).macro_f1.idxmax()]
    print(winners.to_string(index=False))
    winner = winners.loc[winners.macro_f1.idxmax(), "model"]
    print("Выбор для бота по val —", winner)
    if winner == "TF-IDF + LR":
        joblib.dump(linear, dest / "linear.joblib", compress=3)
    else:
        if winner == "TextCNN":
            (dest / "vocab.json").write_text(json.dumps(cnn[0], ensure_ascii=False))
            model = cnn[1]
        else:
            model = bert[1]
        save_file({k: p.detach().cpu() for k, p in model.named_parameters()
                   if p.requires_grad}, dest / "weights.safetensors")
    (dest / "selected.json").write_text(json.dumps({"model": winner}))
    return winner


def evaluate(test, linear, cnn, bert, dest=Path("results")):
    y = test.label
    predictions = test[["parent_id", "text", "label"]].copy()
    rows, matrices = [], {}
    for name, scores in {
        "TF-IDF + LR": linear.predict_proba(test.input)[:, 1],
        "TextCNN": probabilities(cnn[1], cnn_inputs(test.input, cnn[0])),
        "RuBERT-tiny2": probabilities(bert[1], bert_inputs(test.input, bert[0])),
    }.items():
        pred = (scores >= 0.5).astype(int)
        predictions[name] = scores
        matrices[name] = confusion_matrix(y, pred, labels=[0, 1])
        rows.append([name, accuracy_score(y, pred), f1_score(y, pred, average="macro"),
                     f1_score(y, pred, average="weighted"), average_precision_score(y, scores),
                     roc_auc_score(y, scores)])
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
