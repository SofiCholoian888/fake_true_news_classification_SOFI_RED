"""Дополнительные эксперименты. Работают только с train и val, без доступа к test."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from news.deep import backbone
from news.models import bert_inputs, normalize, probabilities
from news.optimize import train_head
from news.predict import BERT, CNN, LR, KERNEL, MIXES, mix_scores, component_scores, export_head, load_models
from news.recurrent import AttentiveRNN
from news.train import SEED

BASE = "Ensemble v2"
RNN = ("BiGRU", "BiLSTM")


def datasets():
    train = pd.read_csv("data/train.csv")
    val = pd.read_csv("data/val.csv")
    pilot = pd.read_csv("data/asr_text.csv").query(
        "split == 'dev' and phase == 'pilot' and asr_name == 'vosk_ru'"
    ).copy()
    assert len(pilot) == 900 and pilot.parent_id.nunique() == 300
    assert set(pilot.parent_id) <= set(val.parent_id)
    assert (pilot.asr_status == "ok").all()
    assert np.array_equal(val.set_index("parent_id").loc[pilot.parent_id, "label"], pilot.label)
    for frame, field in ((train, "text"), (val, "text"), (pilot, "asr_text")):
        frame["input"] = frame[field].map(normalize)
    for field in ("input", "parent_id", "cluster_id"):
        assert not set(train[field]).intersection(val[field])
    return train, val, pilot


class Trial:
    def __init__(self, dest):
        self.dest = Path(dest)
        self.dest.mkdir(parents=True, exist_ok=True)
        self.train, self.val, self.pilot = datasets()
        self.inputs = pd.concat([self.val.input, self.pilot.input], ignore_index=True)

    def save(self, name, scores):
        scores = np.asarray(scores, dtype=float)
        assert scores.shape == (len(self.inputs),) and np.all((0 <= scores) & (scores <= 1))
        np.save(self.dest / f"{name}.npy", scores)
        print(name, "val", f1_score(self.val.label, scores[:len(self.val)] >= .5,
                                    average="macro"), flush=True)

    def current(self):
        models = load_models(Path("results"), [LR, CNN, BERT])
        components = component_scores(models, self.inputs)
        self.save(BASE, np.mean(list(components.values()), axis=0, dtype=np.float64))

    def recurrent(self):
        torch.set_num_threads(1)
        history = []
        for name in RNN:
            torch.manual_seed(SEED)
            tokenizer, encoder = backbone()
            model = AttentiveRNN(encoder.get_input_embeddings(), name)
            model = train_head(name, model, tokenizer, self.train, self.val, history, 9, .002)
            export_head(model, self.dest / f"{name}.safetensors")
            self.save(name, probabilities(model, bert_inputs(self.inputs, tokenizer)))
            pd.DataFrame(history).to_csv(self.dest / "epochs.csv", index=False)


def variants(scores):
    """Базовая сетка плюс два дополнительных веса для SVM."""
    yield BASE, scores[BASE]
    for tag, weight in MIXES.items():
        yield tag, mix_scores(scores[KERNEL], scores[BASE], weight)
    for name in sorted(set(scores) - {BASE}):
        yield name, scores[name]
        yield f"v2 + {name}", (3 * scores[BASE] + scores[name]) / 4


def leaderboard(scores, val, pilot):
    from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

    rows = []
    for name, estimate in variants(scores):
        text = estimate[:len(val)]
        voice = estimate[len(val):]
        assert len(voice) == len(pilot)
        rows.append({
            "model": name,
            "val_macro_f1": f1_score(val.label, text >= .5, average="macro"),
            "val_accuracy": accuracy_score(val.label, text >= .5),
            "val_weighted_f1": f1_score(val.label, text >= .5, average="weighted"),
            "val_ap_fake": average_precision_score(val.label, text),
            "val_roc_auc": roc_auc_score(val.label, text),
            "pilot_macro_f1": f1_score(pilot.label, voice >= .5, average="macro"),
        })
    return pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False, kind="stable")


def stability(scores, val):
    """Варьируем состав val для стадии выбора. Сами модели и эпохи фиксированы."""
    from sklearn.model_selection import StratifiedGroupKFold

    splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    values = {k: v[:len(val)] for k, v in variants(scores)}
    rows = []
    for i, (fit, check) in enumerate(splits.split(val, val.label, val.cluster_id), 1):
        def metric(name, idx):
            return f1_score(val.label.iloc[idx], values[name][idx] >= .5, average="macro")
        best = max(values, key=lambda k: metric(k, fit))
        rows.append(dict(fold=i, chosen=best, n=len(check),
                         baseline=metric(BASE, check), selected=metric(best, check)))
    return pd.DataFrame(rows)


def report(trial, output):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    scores = {path.stem: np.load(path) for path in sorted(trial.dest.glob("*.npy"))
              if not path.stem.endswith("_tokens")}
    assert len(scores) == 26 and BASE in scores
    pd.read_csv(trial.dest / "kernel_cv.csv").to_csv(output / "kernel_cv.csv", index=False)
    val, pilot = trial.val, trial.pilot
    ids = pd.concat([val[["parent_id", "label"]].assign(subset="val", clip=""),
                     pilot[["parent_id", "label"]].assign(subset="pilot", clip=pilot.id)],
                    ignore_index=True)
    pd.concat([ids, pd.DataFrame(scores)], axis=1).to_csv(output / "scores.csv", index=False)
    table = leaderboard(scores, val, pilot)
    table.to_csv(output / "leaderboard.csv", index=False)
    stability(scores, val).to_csv(output / "stability.csv", index=False)
    history = pd.concat([pd.read_csv(p) for p in sorted(trial.dest.glob("*epochs.csv"))])
    history.to_csv(output / "epochs.csv", index=False)
    print(table.head(10).round(5).to_string(index=False))
    return table


def run(folder):
    from news.classical import fasttext_word, lexical, trees, xgb
    from news.contextual import ENCODERS, attentive_head, extract, probes

    trial = Trial(folder / "cache")
    trial.current()
    trial.recurrent()
    lexical(trial)
    trees(trial)
    xgb(trial)
    fasttext_word(trial)
    for name in ENCODERS:
        torch.set_num_threads(2 if name == "RuBERT-base" else 1)
        extract(trial, name)
        torch.set_num_threads(1)
        probes(trial, name)
        attentive_head(trial, name)
    from news.kernel import search_kernel
    search_kernel(trial)
    report(trial, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("scratch_run/search"))
    run(parser.parse_args().out)
