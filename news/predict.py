"""Одинаковая агрегация на валидации, тесте и сервере."""
import json
from pathlib import Path

import joblib
import numpy as np
from safetensors.torch import load_file, save_file
import torch

from news.deep import MeanBert, SubwordCNN, backbone
from news.models import bert_inputs, probabilities

LR, CNN, BERT = "TF-IDF + LR", "SubwordCNN", "RuBERT + mean"
KERNEL = "RuBERT-base RBF"
FILES = {CNN: "cnn.safetensors", BERT: "bert.safetensors"}
WEIGHTED = "SVM 75% + v2 25%"
MIXES = {"SVM 50% + v2 50%": .5, WEIGHTED: .75}


def mix_scores(svm, v2, weight):
    return weight * svm + (1 - weight) * v2


BLENDS = {
    "LR + CNN": [LR, CNN],
    "LR + RuBERT": [LR, BERT],
    "CNN + RuBERT": [CNN, BERT],
    "LR + CNN + RuBERT": [LR, CNN, BERT],
    **{name: {KERNEL: w, LR: (1-w)/3, CNN: (1-w)/3, BERT: (1-w)/3}
       for name, w in MIXES.items()},
}


def export_head(model, file):
    save_file({k: p.detach().cpu() for k, p in model.named_parameters()
               if p.requires_grad}, file)


def restore_head(model, file):
    weights = load_file(file)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if params.keys() != weights.keys():
        raise ValueError(f"Неполный набор параметров {file}")
    with torch.no_grad():
        for key, param in params.items():
            param.copy_(weights[key])
    return model.eval()


def load_models(path, members):
    models = {}
    if LR in members:
        models[LR] = joblib.load(path / "linear.joblib")
    if CNN in members or BERT in members:
        tokenizer, encoder = backbone()
        if CNN in members:
            cnn = SubwordCNN(encoder.get_input_embeddings())
            models[CNN] = (tokenizer, restore_head(cnn, path / FILES[CNN]))
        if BERT in members:
            models[BERT] = (tokenizer, restore_head(MeanBert(encoder), path / FILES[BERT]))
    if KERNEL in members:
        from news.kernel import KernelPredictor

        models[KERNEL] = KernelPredictor(path / "rubert_svm.npz")
    return models


def component_scores(models, texts):
    scores = {}
    for name, predictor in models.items():
        if name == KERNEL:
            scores[name] = predictor(texts)
        elif name == LR:
            scores[name] = predictor.predict_proba(texts)[:, 1]
        else:
            tokenizer, model = predictor
            scores[name] = probabilities(model, bert_inputs(texts, tokenizer))
    return scores


def combine(scores, members):
    values = np.asarray([scores[m] for m in members], dtype=np.float64)
    weights = list(members.values()) if isinstance(members, dict) else None
    return np.average(values, axis=0, weights=weights)


def load_predictor(path=Path("results")):
    name = json.loads((path / "selected.json").read_text())["model"]
    members = BLENDS.get(name, [name])
    if not set(members) <= {LR, CNN, BERT, KERNEL}:
        raise ValueError("Неизвестная модель")
    models = load_models(path, members)
    return name, lambda texts: combine(component_scores(models, texts), members)
