"""Полный повтор обучения вне Colab. Запуск из корня: python -m news.experiment."""
from pathlib import Path

import joblib
import torch

from news.deep import MeanBert, SubwordCNN, backbone
from news.optimize import train_head
from news.predict import BERT, CNN, FILES, KERNEL, LR, export_head, load_models
from news.train import SEED, evaluate, fit_linear, read_data, select


def fit_cnn(train, val, history, dest):
    torch.manual_seed(SEED)
    tokenizer, encoder = backbone()
    model = SubwordCNN(encoder.get_input_embeddings())
    model = train_head(CNN, model, tokenizer, train, val, history, 10, 2e-3)
    export_head(model, dest / FILES[CNN])


def fit_bert(train, val, history, dest):
    torch.manual_seed(SEED)
    tokenizer, encoder = backbone()
    model = train_head(BERT, MeanBert(encoder), tokenizer, train, val, history, 8, 1e-4)
    export_head(model, dest / FILES[BERT])


def fit_large(train, dest):
    from news.contextual import encode, load_encoder
    from news.kernel import fit_kernel

    pair = load_encoder("RuBERT-base")
    if torch.cuda.is_available():
        pair[1].cuda()
    features, _ = encode(pair, train.input, verbose=True)
    fit_kernel(features, train, dest)


def run(dest=Path("scratch_run")):
    dest.mkdir(exist_ok=True)
    train, val, test = read_data()
    history = []
    joblib.dump(fit_linear(train, val, history), dest / "linear.joblib", compress=3)
    torch.set_num_threads(1)
    fit_cnn(train, val, history, dest)
    torch.set_num_threads(2)
    fit_bert(train, val, history, dest)
    fit_large(train, dest)
    models = load_models(dest, [LR, CNN, BERT, KERNEL])
    winner = select(models, val, history, dest)
    evaluate(models, test, winner, dest)


if __name__ == "__main__":
    run()
