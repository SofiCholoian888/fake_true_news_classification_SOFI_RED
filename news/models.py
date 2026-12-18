"""Модели и преобразования текста для обучения и сервера."""
import os
import re
from collections import Counter

import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

BERT_ID = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
BATCH = 64
NAMES = ["Реальная новость", "Фейковая новость"]


def normalize(text):
    return " ".join(re.findall(r"\w+", text.lower().replace("ё", "е")))


def logistic(c):
    return make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                            min_df=2, sublinear_tf=True),
        ),
        LogisticRegression(C=c, max_iter=500, solver="liblinear", random_state=58),
    )


def vocabulary(texts):
    counts = Counter(w for text in texts for w in text.split())
    return {w: i for i, w in enumerate((w for w in counts if counts[w] >= 2), 2)}


def cnn_inputs(texts, vocab):
    ids = [[vocab.get(w, 1) for w in text.split()[:32]] for text in texts]
    return {"tokens": torch.tensor([row + [0] * (32 - len(row)) for row in ids])}


class TextCNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 64, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(64, 48, k) for k in (2, 3, 4))
        self.output = nn.Sequential(nn.Dropout(0.35), nn.Linear(144, 2))

    def forward(self, tokens):
        x = self.embedding(tokens).transpose(1, 2)
        return self.output(torch.cat([conv(x).relu().amax(2) for conv in self.filters], 1))


def rubert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = os.environ.get("RUBERT_PATH", BERT_ID)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, revision=REVISION, num_labels=2, use_safetensors=True,
    )
    model.bert.embeddings.requires_grad_(False)
    return tokenizer, model


def bert_inputs(texts, tokenizer):
    return tokenizer(list(texts), truncation=True, max_length=48,
                     padding=True, return_tensors="pt")


def logits(model, inputs, indices):
    batch = {k: v[indices].to(next(model.parameters()).device) for k, v in inputs.items()}
    if "attention_mask" in batch:
        width = int(batch["attention_mask"].sum(1).max())
        batch = {k: v[:, :width] for k, v in batch.items()}
    output = model(**batch)
    return output if isinstance(output, torch.Tensor) else output.logits


@torch.inference_mode()
def probabilities(model, inputs):
    model.eval()
    indices = torch.arange(len(next(iter(inputs.values()))))
    return torch.cat([logits(model, inputs, i).softmax(1)[:, 1]
                      for i in indices.split(BATCH)]).cpu().numpy()
