"""Модели и преобразования текста для обучения и сервера."""
import re

import torch

BERT_ID = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
BATCH = 64
NAMES = ["Реальная новость", "Фейковая новость"]


def normalize(text):
    return " ".join(re.findall(r"\w+", text.lower().replace("ё", "е")))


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
