"""Подбор гиперпараметров и эпохи только по val."""
import math

import torch
from torch.nn import functional as F

from news.models import BATCH, bert_inputs, logits, probabilities
from news.train import SEED, validate


def train_head(name, model, tokenizer, train, val, history, epochs, peak_lr):
    from transformers import get_cosine_schedule_with_warmup

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    x = bert_inputs(train.input, tokenizer)
    v = bert_inputs(val.input, tokenizer)
    y = torch.tensor(train.label.values, device=device)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    groups = []
    for prefix, rate in [("encoder.", peak_lr), ("head.", 5e-4 if hasattr(model, "encoder") else peak_lr)]:
        group = [p for k, p in params.items() if k.startswith(prefix)]
        if group:
            groups.append({"params": group, "lr": rate})
    assert sum(len(g["params"]) for g in groups) == len(params)
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    steps = math.ceil(len(y) / BATCH) * epochs
    schedule = get_cosine_schedule_with_warmup(optimizer, round(.1 * steps), steps)
    print(name, device, sum(p.numel() for p in params.values()), "обучаемых параметров")
    best = -1
    lengths = x["attention_mask"].sum(1)
    for epoch in range(1, epochs + 1):
        model.train()
        # Случайные группы близких длин сокращают затраты на padding.
        order = (lengths + torch.rand(len(y)) * 5).argsort()
        batches = order.split(BATCH)
        for i in torch.randperm(len(batches)):
            idx = batches[i]
            optimizer.zero_grad(set_to_none=True)
            out = logits(model, x, idx)
            loss = F.cross_entropy(out, y[idx], label_smoothing=.04)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.)
            optimizer.step()
            schedule.step()
        f1 = validate(name, f"epoch={epoch}", val.label, probabilities(model, v), history)
        if f1 > best:
            best = f1
            state = {k: p.detach().cpu().clone() for k, p in params.items()}
    with torch.no_grad():
        for key, p in params.items():
            p.copy_(state[key])
    return model.eval()
