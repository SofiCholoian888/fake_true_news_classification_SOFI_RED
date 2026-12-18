"""Две головы с общим предобученным словарём RuBERT-tiny2."""
import os

import torch
from torch import nn

from news.models import BERT_ID, REVISION


def backbone():
    from transformers import AutoModel, AutoTokenizer

    source = os.environ.get("RUBERT_PATH", BERT_ID)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    encoder = AutoModel.from_pretrained(source, revision=REVISION,
                                        add_pooling_layer=False, use_safetensors=True)
    encoder.embeddings.requires_grad_(False)
    return tokenizer, encoder


class MeanBert(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        size = encoder.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(2 * size), nn.Dropout(.2), nn.Linear(2 * size, 2))

    def forward(self, input_ids, attention_mask, **kwargs):
        states = self.encoder(input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        mean = (states * mask).sum(1) / mask.sum(1)
        return self.head(torch.cat([states[:, 0], mean], dim=1))


class SubwordCNN(nn.Module):
    """Свёртки над замороженными векторами токенов, без блоков внимания."""
    def __init__(self, word_embeddings):
        super().__init__()
        self.lookup = word_embeddings.requires_grad_(False)
        self.head = ConvHead(word_embeddings.embedding_dim)

    def forward(self, input_ids, attention_mask, **kwargs):
        return self.head(self.lookup(input_ids), attention_mask)


class ConvHead(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.filters = nn.ModuleList(nn.Conv1d(size, 80, k, padding=k // 2)
                                     for k in (1, 3, 5))
        self.output = nn.Sequential(nn.LayerNorm(480), nn.Dropout(.35), nn.Linear(480, 2))

    def forward(self, vectors, attention_mask):
        mask = attention_mask[:, None, :].bool()
        x = self.norm(vectors).transpose(1, 2).masked_fill(~mask, 0)
        features = []
        for conv in self.filters:
            h = nn.functional.gelu(conv(x))
            features.append(h.masked_fill(~mask, -torch.inf).amax(2))
            features.append(h.masked_fill(~mask, 0).sum(2) / mask.sum(2))
        return self.output(torch.cat(features, dim=1))
