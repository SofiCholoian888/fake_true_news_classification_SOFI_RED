"""Двунаправленные RNN с обучаемым вниманием к подсловам."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class AttentiveRNN(nn.Module):
    def __init__(self, embeddings, kind):
        super().__init__()
        self.lookup = embeddings.requires_grad_(False)
        width = embeddings.embedding_dim
        cell = {"BiGRU": nn.GRU, "BiLSTM": nn.LSTM}[kind]
        self.head = nn.ModuleDict({
            "input": nn.Sequential(nn.LayerNorm(width), nn.Dropout(.2)),
            "rnn": cell(width, 96, batch_first=True, bidirectional=True),
            "attention": nn.Linear(192, 1),
            "out": nn.Sequential(nn.LayerNorm(384), nn.Dropout(.35), nn.Linear(384, 2)),
        })

    def forward(self, input_ids, attention_mask, **kwargs):
        x = self.head.input(self.lookup(input_ids))
        lengths = attention_mask.sum(1).cpu()
        seq = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed, _ = self.head.rnn(seq)
        h, _ = pad_packed_sequence(packed, batch_first=True, total_length=x.size(1))
        pad = ~attention_mask.bool().unsqueeze(-1)
        w = self.head.attention(h).masked_fill(pad, -torch.inf).softmax(1)
        pooled = torch.cat([(h * w).sum(1), h.masked_fill(pad, -torch.inf).amax(1)], dim=1)
        return self.head.out(pooled)
