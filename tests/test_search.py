import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from news.benchmark import BASE, datasets, leaderboard
from news.predict import WEIGHTED
from news.recurrent import AttentiveRNN

SEARCH = Path("results/search")


def test_selection_and_validation_boundaries():
    _, val, pilot = datasets()
    scores = pd.read_csv(SEARCH / "scores.csv")
    ids = pd.concat([val.parent_id, pilot.parent_id], ignore_index=True)
    np.testing.assert_array_equal(scores.parent_id, ids)
    assert scores.loc[scores.subset == "pilot", "clip"].tolist() == pilot.id.tolist()
    inputs = {k: scores[k].values for k in scores.columns[4:]}
    assert len(inputs) == 26 and BASE in inputs
    assert all(np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1 for s in inputs.values())
    result = leaderboard(inputs, val, pilot).reset_index(drop=True)
    recorded = pd.read_csv(SEARCH / "leaderboard.csv")
    pd.testing.assert_frame_equal(result, recorded)
    assert len(result) == 53 and result.model.is_unique
    assert result.iloc[0].model == json.loads(Path("results/selected.json").read_text())["model"]
    assert result.iloc[0].model == WEIGHTED


def test_kernel_grid_and_export():
    folds = pd.read_csv(SEARCH / "kernel_cv.csv")
    assert len(folds) == 36
    assert folds.groupby(["C", "gamma_factor"]).fold.nunique().eq(4).all()
    _, factor = folds.groupby(["C", "gamma_factor"]).macro_f1.mean().idxmax()
    with np.load("results/rubert_svm.npz", allow_pickle=False) as data:
        assert data["support"].shape == (data["dual"].size, 3 * 768)
        assert np.isclose(data["gamma"], factor / (3 * 768))
        assert np.all(data["scale"] > 0)


@pytest.mark.parametrize("kind", ["BiGRU", "BiLSTM"])
def test_recurrent_padding(kind):
    torch.manual_seed(58)
    net = AttentiveRNN(torch.nn.Embedding(25, 16), kind).eval()
    ids = torch.tensor([[2, 4, 8, 0, 0]])
    with torch.inference_mode():
        short = net(ids[:, :3], ids[:, :3].ne(0))
        padded = net(ids, ids.ne(0))
    torch.testing.assert_close(short, padded)
