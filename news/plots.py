"""Статические диаграммы для GitHub и Colab."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay)

from news.predict import BERT, CNN

BLUE, RED = "#166881", "#bd482d"


def learning(history):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    for ax, name in zip(axes, [CNN, BERT]):
        data = history[history.model == name]
        epoch = data.setting.str.split("=").str[-1].astype(int)
        best = data.macro_f1.idxmax()
        ax.plot(epoch, data.macro_f1, "o-", color=BLUE)
        ax.scatter(epoch[best], data.macro_f1[best], s=90, c=RED, zorder=3,
                   label=f"Эпоха {epoch[best]}  ·  {data.macro_f1[best]:.4f}")
        ax.set(title=name, xlabel="Эпоха", ylabel="Macro-F1 на val", xticks=epoch)
        ax.legend(loc="lower right")
    return fig


def matrices_figure(predictions):
    names = predictions.columns[3:]
    fig, axes = plt.subplots((len(names)+2)//3, 3, figsize=(12, 6.8),
                             layout="constrained", squeeze=False)
    for ax, name in zip(axes.flat, names):
        ConfusionMatrixDisplay.from_predictions(
            predictions.label, (predictions[name] >= .5).astype(int),
            display_labels=["Real", "Fake"], cmap="Blues", ax=ax, colorbar=False,
            values_format="d", im_kw={"vmin": 0, "vmax": predictions.label.value_counts().max()})
        ax.grid(False)
        ax.set(title=name, xlabel="Прогноз", ylabel="Разметка")
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    return fig


def curves(predictions):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for name in predictions.columns[3:]:
        for ax, cls in zip(axes, [RocCurveDisplay, PrecisionRecallDisplay]):
            cls.from_predictions(predictions.label, predictions[name], name=name, ax=ax,
                                 pos_label=1)
    axes[0].plot([0, 1], [0, 1], "--", c="grey")
    axes[1].axhline(predictions.label.mean(), ls="--", c="grey")
    for ax, title in zip(axes, ["ROC", "Precision–Recall"]):
        ax.set_title(title + "  ·  Fake = 1")
        ax.legend(fontsize=8, loc="lower left" if ax == axes[1] else "lower right")
    return fig


def intervals(pairs, winner):
    data = pairs[(pairs.A == winner) | (pairs.B == winner)].copy()
    reverse = data.B == winner
    data.loc[reverse, ["low", "high", "A−B"]] = -data.loc[reverse, ["high", "low", "A−B"]].values
    data["other"] = np.where(reverse, data.A, data.B)
    data = data.sort_values("A−B")
    fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    ax.axvline(0, c="grey", ls="--")
    for i, row in enumerate(data.to_dict("records")):
        color = BLUE if row["p_Holm"] < .05 else "#777777"
        ax.plot([row["low"], row["high"]], [i, i], lw=2, color=color)
        ax.scatter(row["A−B"], i, color=color, s=55, zorder=3)
    ax.set(yticks=range(len(data)), yticklabels=data.other,
           title="Разница macro-F1 на test и парные 95% интервалы",
           xlabel="Модель бота минус модель слева   ·   синий при p Холма < 0,05")
    return fig
