"""Парное сравнение с предыдущим ботом и оценка на распознанном тексте."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from news.models import normalize


def paired_interval(test, baseline, current, repeats=3000):
    # Обе модели оцениваются на одних и тех же повторных выборках кластеров.
    groups, keys = pd.factorize(test.cluster_id)
    n = len(keys)
    y = test.label.to_numpy()
    counts = []
    for score in [baseline, current]:
        idx = 2 * y + (np.asarray(score) >= .5).astype(int)
        counts.append(np.bincount(4 * groups + idx, minlength=4 * n).reshape(n, 4))
    rng = np.random.default_rng(58)
    samples = rng.integers(0, n, size=(repeats, n), dtype=np.int32)

    def macro(matrix):
        tn, fp, fn, tp = matrix[samples].sum(axis=1).T
        return tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn)

    delta = macro(counts[1]) - macro(counts[0])
    return np.quantile(delta, [.025, .975])


def word_edits(reference, hypothesis):
    a, b = normalize(reference).split(), normalize(hypothesis).split()
    row = list(range(len(b) + 1))
    for i, word in enumerate(a, 1):
        previous, row = row, [i]
        for j, candidate in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1,
                           previous[j - 1] + (word != candidate)))
    return row[-1], len(a)


def speech_slices(val, test):
    for name in ("clean", "hard", "alt_delivery"):
        df = pd.read_csv(f"data/asr_{name}_test.csv")
        assert df.parent_id.equals(test.parent_id) and df.label.equals(test.label)
        assert set(df.asr_name) == {"whisper_small"}
        yield name, df
    subset = pd.read_csv("data/vosk_val.csv", keep_default_na=False)
    assert subset.parent_id.is_unique
    labels = val.set_index("parent_id").loc[subset.parent_id, "label"]
    assert np.array_equal(labels, subset.label)
    yield "Vosk val", subset


def speech_report(val, test, predict):
    previous = pd.read_csv("results/speech_baseline.csv")
    rows = []
    for name, df in speech_slices(val, test):
        before = previous[previous.condition == name]
        assert np.array_equal(before.parent_id, df.parent_id)
        assert df.text.str.strip().str.len().min() > 0
        scores = predict(df.text.map(normalize))
        old = f1_score(df.label, before.score >= .5, average="macro")
        new = f1_score(df.label, scores >= .5, average="macro")
        rows.append([name, len(df), old, new, new - old])
        if name == "Vosk val":
            edits, total = np.sum([word_edits(a, b) for a, b in zip(df.reference, df.text)], axis=0)
            print(f"Vosk · WER {edits / total:.1%} ({edits} правок / {total} слов)")
    return pd.DataFrame(rows, columns=["Срез", "N", "Прошлая LR", "Новый бот", "Разница"])


def pilot_report(val, predict):
    """Парная оценка WER и итоговой классификации на записях dev из W3."""
    df = pd.read_csv("data/asr_text.csv").query("phase == 'pilot' and split == 'dev'")
    assert set(df.parent_id) <= set(val.parent_id)
    assert df.parent_id.nunique() == 300
    assert (df.asr_status == "ok").all() and df.asr_text.notna().all()
    pairs = df.pivot(index="id", columns="asr_name", values="audio_sha256")
    assert len(pairs) == 900 and pairs.vosk_ru.equals(pairs.whisper_small)
    table = []
    for name, part in df.groupby("asr_name"):
        pred = predict(part.asr_text.map(normalize)) >= .5
        wer = part.word_errors.sum() / part.reference_words.sum()
        table.append([name, len(part), wer, f1_score(part.label, pred, average="macro")])
    return pd.DataFrame(table, columns=["ASR", "N", "WER", "macro-F1"])


def _macro(counts):
    tn, fp, fn, tp = counts.T
    result = np.zeros_like(tn, dtype=float)
    for correct in (tn, tp):
        denom = 2 * correct + fp + fn
        result += np.divide(correct, denom, out=np.zeros_like(result), where=denom != 0)
    return result


def permutation_p(left, right):
    """Точное распределение парных замен. Достаточно хранить сдвиги FP и FN."""
    a, b = left.sum(0), right.sum(0)
    mass = np.ones((1, 1))
    offset = np.zeros(2, dtype=int)
    for dx, dy in (right - left)[:, [1, 2]]:
        if not (dx or dy):
            continue
        # В каждой группе с вероятностью 1/2 меняем местами два набора прогнозов.
        rows, cols = mass.shape
        updated = np.zeros((rows + abs(dx), cols + abs(dy)))
        for x, y in ((max(dx, 0), max(dy, 0)), (max(-dx, 0), max(-dy, 0))):
            updated[x:x+rows, y:y+cols] += mass * .5
        offset += [min(dx, 0), min(dy, 0)]
        mass = updated
    x, y = np.indices(mass.shape).reshape(2, -1) + offset[:, None]
    shift = np.column_stack([-x, x, y, -y])
    diff = np.abs(_macro(b - shift) - _macro(a + shift))
    return min(1., mass.ravel()[diff >= abs(_macro(b) - _macro(a)) - 1e-12].sum())


def compare_models(test, scores, repeats=10000, seed=58):
    """Парные разности macro-F1. Перестановка меняет прогнозы местами для целой группы."""
    from itertools import combinations

    if not scores.parent_id.equals(test.parent_id) or not scores.label.equals(test.label):
        raise ValueError("Разные строки или порядок тестовых примеров")
    groups, keys = pd.factorize(test.cluster_id)
    n = len(keys)
    names = list(scores.drop(columns=["parent_id", "label", "text"]))
    matrices = []
    for name in names:
        if not scores[name].between(0, 1).all():
            raise ValueError(name)
        cell = 2 * test.label.to_numpy() + (scores[name].to_numpy() >= .5)
        matrices.append(np.bincount(4 * groups + cell, minlength=n * 4).reshape(n, 4))
    rng = np.random.default_rng(seed)
    point = [_macro(m.sum(0)) for m in matrices]
    boot = np.empty((len(names), repeats))
    for start in range(0, repeats, 250):
        draws = rng.integers(n, size=(min(250, repeats - start), n), dtype=np.int32)
        for i, matrix in enumerate(matrices):
            boot[i, start:start + len(draws)] = _macro(matrix[draws].sum(1))

    pairs = []
    for i, j in combinations(range(len(names)), 2):
        delta = point[j] - point[i]
        low, high = np.quantile(boot[j] - boot[i], [.025, .975])
        p = permutation_p(matrices[i], matrices[j])
        pairs.append([names[j], names[i], delta, low, high, p])
    table = pd.DataFrame(pairs, columns=["A", "B", "A−B", "low", "high", "p"])
    ordered = table.p.sort_values()
    table["p_Holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    return table


def wer_interval(pilot, repeats=10000):
    """Разница micro-WER на одинаковых клипах с повторами внутри групп заголовков."""
    pairs = pilot.pivot(index="id", columns="asr_name", values="audio_sha256")
    assert pairs.notna().all().all() and pairs.vosk_ru.equals(pairs.whisper_small)
    for key in ("cluster_id", "parent_id", "reference_normalized", "reference_words"):
        assert pilot.groupby("id")[key].nunique().eq(1).all()
    counts = pilot.groupby(["cluster_id", "asr_name"])[["word_errors", "reference_words"]].sum()
    diff = counts.word_errors.unstack()
    numer = (diff.whisper_small - diff.vosk_ru).to_numpy()
    denom = counts.reference_words.unstack().vosk_ru.to_numpy()
    idx = np.random.default_rng(58).integers(len(diff), size=(repeats, len(diff)))
    values = numer[idx].sum(1) / denom[idx].sum(1)
    return numer.sum() / denom.sum(), *np.quantile(values, [.025, .975])
