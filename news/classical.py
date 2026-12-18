"""Альтернативы на словах, основах слов и символьных фрагментах."""
from functools import lru_cache

import numpy as np
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_union
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from news.train import SEED


def lexical(trial):
    from nltk.stem.snowball import RussianStemmer

    stem = lru_cache(maxsize=60000)(RussianStemmer().stem)
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2),
        TfidfVectorizer(ngram_range=(1, 2), tokenizer=lambda s: [stem(w) for w in s.split()],
                        token_pattern=None, min_df=2),
    )
    x = features.fit_transform(trial.train.input)
    v = features.transform(trial.inputs)
    y = trial.train.label.to_numpy()
    for name, model in {
        "Linear SVM": LinearSVC(C=1, random_state=SEED),
        "Ridge": RidgeClassifier(alpha=2, solver="lsqr"),
        "SGD log": SGDClassifier(loss="log_loss", alpha=1e-5, average=True, random_state=SEED),
        "Bernoulli NB": BernoulliNB(alpha=.5),
        "Multinomial NB": MultinomialNB(alpha=.1),
        "Complement NB": ComplementNB(alpha=.1),
        "Cosine kNN": KNeighborsClassifier(n_neighbors=31, metric="cosine", weights="distance"),
    }.items():
        model.fit(x, y)
        if hasattr(model, "decision_function"):
            scores = expit(model.decision_function(v))
        else:
            scores = model.predict_proba(v)[:, 1]
        trial.save(name, scores)

    # NB-SVM по Wang & Manning. Отношение частот оценивается только на train.
    def log_counts(label):
        counts = 1 + np.asarray((x[y == label] > 0).sum(axis=0)).ravel()
        return np.log(counts / counts.sum())

    ratio = log_counts(1) - log_counts(0)
    svm = LinearSVC(C=2, random_state=SEED).fit(x.multiply(ratio), y)
    trial.save("NB-SVM", expit(svm.decision_function(v.multiply(ratio))))
    centers = normalize(np.vstack([np.asarray(x[y == i].mean(axis=0)) for i in [0, 1]]))
    trial.save("Rocchio", expit(30 * (normalize(v) @ (centers[1] - centers[0]))))


def trees(trial):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier

    vector = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=12, dtype=np.float32)
    train, inputs = trial.train, trial.inputs
    x = vector.fit_transform(train.input)
    v = vector.transform(inputs)
    for name, model in {
        "Random Forest": RandomForestClassifier(n_estimators=160, random_state=SEED, n_jobs=1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=160, random_state=SEED, n_jobs=1),
        "LightGBM": LGBMClassifier(n_estimators=200, num_leaves=15, min_child_samples=8,
                                   random_state=SEED, n_jobs=1, verbosity=-1),
    }.items():
        model.fit(x, train.label)
        trial.save(name, model.predict_proba(v)[:, 1])
    cat = CatBoostClassifier(iterations=200, depth=5, learning_rate=.1, random_seed=SEED,
                             allow_writing_files=False, verbose=False, thread_count=1)
    cat.fit(train.input.to_frame(), train.label, text_features=[0])
    trial.save("CatBoost text", cat.predict_proba(inputs.to_frame())[:, 1])


def fasttext_word(trial):
    from tempfile import TemporaryDirectory
    from pathlib import Path
    import fasttext

    with TemporaryDirectory(dir=trial.dest) as tmp:
        path = Path(tmp) / "train.txt"
        path.write_text("".join(f"__label__{y} {t}\n" for t, y in
                                zip(trial.train.input, trial.train.label)), encoding="utf-8")
        ft = fasttext.train_supervised(str(path), lr=.5, epoch=35, dim=64, wordNgrams=2,
                                       minn=3, maxn=5, thread=1, bucket=100000, verbose=0)
        # В fasttext-wheel 0.9.2 с NumPy 2 пакетный k=2 может дублировать первый score.
        labels, scores = ft.predict(trial.inputs.tolist(), k=1)
        positive = [p[0] if names[0] == "__label__1" else 1 - p[0]
                    for names, p in zip(labels, scores)]
        trial.save("fastText", np.clip(positive, 0, 1))


def xgb(trial):
    from xgboost import XGBClassifier

    vector = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=12, dtype=np.float32)
    train = trial.train
    model = XGBClassifier(n_estimators=220, max_depth=5, learning_rate=.13, subsample=.9,
                          colsample_bytree=.5, n_jobs=1, random_state=SEED)
    model.fit(vector.fit_transform(train.input), train.label)
    trial.save("XGBoost", model.predict_proba(vector.transform(trial.inputs))[:, 1])
