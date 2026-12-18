"""Настройка RBF SVM на замороженных признаках RuBERT-base, только по train."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def fit_kernel(features, train, dest):
    splits = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=58)
    rows = []
    for fold, (fit, val) in enumerate(splits.split(features, train.label, train.cluster_id), 1):
        scaler = StandardScaler().fit(features[fit])
        x = scaler.transform(features[fit])
        v = scaler.transform(features[val])
        d_train = euclidean_distances(x, squared=True) / x.shape[1]
        d_val = euclidean_distances(v, x, squared=True) / x.shape[1]
        for width in (.15, .5, 1.):
            k_train = np.exp(-width * d_train)
            k_val = np.exp(-width * d_val)
            for c in (2, 5, 12):
                svm = SVC(C=c, kernel="precomputed")
                svm.fit(k_train, train.label.iloc[fit])
                score = f1_score(train.label.iloc[val], svm.predict(k_val), average="macro")
                rows.append(dict(fold=fold, C=c, gamma_factor=width, macro_f1=score))
        print("Fold", fold, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(dest / "kernel_cv.csv", index=False)
    params = table.groupby(["C", "gamma_factor"]).macro_f1.mean()
    c, width = params.idxmax()
    print(params, flush=True)
    scaler = StandardScaler().fit(features)
    x = scaler.transform(features)
    gamma = width / x.shape[1]
    svm = SVC(C=c, kernel="precomputed").fit(rbf_kernel(x, gamma=gamma), train.label)
    np.savez(dest / "rubert_svm.npz", mean=scaler.mean_, scale=scaler.scale_,
             support=x[svm.support_], dual=svm.dual_coef_[0], intercept=svm.intercept_[0],
             gamma=gamma)
    return scaler, svm, x, gamma


def search_kernel(trial):
    matrix = np.load(trial.dest / "RuBERT-base.npz")["features"]
    n = len(trial.train)
    scaler, svm, x, gamma = fit_kernel(matrix[:n], trial.train, trial.dest)
    k = rbf_kernel(scaler.transform(matrix[n:]), x, gamma=gamma)
    trial.save("RuBERT-base RBF", expit(svm.decision_function(k)))


class KernelPredictor:
    """Сохранённые опорные векторы. Сигмоида отступа не является калибровкой."""
    def __init__(self, path):
        from news.contextual import load_encoder

        self.pair = load_encoder("RuBERT-base")
        with np.load(path, allow_pickle=False) as data:
            self.support = data["support"]
            self.mean = data["mean"]
            self.scale = data["scale"]
            self.dual = data["dual"]
            self.intercept = float(data["intercept"])
            self.gamma = float(data["gamma"])

    def score_features(self, features):
        x = features.copy()
        x -= self.mean
        x /= self.scale
        margins = rbf_kernel(x, self.support, gamma=self.gamma) @ self.dual + self.intercept
        return expit(margins)

    def __call__(self, texts):
        from news.contextual import encode

        vectors, _ = encode(self.pair, texts)
        return self.score_features(vectors)
