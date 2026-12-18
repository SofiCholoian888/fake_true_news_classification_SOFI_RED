"""Замороженные языковые модели для классификации русских заголовков."""
import os

import numpy as np
import torch

ENCODERS = {
    "RuBERT-base": ("ai-forever/ruBert-base", "05f37a2ca9e333fd18f30cd0c96c68d274793c69"),
    "MiniLM": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
               "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"),
}
MAX_LEN = 48


def load_encoder(name):
    from transformers import AutoModel, AutoTokenizer

    source, rev = ENCODERS[name]
    if name == "RuBERT-base":
        source = os.environ.get("RUBERT_BASE_PATH", source)
    # Обе модели используют BertPreTokenizer / XLM-R, без регулярных выражений Mistral.
    tokenizer = AutoTokenizer.from_pretrained(source, revision=rev, do_lower_case=False,
                                               fix_mistral_regex=False)
    model = AutoModel.from_pretrained(source, revision=rev, add_pooling_layer=False)
    return tokenizer, model.eval()


@torch.inference_mode()
def encode(pair, texts, token_path=None, verbose=False):
    """Mean pooling по маске в слоях 4, 8, 12. Порядок исходных строк восстанавливается."""
    tokenizer, model = pair
    ids = tokenizer(list(texts), truncation=True, max_length=MAX_LEN,
                    padding=True, return_tensors="pt")
    lengths = ids.attention_mask.sum(1)
    n = len(texts)
    width = model.config.hidden_size
    features = np.empty((n, width * 3), dtype=np.float32)
    if token_path:
        tokens = np.lib.format.open_memmap(token_path, mode="w+", dtype=np.float16,
                                           shape=(n, MAX_LEN, width))
    for step, indices in enumerate(lengths.argsort().split(48)):
        limit = int(lengths[indices].max())
        batch = {key: value[indices, :limit].to(model.device) for key, value in ids.items()}
        hidden = model(**batch, output_hidden_states=True).hidden_states
        mask = batch["attention_mask"].unsqueeze(2)
        means = [(hidden[layer] * mask).sum(1) / mask.sum(1) for layer in (4, 8, 12)]
        features[indices.numpy()] = torch.cat(means, dim=1).cpu().numpy()
        if token_path:
            tokens[indices.numpy(), :limit] = ((hidden[8] + hidden[12]) * .5 * mask).cpu().numpy()
        if verbose and step % 20 == 0:
            print("Encoded", step * 48, "/", n, flush=True)
    return features, lengths.numpy()


def extract(trial, name):
    import pandas as pd

    texts = pd.concat([trial.train.input, trial.inputs], ignore_index=True)
    pair = load_encoder(name)
    if torch.cuda.is_available():
        pair[1].cuda()
    features, lengths = encode(pair, texts, trial.dest / f"{name}_tokens.npy", verbose=True)
    np.savez(trial.dest / f"{name}.npz", features=features, lengths=lengths)


def probes(trial, name):
    """Три разных классификатора на одной фиксированной матрице векторов."""
    import joblib
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    matrix = np.load(trial.dest / f"{name}.npz")["features"]
    n, y = len(trial.train), trial.train.label
    scaler = StandardScaler().fit(matrix[:n])
    x, v = scaler.transform(matrix[:n]), scaler.transform(matrix[n:])
    for tag, clf in [
        ("probe", LogisticRegression(C=.025, max_iter=600)),
        ("MLP", MLPClassifier(hidden_layer_sizes=(128,), alpha=1., batch_size=128,
                              max_iter=35, random_state=58)),
    ]:
        clf.fit(x, y)
        trial.save(f"{name} {tag}", clf.predict_proba(v)[:, 1])
        joblib.dump((scaler, clf), trial.dest / f"{name}_{tag}.joblib")

    if name == "RuBERT-base":
        return  # для этой модели сетка RBF вычисляется в search_kernel
    gamma = 1. / x.shape[1]
    clf = SVC(C=5, kernel="precomputed")
    clf.fit(rbf_kernel(x, gamma=gamma), y)
    trial.save(f"{name} RBF", expit(clf.decision_function(rbf_kernel(v, x, gamma=gamma))))
    np.savez(trial.dest / f"{name}_rbf.npz", mean=scaler.mean_, scale=scaler.scale_,
             support=x[clf.support_], dual=clf.dual_coef_[0], intercept=clf.intercept_[0])


class ContextHead(torch.nn.Module):
    """Голова над средним скрытых состояний слоёв 8 и 12."""
    def __init__(self, width):
        super().__init__()
        from torch import nn
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Dropout(.2),
                                     nn.Linear(width, 192), nn.GELU())
        self.gate = nn.Linear(192, 1)
        self.output = nn.Sequential(nn.LayerNorm(384), nn.Dropout(.35), nn.Linear(384, 2))

    def forward(self, tokens, mask):
        vectors = self.project(tokens)
        pad = ~mask.unsqueeze(-1)
        weights = self.gate(vectors).masked_fill(pad, -torch.inf).softmax(1)
        attended = (vectors * weights).sum(1)
        maximum = vectors.masked_fill(pad, -torch.inf).amax(1)
        return self.output(torch.cat([attended, maximum], dim=1))


def attentive_head(trial, name):
    import pandas as pd
    from news.predict import export_head
    from news.train import validate

    torch.manual_seed(58)
    tokens = np.load(trial.dest / f"{name}_tokens.npy", mmap_mode="r")
    lengths = np.load(trial.dest / f"{name}.npz")["lengths"]
    model = ContextHead(tokens.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02)
    n = len(trial.train)
    y = torch.tensor(trial.train.label.values)
    epochs = 10
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history, best = [], -1
    tag = f"{name} attention"

    def forward(idx):
        lens = torch.from_numpy(lengths[idx.numpy()])
        limit = int(lens.max())
        x = torch.from_numpy(tokens[idx.numpy(), :limit]).float()
        mask = torch.arange(limit)[None, :] < lens[:, None]
        return model(x, mask)

    @torch.inference_mode()
    def predict(start, end):
        model.eval()
        return torch.cat([forward(idx).softmax(1)[:, 1]
                          for idx in torch.arange(start, end).split(128)]).numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(n).split(96):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(forward(idx), y[idx], label_smoothing=.04)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        schedule.step()
        scores = predict(n, n + len(trial.val))
        score = validate(tag, f"epoch={epoch}", trial.val.label, scores, history)
        if score > best:
            best = score
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    trial.save(tag, predict(n, len(lengths)))
    export_head(model, trial.dest / f"{name}.safetensors")
    pd.DataFrame(history).to_csv(trial.dest / f"{name}_epochs.csv", index=False)
