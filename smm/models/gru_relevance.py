"""GRU relevance classifier: is this text really about the airline brand? (task 5)

Task: given a brand and a text, predict 1 (about the airline) or 0 (another meaning: Emirates
Stadium, Etihad Rail, the country, ...; or not about it at all).

Training labels = the rule-based relevance filter's decisions ON THE TEXT ITSELF:
    1  kept because its own text names the brand            (mentions.csv, relevance_basis own_text)
    0  removed as not about the brand                       (rejected.csv)
    0/1 hard negatives: texts using the brand word in another sense, collected on purpose
       (relevance_hard_negatives.csv; 5 rows read by hand and set to 1)
Rows kept only because of their video (a comment under an Emirates video) or because they are
reviews of the brand's app are left out: their label comes from context the GRU cannot see.

Input: a brand marker token + the text's tokens, e.g. "<brand_etihad> great match at the etihad".
The marker is needed because the same text can be about Emirates but not about Etihad.

Model (small enough for a laptop CPU, ~1 minute):
    embedding (64)  ->  1-layer bidirectional GRU (64 per direction)
    -> last hidden state of both directions (128) -> dropout 0.3 -> linear -> 1 logit
The GRU (Cho et al., 2014) reads the tokens one by one and keeps a hidden state; its update
and reset gates decide how much of the old state to keep, so it can carry "stadium" or
"Arsenal" forward and use it when it reaches "Emirates". pack_padded_sequence makes it stop at
each text's real length, so the padding is never read.

Training: binary cross-entropy with a positive-class weight (negatives : positives in train),
Adam (lr 1e-3), batches of 64, at most 15 epochs, early stopping when the validation F1 has not
improved for 3 epochs (the best epoch's weights are kept). Gold-set rows and their whole
video/story groups are removed from validation first. Fixed seeds everywhere.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets import build_vocab, choose_max_len, encode_many, model_tokens, set_seed
from ..metrics import binary_metrics

SEED = 42
CONFIG = {"embedding_dim": 64, "hidden_dim": 64, "dropout": 0.3, "lr": 1e-3, "batch_size": 64,
          "max_epochs": 15, "patience": 3, "min_freq": 2, "len_percentile": 95, "threshold": 0.5}


def brand_token(brand: str) -> str:
    return "<brand_" + brand.lower().replace(" ", "_") + ">"


def input_tokens(text_clean: str, brand: str) -> list[str]:
    return [brand_token(brand)] + model_tokens(text_clean)


# ---- data -------------------------------------------------------------------------------

def build_relevance_data(mentions: pd.DataFrame, rejected: pd.DataFrame,
                         hard: pd.DataFrame | None = None, gold_key: pd.DataFrame | None = None) -> pd.DataFrame:
    """One table with label, origin and split. Copies of a text from an earlier split are
    left out of val/test (smm/splits.py), and gold rows' groups are left out of val."""
    cols = ["id", "brand", "source", "source_type", "lang", "split", "split_group", "text_clean"]
    parts = [mentions[mentions["relevance_basis"] == "own_text"][cols].assign(label=1, origin="kept_own_text"),
             rejected[cols].assign(label=0, origin="rejected")]
    if hard is not None and len(hard):
        parts.append(hard[cols].assign(label=hard["is_relevant"].astype(int), origin="hard_negative"))
    df = pd.concat(parts, ignore_index=True)
    df = df[df["text_clean"].astype(str).str.strip() != ""]

    flagged = pd.concat([mentions, rejected])
    flagged = flagged[flagged.get("text_in_earlier_split", pd.Series(dtype=str)).astype(str) == "True"]
    df = df[~(df["split"].isin(["val", "test"]) & df["id"].isin(set(flagged["id"])))]
    if gold_key is not None and len(gold_key):
        df = df[~((df["split"] == "val") & df["split_group"].isin(set(gold_key["split_group"])))]
    return df.sort_values(["split", "brand", "id"]).reset_index(drop=True)


def encode_frame(df: pd.DataFrame, itos: list[str], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    return encode_many([input_tokens(t, b) for t, b in zip(df["text_clean"], df["brand"])], itos, max_len)


# ---- model --------------------------------------------------------------------------------

def make_model(vocab_size: int, cfg: dict = CONFIG):
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence

    class GRUClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, cfg["embedding_dim"], padding_idx=0)
            self.gru = nn.GRU(cfg["embedding_dim"], cfg["hidden_dim"], batch_first=True, bidirectional=True)
            self.dropout = nn.Dropout(cfg["dropout"])
            self.out = nn.Linear(2 * cfg["hidden_dim"], 1)

        def forward(self, x, lengths):
            emb = self.embedding(x)                                         # (batch, len, emb)
            packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, h = self.gru(packed)                                         # h: (2, batch, hidden)
            both = torch.cat([h[0], h[1]], dim=1)                           # forward + backward
            return self.out(self.dropout(both)).squeeze(1)                  # one logit per text

    return GRUClassifier()


def _predict_proba(model, x: np.ndarray, lengths: np.ndarray, batch_size: int = 256) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            logits = model(torch.as_tensor(x[i:i + batch_size], dtype=torch.long),
                           torch.as_tensor(lengths[i:i + batch_size], dtype=torch.long))
            out.append(torch.sigmoid(logits).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train(df: pd.DataFrame, cfg: dict = CONFIG, seed: int = SEED, log=print) -> tuple:
    """-> (model, meta, history). meta has everything needed to encode new texts."""
    import torch
    from torch import nn

    set_seed(seed)
    train_df, val_df = df[df["split"] == "train"], df[df["split"] == "val"]
    train_tokens = [input_tokens(t, b) for t, b in zip(train_df["text_clean"], train_df["brand"])]
    itos = build_vocab(train_tokens, min_freq=cfg["min_freq"])
    for b in sorted(df["brand"].unique()):           # brand markers always in the vocabulary
        if brand_token(b) not in itos:
            itos.append(brand_token(b))
    max_len = choose_max_len([len(t) for t in train_tokens], cfg["len_percentile"])
    xtr, ltr = encode_frame(train_df, itos, max_len)
    xva, lva = encode_frame(val_df, itos, max_len)
    ytr = train_df["label"].to_numpy(dtype=np.float32)

    model = make_model(len(itos), cfg)
    n_pos = float(ytr.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(ytr) - n_pos) / max(n_pos, 1.0)))
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.as_tensor(xtr, dtype=torch.long),
                                       torch.as_tensor(ltr, dtype=torch.long), torch.as_tensor(ytr)),
        batch_size=cfg["batch_size"], shuffle=True, generator=generator)

    best_f1, best_state, best_epoch, waited, history = -1.0, None, 0, 0, []
    for epoch in range(1, cfg["max_epochs"] + 1):
        start, total = time.time(), 0.0
        model.train()
        for xb, lb, yb in loader:
            optimiser.zero_grad()
            loss = loss_fn(model(xb, lb), yb)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(yb)
        val_pred = (_predict_proba(model, xva, lva) >= cfg["threshold"]).astype(int)
        val = binary_metrics(val_df["label"], val_pred)
        history.append({"epoch": epoch, "train_loss": round(total / len(ytr), 4), "val_f1": val["f1"],
                        "val_precision": val["precision"], "val_recall": val["recall"],
                        "seconds": round(time.time() - start, 1)})
        log(f"epoch {epoch:>2}  loss {history[-1]['train_loss']:.4f}  val F1 {val['f1']:.4f}  "
            f"P {val['precision']:.3f} R {val['recall']:.3f}")
        if val["f1"] > best_f1:
            best_f1, best_state, best_epoch, waited = val["f1"], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= cfg["patience"]:
                log(f"early stopping: no better val F1 for {cfg['patience']} epochs")
                break
    model.load_state_dict(best_state)
    meta = {"itos": itos, "max_len": max_len, "config": cfg, "seed": seed, "best_epoch": best_epoch,
            "best_val_f1": best_f1, "n_parameters": sum(p.numel() for p in model.parameters())}
    return model, meta, history


def predict(model, meta: dict, texts: list[str], brands: list[str]) -> np.ndarray:
    df = pd.DataFrame({"text_clean": texts, "brand": brands})
    x, lengths = encode_frame(df, meta["itos"], meta["max_len"])
    return (_predict_proba(model, x, lengths) >= meta["config"]["threshold"]).astype(int)


def save_model(model, meta: dict, folder: str | Path) -> None:
    import torch
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_model(folder: str | Path):
    import torch
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    model = make_model(len(meta["itos"]), meta["config"])
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
    model.eval()
    return model, meta


# ---- baselines and evaluation ---------------------------------------------------------------

def context_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame,
                     by=("brand", "source", "lang")) -> np.ndarray:
    """Predict the majority training label of the row's brand x source x language group,
    without reading the text. If the GRU is not clearly better, it is only detecting the
    source, not relevance."""
    majority = train_df.groupby(list(by))["label"].mean().ge(0.5).astype(int).to_dict()
    overall = int(train_df["label"].mean() >= 0.5)
    return np.array([majority.get(tuple(k), overall) for k in test_df[list(by)].itertuples(index=False)])


def keyword_baseline(test_df: pd.DataFrame, brand_words: dict) -> np.ndarray:
    """Predict 1 when the text contains the brand's plain name at all (emirates / etihad /
    qatar, or the Arabic word): the naive rule the relevance filter improves on."""
    from ..preprocessing import normalize_text
    import re
    out = []
    for t, b in zip(test_df["text_clean"], test_df["brand"]):
        text = normalize_text(t)
        out.append(int(any(re.search(rf"(?<!\w){re.escape(normalize_text(w))}(?!\w)", text)
                           for w in brand_words[b])))
    return np.array(out)


def breakdown(df: pd.DataFrame, pred_col: str, by=("source", "source_type", "lang", "brand", "origin")) -> dict:
    out = {"overall": binary_metrics(df["label"], df[pred_col])}
    for col in by:
        out[f"by_{col}"] = {str(k): binary_metrics(g["label"], g[pred_col]) for k, g in df.groupby(col)}
    return out
