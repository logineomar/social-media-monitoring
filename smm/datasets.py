"""Model-ready data for the neural models (RNN, LSTM, GRU) and plain text for Transformers.

How text becomes numbers:
  1. tokens:   model_tokens(text_clean) - the project's own Arabic/English normalisation and
               regex tokenizer (smm/preprocessing), the same as the `tokens` column of
               mentions.csv. Stopwords are KEPT ("not", "no" matter for sentiment).
  2. vocab:    every token seen at least min_freq times in the TRAIN split gets an index.
               0 = <pad> (filler to make texts the same length), 1 = <unk> (a word not in the
               vocabulary: rare, or only seen in val/test). Built on train only, so nothing
               about the val/test texts leaks into the model.
  3. max_len:  texts are cut / padded to the same length, chosen as the 95th percentile of the
               train texts' token counts: 95% of texts fit completely, and the few very long
               ones do not make every batch huge. Long texts keep their FIRST max_len tokens.
  4. encode:   tokens -> list of max_len indices, plus the real length (before padding), which
               the models use with pack_padded_sequence so padding is ignored.

Teammates:
    from smm.datasets import load_split, make_loader
    data = load_split("data/model_ready/skytrax", "train")       # dict of numpy arrays
    loader = make_loader(data, label="label", batch_size=32, shuffle=True)
    for x, lengths, y in loader: ...

Transformers bring their own tokenizer: use data/model_ready/<name>/text.csv instead.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .preprocessing import normalize_text, tokenize

PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1
SEED = 42
LABELS_3 = ["negative", "neutral", "positive"]          # label index = position in this list


def model_tokens(text_clean: str) -> list[str]:
    return tokenize(normalize_text(text_clean or ""))


# ---- vocabulary ---------------------------------------------------------------------------

def build_vocab(token_lists, min_freq: int = 2, max_size: int | None = None) -> list[str]:
    """index -> token list. Sorted by frequency, then alphabetically, so the same data always
    gives the same vocabulary."""
    counts = Counter(t for tokens in token_lists for t in tokens)
    words = sorted((w for w, c in counts.items() if c >= min_freq), key=lambda w: (-counts[w], w))
    if max_size is not None:
        words = words[: max_size - 2]
    return [PAD, UNK] + words


def save_vocab(itos: list[str], path: str | Path, **info) -> None:
    Path(path).write_text(json.dumps({"itos": itos, "size": len(itos), **info}, ensure_ascii=False,
                                     indent=0), encoding="utf-8")


def load_vocab(path: str | Path) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["itos"]


# ---- lengths and encoding -----------------------------------------------------------------

def choose_max_len(lengths, percentile: float = 95, minimum: int = 8) -> int:
    return max(minimum, int(np.ceil(np.percentile(np.asarray(lengths), percentile))))


def encode(tokens: list[str], stoi: dict, max_len: int) -> tuple[list[int], int]:
    """-> (max_len indices, real length). Unknown words -> UNK_ID, then pad with PAD_ID.
    An empty text gets length 1 (a single <pad>), because RNNs cannot read 0 steps."""
    ids = [stoi.get(t, UNK_ID) for t in tokens[:max_len]]
    length = max(len(ids), 1)
    return ids + [PAD_ID] * (max_len - len(ids)), length


def encode_many(token_lists, itos: list[str], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    stoi = {w: i for i, w in enumerate(itos)}
    pairs = [encode(t, stoi, max_len) for t in token_lists]
    x = np.array([p[0] for p in pairs], dtype=np.int32).reshape(len(pairs), max_len)
    return x, np.array([p[1] for p in pairs], dtype=np.int32)


def unk_rate(x: np.ndarray, lengths: np.ndarray) -> float:
    """Share of real (non-padding) tokens that are <unk>: how well the vocab covers a split."""
    mask = np.arange(x.shape[1])[None, :] < lengths[:, None]
    return float(((x == UNK_ID) & mask).sum() / max(mask.sum(), 1))


# ---- building a dataset folder ------------------------------------------------------------

def build_dataset(df, out_dir: str | Path, label_columns: dict | None = None,
                  keep_columns: tuple = (), text_columns: tuple = ("text_sentiment", "text_clean"),
                  min_freq: int = 2, percentile: float = 95) -> dict:
    """Write out_dir/vocab.json, out_dir/data.npz (one set of arrays per split) and
    out_dir/text.csv (plain text for Transformers). df needs id, split, text_clean.

    label_columns: {"name in npz": (column, list of classes or None for 0/1 ints)}.
    Returns the info saved in out_dir/info.json.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    tokens = df["text_clean"].map(model_tokens)
    train = df["split"] == "train"

    itos = build_vocab(tokens[train], min_freq=min_freq)
    max_len = choose_max_len(tokens[train].map(len), percentile)
    save_vocab(itos, out_dir / "vocab.json", min_freq=min_freq, built_on="train")

    arrays, info = {}, {"max_len": max_len, "max_len_rule": f"{percentile:g}th percentile of train token counts",
                        "vocab_size": len(itos), "min_freq": min_freq, "splits": {}, "labels": {}}
    for split in ("train", "val", "test"):
        part = df["split"] == split
        if not part.any():
            continue
        x, lengths = encode_many(tokens[part], itos, max_len)
        arrays[f"{split}_x"], arrays[f"{split}_lengths"] = x, lengths
        # fixed-width unicode, not Python objects, so np.load works without allow_pickle
        arrays[f"{split}_ids"] = np.array(df.loc[part, "id"].astype(str).tolist(), dtype=str)
        for name, (col, classes) in (label_columns or {}).items():
            values = df.loc[part, col]
            arrays[f"{split}_{name}"] = (values.map({c: i for i, c in enumerate(classes)}) if classes
                                         else values).astype(np.int64).to_numpy()
        info["splits"][split] = {"rows": int(part.sum()), "unk_rate": round(unk_rate(x, lengths), 4),
                                 "truncated": int((tokens[part].map(len) > max_len).sum())}
    for name, (col, classes) in (label_columns or {}).items():
        info["labels"][name] = {"column": col, "classes": classes or [0, 1]}
    np.savez_compressed(out_dir / "data.npz", **arrays)

    cols = ["id", "split", *[c for c in keep_columns if c in df], *text_columns,
            *[c for c, _ in (label_columns or {}).values()]]
    df[list(dict.fromkeys(cols))].to_csv(out_dir / "text.csv", index=False, encoding="utf-8-sig")
    (out_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


# ---- loading, for teammates ---------------------------------------------------------------

def load_split(folder: str | Path, split: str) -> dict:
    """{"x": (n, max_len) int array, "lengths": (n,), "ids": (n,), <label name>: (n,) ...}"""
    with np.load(Path(folder) / "data.npz", allow_pickle=False) as z:
        prefix = f"{split}_"
        return {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}


def make_loader(data: dict, label: str | None = None, batch_size: int = 32, shuffle: bool = False,
                seed: int = SEED):
    """A PyTorch DataLoader of (x, lengths, y) batches (y only if label is given).
    The shuffle order comes from a seeded generator, so training is reproducible."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    tensors = [torch.as_tensor(data["x"], dtype=torch.long),
               torch.as_tensor(data["lengths"], dtype=torch.long)]
    if label is not None:
        tensors.append(torch.as_tensor(data[label], dtype=torch.long))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, generator=generator)


def set_seed(seed: int = SEED) -> None:
    """Fix every random number generator the models use."""
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
