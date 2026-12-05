"""Token categories for E5 (prereg Section 7). Defined on the *target* token at (n, t) = token t+1.
Rules depend only on the tokenizer vocabulary and calibration frequencies (never on test outcomes).
"""
from __future__ import annotations

import unicodedata

import numpy as np

EOS = "<|endoftext|>"
SENT_END = {".", "!", "?"}


def _decode_vocab(tok) -> list[str]:
    return [tok.decode([i]) if tok.id_to_token(i) != EOS else EOS for i in range(tok.get_vocab_size())]


def vocab_classes(tok) -> dict[str, np.ndarray]:
    """Per-vocabulary-id boolean properties."""
    strs = _decode_vocab(tok)
    V = len(strs)
    c = {k: np.zeros(V, dtype=bool) for k in ("eos", "number", "punct", "word_initial", "continuation", "cap_word", "sent_end", "header")}
    for i, s in enumerate(strs):
        if s == EOS:
            c["eos"][i] = True
            continue
        core = s.strip()
        c["number"][i] = any(ch.isdigit() for ch in s)
        c["punct"][i] = bool(core) and all(unicodedata.category(ch)[0] in "PS" for ch in core)
        alpha = bool(core) and core.isalpha()
        c["word_initial"][i] = s.startswith(" ") and alpha
        c["continuation"][i] = (not s.startswith(" ")) and alpha
        c["cap_word"][i] = c["word_initial"][i] and core[0].isupper()
        c["sent_end"][i] = core in SENT_END
        c["header"][i] = core.startswith("=")
    return c


def freq_quintiles(cal_ids: np.ndarray, V: int) -> np.ndarray:
    """Quintile (0 = most frequent) of each vocab id by calibration token mass."""
    cnt = np.bincount(cal_ids.astype(np.int64), minlength=V).astype(np.float64)
    order = np.argsort(-cnt, kind="stable")
    cum = np.cumsum(cnt[order]) / cnt.sum()
    q = np.minimum((cum * 5).astype(int), 4)
    # an id's quintile is decided by the mass up to and including it
    out = np.empty(V, dtype=np.int64)
    out[order] = q
    out[cnt == 0] = 4
    return out


def token_categories(windows: np.ndarray, vc: dict, quint: np.ndarray, log_freq: np.ndarray) -> dict[str, np.ndarray]:
    """windows: [N, T+1] ids. Returns [N, T] arrays for target-token categories and covariates."""
    x, y = windows[:, :-1], windows[:, 1:]
    N, T = y.shape
    prev_sent_end = vc["sent_end"][x] | vc["eos"][x] | vc["header"][x]
    cats = {
        "eos": vc["eos"][y],
        "number": vc["number"][y],
        "punct": vc["punct"][y],
        "word_initial": vc["word_initial"][y],
        "continuation": vc["continuation"][y],
        "cap_mid": vc["cap_word"][y] & ~prev_sent_end,
    }
    for q in range(5):
        cats[f"freq_q{q + 1}"] = quint[y] == q
    pos = np.broadcast_to(np.arange(T), (N, T))
    cats["pos_0_16"], cats["pos_16_64"], cats["pos_64_256"] = pos < 16, (pos >= 16) & (pos < 64), pos >= 64
    cov = {"log_freq": log_freq[y], "pos_bin": np.digitize(pos, [16, 64])}
    return {"cats": cats, "cov": cov}
