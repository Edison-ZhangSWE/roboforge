"""FAST-style action sequence tokenizer.

Implements the frequency-space action tokenization scheme popularized by
Physical Intelligence's FAST (Frequency-space Action Sequence Tokenization,
arXiv:2501.09747), the tokenizer behind pi0-FAST and adopted across recent
vision-language-action (VLA) work:

    1. DCT-II each action dimension over a fixed time chunk; energy concentrates in a
       handful of low-frequency coefficients for smooth robot trajectories.
    2. Quantize coefficients to integers (lossy, controlled by ``scale``).
    3. Flatten frequency-major (all dims' DC terms first, then the next band, ...) and
       truncate the trailing all-zero tail, exploiting spectral sparsity.
    4. Compress the symbol stream with byte-pair encoding (BPE) trained on a corpus of
       chunks, so common spectral patterns become single tokens.

Why it matters: autoregressive VLA policies pay attention/decoding cost per token.
Naive per-step binning emits ``T x D`` tokens per chunk; FAST emits ~10x fewer, which
directly multiplies training throughput and inference rate. This module exists to
*measure* that trade-off (compression vs. reconstruction error) on real trajectories.

Pure NumPy + stdlib; no GPU required.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II basis matrix (``C @ x`` transforms, ``C.T @ X`` inverts)."""
    k = np.arange(n)[:, None]
    t = np.arange(n)[None, :]
    mat = np.sqrt(2.0 / n) * np.cos(np.pi * (t + 0.5) * k / n)
    mat[0] /= np.sqrt(2.0)
    return mat


@dataclass
class TokenizerStats:
    chunks: int = 0
    total_steps: int = 0
    total_tokens: int = 0

    @property
    def tokens_per_step(self) -> float:
        return self.total_tokens / self.total_steps if self.total_steps else 0.0


@dataclass
class FASTTokenizer:
    """DCT + quantization + BPE tokenizer for fixed-size action chunks ``[T, D]``."""

    chunk_size: int = 50
    scale: float = 25.0
    max_coeff: int = 256
    n_merges: int = 256

    merges: dict[tuple[int, int], int] = field(default_factory=dict, repr=False)
    _dct: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._dct = dct_matrix(self.chunk_size)
        # Base symbol alphabet: quantized coefficients shifted into [0, 2*max_coeff].
        self._base_vocab = 2 * self.max_coeff + 1

    @property
    def vocab_size(self) -> int:
        return self._base_vocab + len(self.merges)

    @property
    def zero_symbol(self) -> int:
        return self.max_coeff

    # -- spectral front-end --------------------------------------------------------

    def _to_symbols(self, chunk: np.ndarray) -> list[int]:
        if chunk.shape[0] != self.chunk_size:
            raise ValueError(f"expected chunk of {self.chunk_size} steps, got {chunk.shape[0]}")
        coeffs = self._dct @ chunk  # [T, D] frequency-major rows
        q = np.clip(np.rint(coeffs * self.scale), -self.max_coeff, self.max_coeff)
        flat = (q.astype(np.int64) + self.max_coeff).ravel()  # frequency-major flatten
        # Truncate the trailing zero tail (high-frequency coefficients of smooth motion).
        nz = np.nonzero(flat != self.zero_symbol)[0]
        end = int(nz[-1]) + 1 if nz.size else 1
        return flat[:end].tolist()

    def _from_symbols(self, symbols: list[int], dims: int) -> np.ndarray:
        total = self.chunk_size * dims
        flat = np.full(total, self.zero_symbol, dtype=np.int64)
        flat[: len(symbols)] = symbols[:total]
        q = flat.reshape(self.chunk_size, dims) - self.max_coeff
        return self._dct.T @ (q / self.scale)

    # -- BPE back-end ----------------------------------------------------------------

    def fit(self, chunks: list[np.ndarray]) -> FASTTokenizer:
        """Learn BPE merges over the symbol streams of a training corpus."""
        corpus = [self._to_symbols(c) for c in chunks]
        next_id = self._base_vocab
        for _ in range(self.n_merges):
            pairs: Counter[tuple[int, int]] = Counter()
            for seq in corpus:
                pairs.update(zip(seq, seq[1:], strict=False))
            if not pairs:
                break
            (best, count) = pairs.most_common(1)[0]
            if count < 2:
                break
            self.merges[best] = next_id
            corpus = [_apply_merge(seq, best, next_id) for seq in corpus]
            next_id += 1
        return self

    def encode(self, chunk: np.ndarray) -> list[int]:
        seq = self._to_symbols(chunk)
        for pair, token in self.merges.items():
            seq = _apply_merge(seq, pair, token)
        return seq

    def decode(self, tokens: list[int], dims: int) -> np.ndarray:
        inverse = {token: pair for pair, token in self.merges.items()}
        stack = list(reversed(tokens))
        symbols: list[int] = []
        while stack:
            tok = stack.pop()
            if tok >= self._base_vocab:
                a, b = inverse[tok]
                stack.extend((b, a))
            else:
                symbols.append(tok)
        return self._from_symbols(symbols, dims)

    # -- evaluation -------------------------------------------------------------------

    def evaluate(self, chunks: list[np.ndarray]) -> dict[str, float]:
        """Compression + fidelity metrics over a held-out set of chunks."""
        stats = TokenizerStats()
        sq_err = 0.0
        n_vals = 0
        for chunk in chunks:
            tokens = self.encode(chunk)
            recon = self.decode(tokens, chunk.shape[1])
            stats.chunks += 1
            stats.total_steps += chunk.shape[0]
            stats.total_tokens += len(tokens)
            sq_err += float(np.sum((recon - chunk) ** 2))
            n_vals += chunk.size
        naive_tokens = stats.total_steps * chunks[0].shape[1]  # 1 token per dim per step
        return {
            "tokens_per_step": round(stats.tokens_per_step, 3),
            "compression_vs_naive": round(naive_tokens / max(stats.total_tokens, 1), 2),
            "reconstruction_rmse_rad": round(float(np.sqrt(sq_err / n_vals)), 5),
            "vocab_size": float(self.vocab_size),
        }


def _apply_merge(seq: list[int], pair: tuple[int, int], token: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == pair[0] and seq[i + 1] == pair[1]:
            out.append(token)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out
