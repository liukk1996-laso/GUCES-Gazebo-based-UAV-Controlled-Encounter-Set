"""Regression tests for the file-level (scenario-level) train/val split."""

import numpy as np
import pytest

from guces.data import split_by_file, split_sequences


def _seq(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float32).reshape(-1, 1)


def test_split_by_file_respects_ratio_and_groups():
    # 3 files with 10 sequences each; ratio 0.8 -> first 2 files train, last val
    seqs = [_seq(10)] * 30
    ctxs = [0.0] * 30
    tr_s, va_s, tr_c, va_c, n_files = split_by_file(seqs, ctxs, [10, 10, 10], 0.8)
    assert n_files == 2
    assert len(tr_s) == 20 and len(va_s) == 10
    assert len(tr_c) == 20 and len(va_c) == 10


def test_split_by_file_keeps_one_val_file():
    # 5 files, huge first file: naive ratio would swallow everything
    counts = [80, 5, 5, 5, 5]
    seqs = [_seq(1)] * sum(counts)
    tr_s, va_s, _, _, n_files = split_by_file(seqs, [0.0] * len(seqs), counts, 0.8)
    assert n_files == 1  # first file alone exceeds ratio; stop before last file
    assert len(tr_s) == 80
    assert len(va_s) == 20  # remaining 4 files stay in validation


def test_split_by_file_two_files_is_half():
    seqs = [_seq(1)] * 15
    tr_s, va_s, tr_c, va_c, n_files = split_by_file(seqs, [0.0] * 15, [10, 5], 0.8)
    # ratio target is 12 > 10, but the loop must stop before the last file
    assert n_files == 1
    assert len(tr_s) == 10 and len(va_s) == 5


def test_split_by_file_single_file_falls_back_to_sequence_split():
    seqs = [_seq(1)] * 10
    tr_s, va_s, tr_c, va_c, n_files = split_by_file(seqs, [0.0] * 10, [10], 0.8)
    assert n_files == 1
    assert len(tr_s) == 8 and len(va_s) == 2


def test_split_by_file_preserves_context_alignment():
    seqs = [_seq(1)] * 6
    ctxs = [float(i) for i in range(6)]
    tr_s, va_s, tr_c, va_c, _ = split_by_file(seqs, ctxs, [4, 2], 0.5)
    assert tr_c == [0.0, 1.0, 2.0, 3.0]
    assert va_c == [4.0, 5.0]


def test_legacy_sequence_split_still_works():
    seqs = [_seq(2)] * 10
    tr, va = split_sequences(seqs, 0.8)
    assert len(tr) == 8 and len(va) == 2
