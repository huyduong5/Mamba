"""Tests for scan_order: flatten 2D ↔ 1D with all 3 strategies."""

import torch
from tinylight_mamba.modules.scan_order import (
    flatten_2d_to_1d,
    align_sequences,
    unflatten_1d_to_2d,
)


class TestRowMajor:
    def test_flatten_shape(self):
        x = torch.randn(2, 16, 8, 8)
        seqs = flatten_2d_to_1d(x, "row_major")
        assert len(seqs) == 1
        assert seqs[0].shape == (2, 64, 16)

    def test_roundtrip_invertible(self):
        x = torch.randn(2, 16, 8, 8)
        seqs = flatten_2d_to_1d(x, "row_major")
        recovered = unflatten_1d_to_2d(seqs[0], H=8, W=8, strategy="row_major")
        assert torch.allclose(recovered, x, atol=1e-6)

    def test_non_square(self):
        x = torch.randn(2, 32, 12, 20)
        seqs = flatten_2d_to_1d(x, "row_major")
        recovered = unflatten_1d_to_2d(seqs[0], H=12, W=20, strategy="row_major")
        assert recovered.shape == x.shape


class TestBidirectional:
    def test_flatten_shape(self):
        x = torch.randn(2, 16, 8, 8)
        seqs = flatten_2d_to_1d(x, "bidirectional")
        assert len(seqs) == 2
        assert seqs[0].shape == (2, 64, 16)
        assert seqs[1].shape == (2, 64, 16)

    def test_alignment_does_not_crash(self):
        x = torch.randn(2, 16, 4, 4)
        seqs = flatten_2d_to_1d(x, "bidirectional")
        aligned = align_sequences(seqs, "bidirectional", 4, 4)
        assert len(aligned) == 2
        assert aligned[0].shape == aligned[1].shape

    def test_unflatten_after_merge(self):
        x = torch.randn(2, 16, 4, 4)
        seqs = flatten_2d_to_1d(x, "bidirectional")
        aligned = align_sequences(seqs, "bidirectional", 4, 4)
        cat = torch.cat(aligned, dim=-1)
        from torch import nn
        merge = nn.Conv1d(32, 16, kernel_size=1)
        merged = merge(cat.transpose(1, 2)).transpose(1, 2)
        result = unflatten_1d_to_2d(merged, H=4, W=4, strategy="bidirectional")
        assert result.shape == (2, 16, 4, 4)


class TestCrossScan:
    def test_flatten_shape(self):
        x = torch.randn(2, 16, 8, 8)
        seqs = flatten_2d_to_1d(x, "cross_scan")
        assert len(seqs) == 4
        for seq in seqs:
            assert seq.shape == (2, 64, 16)

    def test_alignment_does_not_crash(self):
        x = torch.randn(2, 16, 4, 4)
        seqs = flatten_2d_to_1d(x, "cross_scan")
        aligned = align_sequences(seqs, "cross_scan", 4, 4)
        assert len(aligned) == 4
        for a in aligned:
            assert a.shape == (2, 16, 16)

    def test_unflatten_after_merge(self):
        x = torch.randn(2, 16, 4, 4)
        seqs = flatten_2d_to_1d(x, "cross_scan")
        aligned = align_sequences(seqs, "cross_scan", 4, 4)
        cat = torch.cat(aligned, dim=-1)
        from torch import nn
        merge = nn.Conv1d(64, 16, kernel_size=1)
        merged = merge(cat.transpose(1, 2)).transpose(1, 2)
        result = unflatten_1d_to_2d(merged, H=4, W=4, strategy="cross_scan")
        assert result.shape == (2, 16, 4, 4)


class TestEdgeCases:
    def test_tall_narrow(self):
        x = torch.randn(2, 16, 32, 8)
        for s in ("row_major", "bidirectional", "cross_scan"):
            seqs = flatten_2d_to_1d(x, s)
            aligned = align_sequences(seqs, s, 32, 8)
            assert aligned[0].shape == (2, 256, 16)

    def test_short_wide(self):
        x = torch.randn(2, 16, 4, 32)
        for s in ("row_major", "bidirectional", "cross_scan"):
            seqs = flatten_2d_to_1d(x, s)
            aligned = align_sequences(seqs, s, 4, 32)
            assert aligned[0].shape == (2, 128, 16)
