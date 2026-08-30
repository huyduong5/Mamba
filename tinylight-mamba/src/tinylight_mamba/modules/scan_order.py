"""Scan strategies for flattening 2D feature maps into 1D sequences.

Three strategies as per the research plan (Mục 7):
- row_major:      standard left-to-right, top-to-bottom
- bidirectional:  forward + reversed row-major (2 directions)
- cross_scan:     4 directions (VMamba-style: row, row-flipped, col, col-flipped)

Key invariant: after Mamba processing and alignment, the merged sequence
spatially corresponds to the standard row_major order.
"""

import torch

SCAN_STRATEGIES = ("row_major", "bidirectional", "cross_scan")


def flatten_2d_to_1d(feat, strategy):
    """Flatten (B,C,H,W) feature map to list of (B,L,C) sequences.

    Returns a list of sequences, one per scan direction.
    Each direction provides a different traversal order of the 2D grid.
    """
    B, C, H, W = feat.shape
    L = H * W

    if strategy == "row_major":
        seq = feat.permute(0, 2, 3, 1).reshape(B, L, C).contiguous()
        return [seq]

    elif strategy == "bidirectional":
        seq_fwd = feat.permute(0, 2, 3, 1).reshape(B, L, C).contiguous()
        feat_rev = torch.flip(feat, dims=[2, 3])
        seq_rev = feat_rev.permute(0, 2, 3, 1).reshape(B, L, C).contiguous()
        return [seq_fwd, seq_rev]

    elif strategy == "cross_scan":
        seq_r = feat.permute(0, 2, 3, 1).reshape(B, L, C).contiguous()

        feat_180 = torch.flip(feat, dims=[2, 3])
        seq_r180 = feat_180.permute(0, 2, 3, 1).reshape(B, L, C).contiguous()

        feat_t = feat.permute(0, 1, 3, 2)
        seq_c = feat_t.permute(0, 2, 3, 1).reshape(B, L, C).contiguous()

        feat_t180 = torch.flip(feat_t, dims=[2, 3])
        seq_c180 = feat_t180.permute(0, 2, 3, 1).reshape(B, L, C).contiguous()

        return [seq_r, seq_r180, seq_c, seq_c180]

    raise ValueError(f"unknown strategy: {strategy}")


def align_sequences(sequences, strategy, H, W):
    """Align multi-directional sequences back to standard row_major spatial order.

    After Mamba processes each direction, we need to map each sequence
    back to the canonical (row-major) spatial position before merging.

    Args:
        sequences: list of (B, L, C) tensors from Mamba blocks
        strategy: scan strategy used
        H, W: original feature map height and width

    Returns:
        List of (B, L, C) tensors, all in row_major spatial order
    """
    if strategy == "row_major":
        return sequences

    elif strategy == "bidirectional":
        fwd_aligned = sequences[0]
        rev_aligned = torch.flip(sequences[1].permute(0, 2, 1).reshape(-1, fwd_aligned.shape[-1], H, W),
                                 dims=[2, 3])
        rev_aligned = rev_aligned.permute(0, 2, 3, 1).reshape(fwd_aligned.shape[0], H*W, -1).contiguous()
        return [fwd_aligned, rev_aligned]

    elif strategy == "cross_scan":
        r = sequences[0]

        r180_aligned = torch.flip(
            sequences[1].permute(0, 2, 1).reshape(-1, sequences[1].shape[-1], H, W),
            dims=[2, 3]
        )
        r180_aligned = r180_aligned.permute(0, 2, 3, 1).reshape(r.shape[0], H*W, -1).contiguous()

        c_aligned = sequences[2].permute(0, 2, 1).reshape(-1, sequences[2].shape[-1], W, H)
        c_aligned = c_aligned.permute(0, 1, 3, 2).reshape(r.shape[0], H*W, -1).contiguous()

        c180_aligned = torch.flip(
            sequences[3].permute(0, 2, 1).reshape(-1, sequences[3].shape[-1], W, H),
            dims=[2, 3]
        )
        c180_aligned = c180_aligned.permute(0, 1, 3, 2).reshape(r.shape[0], H*W, -1).contiguous()

        return [r, r180_aligned, c_aligned, c180_aligned]

    raise ValueError(f"unknown strategy: {strategy}")


def unflatten_1d_to_2d(seq, H, W, strategy):
    """Unflatten a merged (B, L, C) sequence back to (B, C, H, W) feature map.

    The merged sequence is always in row_major spatial order after
    alignment and merging.
    """
    B, L, C = seq.shape
    assert L == H * W, f"Expected L={H*W}, got L={L}"
    return seq.permute(0, 2, 1).reshape(B, C, H, W).contiguous()
