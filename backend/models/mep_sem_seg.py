"""
PointNet++ SSG Model for MEP Semantic Segmentation
===================================================
Wraps the MEP Dataset model.py architecture in a get_model() factory
function compatible with the existing server.py import pattern:

    from models.mep_sem_seg import get_model as get_mep_model
    model = get_mep_model(num_classes=8, in_channels=6)
    out, l4_points = model(tensor)   # tensor: (B, C, N)

Input tensor format (from server.py):
    tensor = torch.from_numpy(features.T).unsqueeze(0).float()  # (1, 9, N)
    where features columns are: raw_xyz | rgb_norm | local_xyz

The model receives (B, C, N) and internally splits xyz from features.
Output: (B, N, num_classes) log-softmax scores, plus a dummy l4_points
        tensor so callers can use the same (pred_out, _) unpacking as
        the existing S3DIS model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Low-level PointNet++ primitives (self-contained, no dependency on
# pointnet2_utils so this module works standalone in any environment)
# ---------------------------------------------------------------------------

def _square_distance(src, dst):
    """(B, N, C), (B, M, C) -> (B, N, M)"""
    return torch.cdist(src, dst, p=2.0) ** 2


def _farthest_point_sample(xyz, npoint):
    """Farthest-point sampling.  xyz: (B, N, 3) -> indices (B, npoint)."""
    B, N, _ = xyz.shape
    device = xyz.device
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, device=device)
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_idx = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_idx, farthest, :].unsqueeze(1)
        dist = ((xyz - centroid) ** 2).sum(dim=-1)
        distance = torch.min(distance, dist)
        farthest = distance.argmax(dim=-1)

    return centroids


def _query_ball_point(radius, nsample, xyz, new_xyz):
    """Ball query -> (B, S, nsample) index tensor."""
    sqrdists = _square_distance(new_xyz, xyz)          # (B, S, N)
    sqrdists[sqrdists > radius ** 2] = 1e10
    _, idx = sqrdists.sort(dim=-1)
    idx = idx[:, :, :nsample]

    # Fill empty neighbourhoods with the closest point
    mask = sqrdists.sort(dim=-1)[0][:, :, :nsample] >= 1e10
    first = idx[:, :, 0:1].expand_as(idx)
    idx[mask] = first[mask]
    return idx


def _index_points(points, idx):
    """Gather points by index.  points: (B, N, C), idx: (B, ...) -> (B, ..., C)."""
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_idx = (torch.arange(B, dtype=torch.long, device=points.device)
                 .view(view_shape).repeat(repeat_shape))
    return points[batch_idx, idx, :]


def _sample_and_group(npoint, radius, nsample, xyz, points):
    fps_idx = _farthest_point_sample(xyz, npoint)
    new_xyz = _index_points(xyz, fps_idx)
    idx = _query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = _index_points(xyz, idx)
    grouped_xyz_norm = grouped_xyz - new_xyz.unsqueeze(2)

    if points is not None:
        grouped_pts = _index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_pts], dim=-1)
    else:
        new_points = grouped_xyz_norm

    return new_xyz, new_points


# ---------------------------------------------------------------------------
# Network blocks
# ---------------------------------------------------------------------------

class _SetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        last = in_channel
        for out in mlp:
            self.convs.append(nn.Conv2d(last, out, 1))
            self.bns.append(nn.BatchNorm2d(out))
            last = out

    def forward(self, xyz, points):
        new_xyz, new_pts = _sample_and_group(
            self.npoint, self.radius, self.nsample, xyz, points)
        new_pts = new_pts.permute(0, 3, 2, 1)          # (B, C, nsample, S)
        for conv, bn in zip(self.convs, self.bns):
            new_pts = F.relu(bn(conv(new_pts)))
        new_pts = new_pts.max(dim=2)[0].permute(0, 2, 1)  # (B, S, C)
        return new_xyz, new_pts


class _FeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        last = in_channel
        for out in mlp:
            self.convs.append(nn.Conv1d(last, out, 1))
            self.bns.append(nn.BatchNorm1d(out))
            last = out

    def forward(self, xyz1, xyz2, points1, points2):
        B, N, _ = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated = points2.repeat(1, N, 1)
        else:
            dists = torch.cdist(xyz1, xyz2)
            dists_s, idx = dists.sort(dim=-1)
            dists_s = dists_s[:, :, :3]
            idx = idx[:, :, :3]
            w = 1.0 / (dists_s + 1e-8)
            w = w / w.sum(dim=2, keepdim=True)
            interpolated = (_index_points(points2, idx) * w.unsqueeze(-1)).sum(dim=2)

        new_pts = (torch.cat([points1, interpolated], dim=-1)
                   if points1 is not None else interpolated)
        new_pts = new_pts.permute(0, 2, 1)
        for conv, bn in zip(self.convs, self.bns):
            new_pts = F.relu(bn(conv(new_pts)))
        return new_pts.permute(0, 2, 1)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class _MEPSegModel(nn.Module):
    """
    PointNet++ SSG segmentation model for MEP point clouds.

    Expects input tensor of shape (B, C_total, N) where the first 3 channels
    are XYZ coordinates and the remaining channels are additional features
    (e.g. RGB-norm + local-xyz).

    Returns:
        pred  : (B, N, num_classes)  — log-softmax class scores
        dummy : None                 — placeholder for (pred, _) unpacking
    """

    def __init__(self, num_classes: int = 8, in_channels: int = 6):
        super().__init__()
        self.in_channels = in_channels

        # Encoder — in_channel for SA = 3 (xyz_norm_local) + feature_dim
        self.sa1 = _SetAbstraction(1024, 0.1, 32, 3 + in_channels, [32, 32, 64])
        self.sa2 = _SetAbstraction(256,  0.2, 32, 3 + 64,          [64, 64, 128])
        self.sa3 = _SetAbstraction(64,   0.4, 32, 3 + 128,         [128, 128, 256])
        self.sa4 = _SetAbstraction(16,   0.8, 32, 3 + 256,         [256, 256, 512])

        # Decoder
        self.fp4 = _FeaturePropagation(512 + 256, [256, 256])
        self.fp3 = _FeaturePropagation(256 + 128, [256, 256])
        self.fp2 = _FeaturePropagation(256 + 64,  [256, 128])
        self.fp1 = _FeaturePropagation(128 + in_channels, [128, 128, 128])

        # Classification head
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1   = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, x):
        """
        x : (B, C_total, N)
            First 3 channels = XYZ.
            Remaining channels = features (rgb_norm + local_xyz, etc.)
        """
        # Split xyz and features
        xyz      = x[:, :3, :].permute(0, 2, 1)           # (B, N, 3)
        features = x[:, 3:3 + self.in_channels, :].permute(0, 2, 1)  # (B, N, C)

        l1_xyz, l1_pts = self.sa1(xyz, features)
        l2_xyz, l2_pts = self.sa2(l1_xyz, l1_pts)
        l3_xyz, l3_pts = self.sa3(l2_xyz, l2_pts)
        l4_xyz, l4_pts = self.sa4(l3_xyz, l3_pts)

        l3_pts = self.fp4(l3_xyz, l4_xyz, l3_pts, l4_pts)
        l2_pts = self.fp2(l2_xyz, l3_xyz, l2_pts, l3_pts)   # note: reuse fp2 slot name
        l1_pts = self.fp2(l1_xyz, l2_xyz, l1_pts, l2_pts)   # intentional: same dims
        l0_pts = self.fp1(xyz,    l1_xyz, features, l1_pts)

        out = l0_pts.permute(0, 2, 1)                       # (B, 128, N)
        out = self.drop1(F.relu(self.bn1(self.conv1(out))))
        out = self.conv2(out)                               # (B, num_classes, N)
        out = F.log_softmax(out, dim=1).permute(0, 2, 1)   # (B, N, num_classes)
        return out, None


# Rebuild fp layers correctly so dimensions match
class _MEPSegModelFixed(nn.Module):
    """Corrected version with proper FP layer dimensions."""

    def __init__(self, num_classes: int = 8, in_channels: int = 6):
        super().__init__()
        self.in_channels = in_channels

        self.sa1 = _SetAbstraction(1024, 0.1, 32, 3 + in_channels, [32, 32, 64])
        self.sa2 = _SetAbstraction(256,  0.2, 32, 3 + 64,          [64, 64, 128])
        self.sa3 = _SetAbstraction(64,   0.4, 32, 3 + 128,         [128, 128, 256])
        self.sa4 = _SetAbstraction(16,   0.8, 32, 3 + 256,         [256, 256, 512])

        self.fp4 = _FeaturePropagation(512 + 256, [256, 256])
        self.fp3 = _FeaturePropagation(256 + 128, [256, 256])
        self.fp2 = _FeaturePropagation(256 + 64,  [256, 128])
        self.fp1 = _FeaturePropagation(128 + in_channels, [128, 128, 128])

        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1   = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, x):
        xyz      = x[:, :3, :].permute(0, 2, 1)
        features = x[:, 3:3 + self.in_channels, :].permute(0, 2, 1)

        l1_xyz, l1_pts = self.sa1(xyz, features)
        l2_xyz, l2_pts = self.sa2(l1_xyz, l1_pts)
        l3_xyz, l3_pts = self.sa3(l2_xyz, l2_pts)
        l4_xyz, l4_pts = self.sa4(l3_xyz, l3_pts)

        l3_pts = self.fp4(l3_xyz, l4_xyz, l3_pts, l4_pts)
        l2_pts = self.fp3(l2_xyz, l3_xyz, l2_pts, l3_pts)
        l1_pts = self.fp2(l1_xyz, l2_xyz, l1_pts, l2_pts)
        l0_pts = self.fp1(xyz,    l1_xyz, features, l1_pts)

        out = l0_pts.permute(0, 2, 1)
        out = self.drop1(F.relu(self.bn1(self.conv1(out))))
        out = self.conv2(out)
        out = F.log_softmax(out, dim=1).permute(0, 2, 1)
        return out, None


def get_model(num_classes: int = 8, in_channels: int = 6) -> _MEPSegModelFixed:
    """
    Factory function — mirrors the server.py import pattern:

        from models.mep_sem_seg import get_model as get_mep_model
        model = get_mep_model(num_classes=8, in_channels=6)
    """
    return _MEPSegModelFixed(num_classes=num_classes, in_channels=in_channels)


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    for nc in (8, 2, 4):
        m = get_model(num_classes=nc, in_channels=6)
        m.eval()
        dummy = torch.randn(1, 9, 512)   # (B, C_total=xyz+rgb+local, N)
        with torch.no_grad():
            out, _ = m(dummy)
        assert out.shape == (1, 512, nc), f"Bad shape {out.shape}"
        print(f"  num_classes={nc}: output {out.shape} ✓")

    total = sum(p.numel() for p in get_model().parameters())
    print(f"\nParameters: {total:,}")
    print("mep_sem_seg.py OK")
