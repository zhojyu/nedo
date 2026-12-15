"""Offline, fixed-boundary untangling of tetrahedral deformations."""

import math
from dataclasses import dataclass

import torch

from .model import Model


@dataclass(frozen=True)
class TetQuality:
    volume_ratio: torch.Tensor  # signed current volume / positive rest volume
    mean_ratio: torch.Tensor  # signed shape quality, +1 for a regular tetrahedron


def _six_volume(corners):
    # The polynomial also has a useful gradient at a coplanar (rank-two) cell.
    a, b, c = (corners[:, 1:] - corners[:, :1]).unbind(1)
    return (a * torch.linalg.cross(b, c)).sum(-1)


def _check(model, positions):
    if model.tets is None or model.tet_volume is None or not len(model.tets):
        raise ValueError("expected a non-empty tetrahedral model")
    if positions.shape != model.rest.shape or positions.device != model.rest.device:
        raise ValueError("positions must match the shape and device of model.rest")
    if not positions.is_floating_point() or not torch.isfinite(positions).all():
        raise ValueError("expected finite floating-point positions")
    if not torch.isfinite(model.tet_volume).all() or (model.tet_volume <= 0).any():
        raise ValueError("expected finite positive rest volumes")


@torch.no_grad()
def tet_quality(model: Model, positions: torch.Tensor) -> TetQuality:
    """Per-cell signed volume and shape metrics in model.tets order."""
    _check(model, positions)
    corners = positions.double()[model.tets]
    det = _six_volume(corners)
    # Sum of six squared edge lengths = 4 times the sum of squared centroid distances.
    edges_sq = 4 * (corners - corners.mean(1, keepdim=True)).square().sum((1, 2))
    shape = 12 * det.sign() * (det.abs() / 2).pow(2 / 3)
    mean_ratio = torch.where(edges_sq > 0, shape / edges_sq, 0.0)
    return TetQuality(det / (6 * model.tet_volume.double()), mean_ratio)


@torch.no_grad()
def untangle_tets(model: Model, positions: torch.Tensor, *, target=0.2, max_iter=100) -> torch.Tensor:
    """Return a detached copy, keeping boundary and pinned positions exactly fixed.

    Minimize squared deficits below a soft volume-ratio target. Already positive
    meshes are unchanged. Raise RuntimeError if any nonpositive cells remain;
    positivity is a local condition, not a global intersection test.
    """
    _check(model, positions)
    if not math.isfinite(target) or target <= 0 or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("expected a positive target and a positive integer max_iter")

    result = positions.clone()
    x = positions.double()
    tets = model.tets
    det = _six_volume(x[tets])
    if not torch.isfinite(det).all():
        raise ValueError("non-finite tetrahedral volumes")
    invalid = det <= 0
    if not invalid.any():
        return result

    fixed = model.pinned.clone()
    fixed[model.faces.flatten()] = True
    if fixed[tets[invalid]].all(dim=1).any():
        raise RuntimeError("a nonpositive tetrahedron has only fixed vertices")

    free = (~fixed).nonzero().flatten()
    rest_det = 6 * model.tet_volume.double()
    # Optimize dimensionless offsets so stopping tolerances are independent of units.
    scale = rest_det.mean().pow(1 / 3)
    offset = torch.zeros_like(x[free], requires_grad=True)
    optimizer = torch.optim.LBFGS([offset], max_iter=max_iter, history_size=10,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        candidate = x.index_add(0, free, scale * offset)
        ratio = _six_volume(candidate[tets]) / rest_det
        loss = (target - ratio).relu().square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    result[free] = (x[free] + scale * offset).to(result.dtype)
    # Verify after casting back: rounding can collapse a nearly flat tetrahedron.
    det = _six_volume(result.double()[tets])
    if not torch.isfinite(det).all() or (det <= 0).any():
        raise RuntimeError("failed to obtain positive tetrahedra with the given constraints")
    return result
