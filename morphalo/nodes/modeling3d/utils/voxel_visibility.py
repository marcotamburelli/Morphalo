"""Approximate camera visibility for projected mesh vertices in PyTorch."""

from dataclasses import dataclass
from math import ceil, isfinite

import torch


@dataclass(frozen=True)
class VisibilityGrid:
    """
    Fixed discretization of a pinhole camera's image and depth axes.

    Parameters
    ----------
    width, height : int
        Frame dimensions in pixels. Use the same frame throughout fitting.
    cell_px : int
        Side of a square projected cell in pixels.
    cell_depth : float
        Thickness of every depth layer in camera-space distance units.

    Notes
    -----
    The grid starts at (u, v, Z) = (0, 0, 0). All columns share the same
    depth boundaries. Under perspective projection, a cell widens in
    physical space as depth increases. It is approximately cubic only
    near the reference depth for a square-pixel camera.
    """

    width: int
    height: int
    cell_px: int
    cell_depth: float

    def __post_init__(self) -> None:
        for value in (self.width, self.height, self.cell_px):
            if type(value) is not int or value < 1:
                raise ValueError(
                    'Frame and cell dimensions must be positive integers.'
                )

        if not isfinite(self.cell_depth) or self.cell_depth <= 0:
            raise ValueError('Expected positive finite voxel thickness.')


def _valid_projection(uv: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Return one flag per vertex, excluding invalid and nonpositive depths."""
    if uv.ndim != 2 or uv.shape[1] != 2 or z.shape != uv.shape[:1]:
        raise ValueError('Expected uv shaped (V, 2) and z shaped (V,).')

    if uv.device != z.device or not (uv.is_floating_point() and z.is_floating_point()):
        raise ValueError(
            'Expected floating-point coordinates on the same device.')

    return torch.isfinite(uv).all(dim=1) & torch.isfinite(z) & (z > 0)


@torch.no_grad()
def estimate_visibility_grid(
    uv: torch.Tensor,
    z: torch.Tensor,
    faces: torch.Tensor,
    *,
    image_size: tuple[int, int],
    focal_px: float,
    margin: float = 1.0,
) -> VisibilityGrid:
    """
    Estimate voxel dimensions once from the initially posed mesh.

    Parameters
    ----------
    uv : torch.Tensor
        Projected vertex positions (V, 2) in pixels, ordered as (u, v).
    z : torch.Tensor
        Camera-space depths (V,), increasing away from the observer.
    faces : torch.Tensor
        Integer triangle indices (F, 3), e.g. model.get_triangular_faces().
    image_size : tuple of int
        Width and height of the projection frame in pixels.
    focal_px : float
        Shared horizontal and vertical focal length in pixels.
    margin : float, optional
        Positive multiplier applied to the longest projected edge before
        rounding upwards. The default uses the edge length directly.

    Returns
    -------
    VisibilityGrid
        Reuse this grid while recomputing visibility at each fitting step.

    Notes
    -----
    Include off-frame edges to keep the scale independent of crop clipping.
    A single unusually long edge can produce coarse cells. This heuristic
    cannot guarantee that every occluding surface contributes a vertex.
    """
    valid = _valid_projection(uv, z)

    if not all(isfinite(x) and x > 0 for x in (margin, focal_px)):
        raise ValueError('Expected positive finite margin and focal length.')

    if (faces.ndim != 2 or faces.shape[1] != 3 or not faces.numel()
            or faces.dtype not in (torch.int32, torch.int64)):
        raise ValueError('Expected a nonempty integer triangle array (F, 3).')

    faces = faces.to(device=uv.device, dtype=torch.long)

    if ((faces < 0) | (faces >= len(z))).any():
        raise ValueError('Triangle vertex index outside the mesh.')

    # Compare each triangle corner with its cyclic successor. Shared edges
    # occur twice, which cannot change the maximum. No adjacency search or
    # deduplication is necessary, and no triangle interiors are rasterized.
    corners = uv.float()[faces]
    ok = valid[faces]
    lengths = torch.linalg.vector_norm(corners - corners.roll(-1, 1), dim=-1)
    longest = lengths.masked_fill(~(ok & ok.roll(-1, 1)), 0.).amax().item()

    if not isfinite(longest) or longest <= 0:
        raise ValueError(
            'No usable projected edge for visibility calibration.'
        )

    # Pinhole magnification is f / Z pixels per mesh unit. Invert it at
    # the median depth to obtain one common thickness in mesh units.
    cell_px = max(1, ceil(margin * longest))
    reference_z = z[valid].float().median().item()

    return VisibilityGrid(*image_size, cell_px, cell_px * reference_z / focal_px)


@torch.no_grad()
def select_visible_vertices(
    uv: torch.Tensor,
    z: torch.Tensor,
    grid: VisibilityGrid,
) -> torch.Tensor:
    """
    Select all vertices in the nearest occupied depth layer of each column.

    Parameters
    ----------
    uv : torch.Tensor
        Current projected vertex positions (V, 2) in the grid's pixel frame.
    z : torch.Tensor
        Current camera-space depths (V,), positive in front of the camera.
    grid : VisibilityGrid
        Fixed grid estimated from the initial projection.

    Returns
    -------
    torch.Tensor
        Boolean mask (V,) on the input device, preserving vertex order.
        Nonfinite, behind-camera and off-frame samples are always excluded.

    Notes
    -----
    Recompute this discrete mask for every new pose or camera. Apply it
    outside no_grad to the original floating-point coordinates for the
    depth loss. Gradients flow through those coordinates while membership
    remains fixed for the current backward pass.

    A voxel can contain several visible samples and some hidden samples.
    Empty foreground cells can expose points behind a sparsely sampled
    surface. Keep silhouette constraints independent of this mask.
    """
    valid = _valid_projection(uv, z)
    u, v = uv.unbind(dim=1)
    valid &= (u >= 0) & (u < grid.width) & (v >= 0) & (v < grid.height)

    # Round up so that a partial cell on the right or bottom is retained.
    size = grid.cell_px
    cols = (grid.width + size - 1) // size
    rows = (grid.height + size - 1) // size

    # Route invalid samples to a harmless index with infinite depth.
    # This avoids converting NaNs to indices or compacting the vertex
    # array into a dynamically sized tensor at every optimization step.
    xy = uv.float().masked_fill(~valid[:, None], 0.)
    i, j = torch.floor(xy / size).long().unbind(dim=1)
    column = j * cols + i

    # Quantize BEFORE reducing. For example, Z=2.01 and Z=2.03 share
    # layer 20 at thickness 0.1. Both survive if that layer is nearest.
    # Floating-point layer IDs allow +inf as the empty-column sentinel.
    layer = torch.floor(
        z.float() / grid.cell_depth).masked_fill(~valid, torch.inf)
    nearest = layer.new_full((rows * cols,), torch.inf)
    nearest.scatter_reduce_(0, column, layer, reduce='amin')

    # Equality selects the complete front voxel, including ties. No dense
    # 3D allocation or explicit reconstruction of its far plane is needed.
    return valid & (layer == nearest[column])
