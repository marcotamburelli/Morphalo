"""Bidirectional matching against one sparse pointmap level."""

from copy import copy
from dataclasses import dataclass

import torch

from .pointmap_pyramid import PointmapLevel


@dataclass(frozen=True)
class PointmapTransform:
    """
    Apply a global affine correction to camera-space depth only.

    Parameters
    ----------
    reference_z : torch.Tensor
        Fixed scalar pivot in aligned mesh units, shared across levels.
    depth_scale : torch.Tensor
        Positive scalar multiplying depth differences about the pivot.
    depth_translation : torch.Tensor
        Signed offset in mesh units. Positive values move observations
        away from the camera. XY are preserved in metric space, so the
        perspective projection can move slightly.

    Notes
    -----
    Apply once to the original aligned observation at each evaluation.
    The same map acts on the grid origin. Since the cell depth scales
    by the same positive factor, point-to-cell membership is invariant.
    """

    reference_z: torch.Tensor
    depth_scale: torch.Tensor
    depth_translation: torch.Tensor

    def transform_points(self, points: torch.Tensor) -> torch.Tensor:
        """Map an XYZ origin or an array of shape (..., 3) without mutation."""
        x, y, z = points.unbind(-1)
        
        # Write as a residual so the identity is exact even in float32.
        dz = (self.depth_scale - 1.) * (z - self.reference_z)
        
        return torch.stack((x, y, z + dz + self.depth_translation), dim=-1)

    def transform_cell_size(self, side: torch.Tensor) -> torch.Tensor:
        """Convert the original scalar side to physical XYZ cell dimensions."""
        return torch.stack((side, side, side * self.depth_scale))


class LocalChamfer:
    """
    Prepare a reusable neighbourhood index for one optimization level.

    Parameters
    ----------
    level : PointmapLevel
        Nonempty lexicographically sorted grid from build_pointmap_pyramid.
        Its XYZ samples must share the mesh camera frame and distance units.
    reference : torch.Tensor
        Supplies the fitting device and floating-point precision.

    Notes
    -----
    Only occupied cells are stored. Match each visible vertex against its
    own voxel and the 26 neighbours. Reverse matching reuses those same
    pairs. A local minimum may differ from the global nearest neighbour.
    """

    def __init__(self, level: PointmapLevel, reference: torch.Tensor):
        self.points = reference.new_tensor(level.points)

        if not len(self.points) or level.cell_size <= 0:
            raise ValueError(
                'Expected a nonempty pointmap and positive voxel side.')

        self.origin = reference.new_tensor(level.origin)
        self.side = reference.new_tensor(level.cell_size)
        self.size = level.resolution
        self.offsets = torch.as_tensor(
            level.offsets, device=reference.device, dtype=torch.long)
        cells = torch.as_tensor(
            level.cells, device=reference.device, dtype=torch.long)
        self.keys = self._pack(cells)
        axis = torch.arange(-1, 2, device=reference.device)
        self.neighbours = torch.cartesian_prod(axis, axis, axis)

    def transformed(self, transform: PointmapTransform) -> 'LocalChamfer':
        """
        Return a temporary metric view of this original sparse index.

        Keys, cell offsets and neighbour displacements are immutable and
        shared. Always start from the original index to avoid composing
        successive Adam updates. Keep the transformed samples attached to
        autograd for both Chamfer directions. Only the discrete lookup
        and selection operations run without gradients.
        """
        view = copy(self)
        view.points = transform.transform_points(self.points)
        view.origin = transform.transform_points(self.origin)
        view.side = transform.transform_cell_size(self.side)
        return view

    def _pack(self, cells: torch.Tensor) -> torch.Tensor:
        """Map valid XYZ cell coordinates to sorted integer keys."""
        x, y, z = cells.unbind(-1)

        return (x * self.size + y) * self.size + z

    @staticmethod
    def _nearest(source, target, i, j, distances, fallback=None):
        """Reduce candidate pairs by source index, resolving ties by target ID."""
        minimum = source.new_full((len(source),), torch.inf)
        minimum.scatter_reduce_(0, i, distances, reduce='amin')
        indices = i.new_full((len(source),), len(target))
        winners = torch.where(distances == minimum[i], j, len(target))
        indices.scatter_reduce_(0, i, winners, reduce='amin')

        # A displaced limb may have no local match. Preserve its gradient
        # with an exact search restricted to unmatched queries in blocks.
        missing = torch.where(indices == len(target))[0]

        if missing.numel():
            # Supplementary vertices may only attract local observations.
            pool = target if fallback is None else target[fallback]

            for rows in missing.split(256):
                d = torch.cdist(
                    source[rows], pool, compute_mode='donot_use_mm_for_euclid_dist')
                nearest = d.argmin(dim=1)
                indices[rows] = nearest if fallback is None else fallback[nearest]

        return indices

    @torch.no_grad()
    def _cells(self, vertices):
        """Use the same cell boundaries for selection and distance queries."""
        scaled = (vertices - self.origin) / self.side

        # The upper face belongs to the last cell. Do not clamp distant
        # vertices onto the grid as that would create spurious local pairs.
        return torch.floor(scaled).long() - (scaled == self.size).long()

    def _lookup(self, cells):
        """Return pointmap cell positions and the exact 27-cell hit mask."""
        neighbours = cells[:, None] + self.neighbours
        valid = ((neighbours >= 0) & (neighbours < self.size)).all(-1)
        keys = self._pack(neighbours)
        positions = torch.searchsorted(
            self.keys, keys).clamp_max(len(self.keys) - 1)
        return positions, valid & (self.keys[positions] == keys)

    @torch.no_grad()
    def coverage(self, front):
        """Return the fraction of front vertices with local support before fallback."""
        _, hits = self._lookup(self._cells(front))
        
        return hits.any(dim=1).float().mean()

    @torch.no_grad()
    def select_surface(self, vertices, visible):
        """
        Expand front-layer membership only inside supported mesh voxels.

        Parameters
        ----------
        vertices : torch.Tensor
            Full camera-space mesh in pointmap units, shaped (N, 3).
        visible : torch.Tensor
            Boolean z-buffer selection in the same vertex order.

        Returns
        -------
        selected : torch.Tensor
            Boolean union of the front layer and every vertex sharing
            a cell with a locally supported front vertex. Adjacent cells
            supply evidence but do not inherit membership.
        coverage : torch.Tensor
            Fraction of the nonempty front layer supported by observations
            in the same or adjacent cells. Hidden vertices never vote.
        """
        cells = self._cells(vertices)
        front = cells[visible]
        _, hits = self._lookup(front)
        supported = hits.any(dim=1)

        # A query one cell outside the bounding box can still match a
        # boundary observation. Pad the key space to avoid row wraparound.
        valid = ((cells >= -1) & (cells <= self.size)).all(-1)
        x, y, z = (cells + 1).unbind(-1)
        stride = self.size + 2
        keys = (x * stride + y) * stride + z
        active = keys[visible][supported]
        selected = visible | (valid & torch.isin(keys, active))

        return selected, supported.float().mean()

    @torch.no_grad()
    def _matches(self, vertices, fallback=None):
        """Find both sets of discrete correspondences without retaining a graph."""
        positions, hits = self._lookup(self._cells(vertices))
        rows, slots = torch.where(hits)
        occupied = positions[rows, slots]

        # Expand variable-length cell slices into flat pairs (i, j).
        # Each pair occurs once, even when adjacent search windows overlap.
        starts = self.offsets[occupied]
        lengths = self.offsets[occupied + 1] - starts
        groups = torch.repeat_interleave(lengths)
        i = rows[groups]
        j = torch.arange(len(i), device=i.device) + \
            (starts - lengths.cumsum(0) + lengths)[groups]
        distances = (vertices[i] - self.points[j]).square().sum(-1)

        return (
            self._nearest(vertices, self.points, i, j, distances),
            self._nearest(self.points, vertices, j, i, distances, fallback),
        )

    def __call__(self, vertices: torch.Tensor, *, visible=None) -> torch.Tensor:
        """
        Compute the sum of the two mean squared nearest-neighbour distances.

        Parameters
        ----------
        vertices : torch.Tensor
            Finite selected camera-space vertices (V, 3) with V > 0.
        visible : torch.Tensor, optional
            Boolean front mask restricted to the selected rows. Only the
            front can receive distant reverse matches. All additional
            rows must have local support by construction. Omit for a
            purely visible surface.

        Returns
        -------
        torch.Tensor
            Scalar in squared mesh units. Gradients flow through both sets
            of selected vertex coordinates with fixed indices for this step.
        """
        if not len(vertices):
            raise ValueError('Chamfer requires at least one visible vertex.')

        fallback = None if visible is None else torch.where(visible)[0]

        if fallback is not None and not len(fallback):
            raise ValueError('Chamfer requires a nonempty front layer.')

        observed, matched = self._matches(vertices, fallback)
        forward = (vertices - self.points[observed]).square().sum(-1)
        reverse = (vertices[matched] - self.points).square().sum(-1)

        return forward.mean() + reverse.mean()
