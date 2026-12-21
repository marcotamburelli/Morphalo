"""Bidirectional matching against one fixed, sparse pointmap level."""

import torch

from .pointmap_pyramid import PointmapLevel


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
        self.side = level.cell_size
        self.size = level.resolution
        self.offsets = torch.as_tensor(
            level.offsets, device=reference.device, dtype=torch.long)
        cells = torch.as_tensor(
            level.cells, device=reference.device, dtype=torch.long)
        self.keys = self._pack(cells)
        axis = torch.arange(-1, 2, device=reference.device)
        self.neighbours = torch.cartesian_prod(axis, axis, axis)

    def _pack(self, cells: torch.Tensor) -> torch.Tensor:
        """Map valid XYZ cell coordinates to sorted integer keys."""
        x, y, z = cells.unbind(-1)

        return (x * self.size + y) * self.size + z

    @staticmethod
    def _nearest(source, target, i, j, distances):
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
            for rows in missing.split(256):
                d = torch.cdist(
                    source[rows], target, compute_mode='donot_use_mm_for_euclid_dist')
                indices[rows] = d.argmin(dim=1)

        return indices

    @torch.no_grad()
    def _matches(self, vertices):
        """Find both sets of discrete correspondences without retaining a graph."""
        scaled = (vertices - self.origin) / self.side

        # The upper face belongs to the last cell. Do not clamp distant
        # vertices onto the grid as that would create spurious local pairs.
        cells = torch.floor(scaled).long() - (scaled == self.size).long()
        neighbours = cells[:, None] + self.neighbours
        valid = ((neighbours >= 0) & (neighbours < self.size)).all(-1)
        keys = self._pack(neighbours)
        positions = torch.searchsorted(
            self.keys, keys).clamp_max(len(self.keys) - 1)
        rows, slots = torch.where(valid & (self.keys[positions] == keys))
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
            self._nearest(self.points, vertices, j, i, distances),
        )

    def __call__(self, vertices: torch.Tensor) -> torch.Tensor:
        """
        Compute the sum of the two mean squared nearest-neighbour distances.

        Parameters
        ----------
        vertices : torch.Tensor
            Finite visible camera-space vertices (V, 3) with V > 0.

        Returns
        -------
        torch.Tensor
            Scalar in squared mesh units. Gradients flow through both sets
            of selected vertex coordinates with fixed indices for this step.
        """
        if not len(vertices):
            raise ValueError('Chamfer requires at least one visible vertex.')

        observed, matched = self._matches(vertices)
        forward = (vertices - self.points[observed]).square().sum(-1)
        reverse = (vertices[matched] - self.points).square().sum(-1)

        return forward.mean() + reverse.mean()
