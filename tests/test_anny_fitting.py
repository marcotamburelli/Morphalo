"""Regression tests for discrete matching and differentiable fitting."""

import numpy as np
import pytest
import torch

from morphalo.nodes.modeling3d.utils.anny_body_fitting import fit_body, project_vertices
from morphalo.nodes.modeling3d.utils.anny_model import (
    AnnyAnthropometry, AnnyBody, AnnyCamera, AnnyPose,
)
from morphalo.nodes.modeling3d.utils.local_chamfer import LocalChamfer
from morphalo.nodes.modeling3d.utils.pointmap_pyramid import build_pointmap_pyramid
from morphalo.nodes.modeling3d.utils.voxel_visibility import (
    estimate_visibility_grid, select_visible_vertices,
)


@pytest.mark.parametrize('resolution', [1, 16, 256])
def test_local_pairs_and_gradients(resolution):
    rng = np.random.default_rng(42)
    points = rng.random((100, 3))
    level, = build_pointmap_pyramid(points, (resolution,))
    vertices = torch.tensor(rng.uniform(-.1, 1.1, (80, 3)), requires_grad=True)
    match = LocalChamfer(level, vertices)

    # Independent exhaustive reference with the same neighbourhood restriction.
    a = np.floor((vertices.detach().numpy() - level.origin) / level.cell_size)
    b = np.repeat(level.cells, np.diff(level.offsets), axis=0)
    local = torch.from_numpy(np.abs(a[:, None] - b).max(-1) <= 1)
    distances = (vertices[:, None] - match.points).square().sum(-1)
    restricted = distances.masked_fill(~local, torch.inf)
    expected = sum(torch.where(local.any(axis), restricted.min(axis).values,
                               distances.min(axis).values).mean() for axis in (0, 1))
    actual = match(vertices)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, vertices)[0],
                               torch.autograd.grad(expected, vertices)[0])


def test_empty_neighbourhood_and_upper_face():
    level, = build_pointmap_pyramid(np.array([[0., 0., 0.], [1., 0., 0.]]), (16,))
    v = torch.tensor([[1., 0., 0.]])
    match = LocalChamfer(level, v)
    assert match(v).item() == .5
    assert match(v + 10).isfinite()
    with pytest.raises(ValueError):
        match(v[:0])


def test_body_refinement_on_translated_surface():
    anny = pytest.importorskip('anny')
    model = anny.Anny(rig='anny', topology='anny', phenotypes='all',
                      local_changes='default', pose_parameterization='local-bone').float().eval()
    camera = AnnyCamera(640, 640, 700., 700., 320., 320., (0., 0., 3.))
    body = AnnyBody(AnnyAnthropometry(), AnnyPose(), camera)
    original = body.to_dict()

    def project(current):
        output = model(**current.to_model_kwargs(model))
        root = output['bone_poses'][0, model.bone_labels.index('root'), :3, 3]
        return project_vertices(output['vertices'][0], root, current.camera)

    xyz, uv = project(body)
    grid = estimate_visibility_grid(uv, xyz[:, 2], model.get_triangular_faces(),
                                    image_size=(640, 640), focal_px=camera.fx)
    visible = xyz[select_visible_vertices(uv, xyz[:, 2], grid)]
    target = visible.detach().numpy() + np.array([.04, 0., 0.], dtype=np.float32)
    pyramid = build_pointmap_pyramid(target)
    measure = LocalChamfer(pyramid[-1], visible)
    records = []
    fitted = fit_body(model, body, grid, pyramid, diagnostics=records)
    assert len(records) == 13
    assert fitted.camera.translation[2] == camera.translation[2]
    assert len({r['pointmap_reference_z'] for r in records}) == 1
    for row in records:
        level = next(l for l in pyramid if l.resolution == row['resolution'])
        assert row['voxel_depth'] == pytest.approx(level.cell_size * row['pointmap_scale'])
    for previous, current in zip(records, records[1:]):
        if current['phase'] in ('P2', 'P4'):
            for key in ('pointmap_scale', 'pointmap_translation'):
                assert current[key] == previous[key]
    for row in records:
        assert row['final_coverage'] >= row['peak_coverage'] - .005
        assert row['visible_vertices'] > 0
        assert row['supplementary_vertices'] >= 0
    for i in (3, 6, 10, 12):
        assert records[i]['next_coverage'] is None
        assert not records[i]['forced_advance']
    refined, uv = project(fitted)
    mask = select_visible_vertices(uv, refined[:, 2], grid)
    assert measure(refined[mask]) < measure(visible)
    assert body.to_dict() == original
    assert fitted.anthropometry.phenotypes['age'] == .5
    assert fitted.camera.fx == camera.fx
    assert fitted.camera.translation[0] > 0.
    assert AnnyBody.from_dict(fitted.to_dict()) == fitted


def test_surface_joint_activation():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import (
        _joint_group, _surface_rates,
    )

    for name in ('neck01', 'neck02', 'neck03', 'head', 'wrist.L', 'wrist.R',
                 'foot.L', 'foot.R', 'spine01', 'upperarm01.L', 'lowerleg01.R'):
        assert _joint_group(name) in _surface_rates('P2', 0, 1.)
    for name in ('finger1-1.L', 'finger5-3.R', 'toe1-2.R', 'toe5-3.L'):
        assert _joint_group(name) == 'digits'
    assert _joint_group('root') == 'root'
    assert _joint_group('metacarpal1.R') is None
    assert _joint_group('upperarm02.L') is None


def test_surface_schedule():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import (
        _PASSES, _POSE_GROUPS, _SHAPE_GROUPS, _surface_rates,
    )

    labels = [k for *_, names in _SHAPE_GROUPS.values() for k in names]
    assert len(labels) == len(set(labels)) == 111
    assert set(labels).isdisjoint({
        'height', 'age', 'hip-trans-forward', 'torso-trans-out',
        'neck-double-incr', 'bulge-incr', 'stomach-pregnant-incr',
    })
    for phase, levels, tolerances, *_ in _PASSES:
        assert len(levels) == len(tolerances)
        for column in range(len(levels)):
            rates = _surface_rates(phase, column, 1.)
            if phase in ('P1', 'P3'):
                assert rates.keys().isdisjoint(_POSE_GROUPS)
            if phase == 'P2':
                assert rates.keys().isdisjoint(_SHAPE_GROUPS)
            assert ('digits' in rates) == (phase == 'P4')
            for name in ('pointmap_scale', 'pointmap_translation'):
                assert (name in rates) == (phase in ('P1', 'P3'))
    assert _surface_rates('P1', 0, 1.) == {
        'G': .003, 'V': .0025, 'pointmap_scale': .003, 'pointmap_translation': .001,
    }
    assert _surface_rates('P4', 1, 1.)['digits'] == .0015
    assert 'N_depth' not in _surface_rates('P3', 2, 1.)
    assert 'N_depth' in _surface_rates('P3', 3, 1.)


def test_paired_increments_preserve_asymmetry_and_bounds():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import _shape_parameters

    groups, bounds, expand = _shape_parameters(
        ['height', 'r-leg-valgus-incr', 'l-leg-valgus-incr'],
        torch.tensor([.5, .9, -.8]), 1,
    )
    x = groups['K'].requires_grad_()
    expand().sum().backward()
    assert x.grad.item() == 2.
    with torch.no_grad():
        x.fill_(1.).clamp_(*bounds['K'])
        assert expand().tolist() == pytest.approx([0., .1, .1])
        x.fill_(-1.).clamp_(*bounds['K'])
        assert expand().tolist() == pytest.approx([0., -.2, -.2])


def test_plateau_restarts_and_restores_best():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import _optimize_level

    x = torch.zeros((), requires_grad=True)

    def evaluate():
        loss = (x - .1).square()
        return loss, {'total': loss.item()}

    report = _optimize_level({'x': x}, {'x': 4.}, evaluate, lambda: None,
                             minimum=2, budget=20, patience=1, tolerance=.001)
    assert report['stop_reason'] == 'plateau'
    assert report['reductions'] == 3
    assert report['updates'] == 5
    assert report['best_step'] == 0
    assert x.item() == 0.


def test_front_support_expands_only_the_same_voxel():
    level, = build_pointmap_pyramid(np.array([[0., 0., 0.], [1., 0., 0.]]), (16,))
    # Cell 1 sees the observation in cell 0. Cell 0 has no visible seed.
    x = torch.tensor([.07, .08, .03, .5, .51], requires_grad=True)
    vertices = torch.stack((x, x * 0, x * 0), dim=1)
    visible = torch.tensor([True, False, False, True, False])
    match = LocalChamfer(level, vertices)
    selected, coverage = match.select_surface(vertices, visible)
    assert selected.tolist() == [True, True, False, True, False]
    assert coverage.item() == match.coverage(vertices[visible]).item() == .5
    match(vertices[selected], visible=visible[selected]).backward()
    assert x.grad[1] > 0
    assert x.grad[2] == x.grad[4] == 0


def test_reverse_fallback_cannot_pull_hidden_vertices():
    level, = build_pointmap_pyramid(np.array([[0., 0., 0.], [1., 0., 0.]]), (16,))
    v = torch.tensor([[.01, 0., 0.], [.05, 0., 0.]])
    match = LocalChamfer(level, v)
    selected, _ = match.select_surface(v, torch.tensor([True, False]))
    assert selected.all()
    # The distant point at 1 must match .01 even though .05 is closer.
    loss = match(v, visible=torch.tensor([True, False]))
    assert loss.item() == pytest.approx((.01**2 + .05**2 + .01**2 + .99**2) / 2)


def _coverage_run(rows, minimum=1):
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import _optimize_level

    x = torch.zeros((), requires_grad=True)
    stream = iter(rows)

    def evaluate():
        total, coverage, following = next(stream)
        return x + total, dict(total=total, coverage=coverage, next_coverage=following)

    report = _optimize_level({'x': x}, {'x': .1}, evaluate, lambda: None,
                             minimum=minimum, budget=len(rows) - 1,
                             patience=20, tolerance=.001)
    return report, x.item()


def test_rising_coverage_floor_recovers_earlier_candidate():
    report, x = _coverage_run([(1., .90, None), (2., .904, None), (3., .908, None)])
    assert report['best_step'] == 1
    assert report['final_coverage'] == .904
    assert report['peak_coverage'] == .908
    assert not report['forced_advance']
    assert x == pytest.approx(-.1)


def test_next_coverage_uses_retained_body_and_minimum():
    report, _ = _coverage_run([(3., .95, .91), (2., .95, .92), (1., .95, .93)],
                              minimum=2)
    assert report['stop_reason'] == 'next_coverage'
    assert report['updates'] == 2
    report, _ = _coverage_run([(3., .95, .8), (1., .91, .99)])
    assert report['forced_advance']
    assert report['next_coverage'] == .8
    assert report['best_step'] == 0


def test_persistent_coverage_loss_rolls_back():
    # Each restart evaluates the restored state before the next update.
    good = (1., .96, None)
    bad = (.5, .9, None)
    report, x = _coverage_run(([good] + [bad] * 3) * 4 + [bad])
    assert report['stop_reason'] == 'coverage_drop'
    assert report['reductions'] == 3
    assert x == 0.


def test_pointmap_transform_reuses_grid_and_preserves_gradients():
    from morphalo.nodes.modeling3d.utils.local_chamfer import PointmapTransform

    level, = build_pointmap_pyramid(
        np.array([[0., 0., 2.], [1., 0., 2.5], [.5, .2, 2.75]]), (8,))
    reference = torch.tensor(2.5, dtype=torch.float64)
    original = LocalChamfer(level, reference)
    points = original.points.clone()
    params = torch.tensor([1.5, .0625], dtype=torch.float64, requires_grad=True)

    def evaluate(values):
        transform = PointmapTransform(reference, *values.unbind())
        current = original.transformed(transform)
        return current(vertices)

    transform = PointmapTransform(reference, *params.unbind())
    view = original.transformed(transform)
    assert view.keys is original.keys and view.offsets is original.offsets
    torch.testing.assert_close(view.points[:, :2], points[:, :2])
    torch.testing.assert_close(view.points[:, 2], 2.5625 + 1.5 * (points[:, 2] - 2.5))
    torch.testing.assert_close(view.side, reference.new_tensor([.125, .125, .1875]))
    assert torch.equal(view._cells(view.points), original._cells(points))
    assert view.coverage(view.points).item() == 1.
    vertices = view.points.detach() + reference.new_tensor([0., 0., .025])
    assert torch.autograd.gradcheck(evaluate, (params,))
    assert torch.all(torch.autograd.grad(evaluate(params), params)[0].abs() > 0)
    torch.testing.assert_close(original.points, points)


def test_depth_transform_changes_coverage_before_global_fallback():
    from morphalo.nodes.modeling3d.utils.local_chamfer import PointmapTransform

    level, = build_pointmap_pyramid(np.array([[0., 0., 3.], [1., 0., 3.]]), (16,))
    v = torch.tensor([[0., 0., 3.16]])
    match = LocalChamfer(level, v)
    adjusted = match.transformed(PointmapTransform(
        torch.tensor(3.), torch.tensor(1.5), torch.tensor(.06)))
    assert match.coverage(v).item() == 0.
    assert adjusted.coverage(v).item() == 1.
    assert adjusted(v) < match(v)
