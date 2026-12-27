"""Regression tests for discrete matching and differentiable fitting."""

import numpy as np
import pytest
import torch

from morphalo.nodes.modeling3d.utils import local_chamfer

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
@pytest.mark.parametrize('weight', [0., .25, 1.])
def test_local_pairs_and_gradients(resolution, weight, monkeypatch):
    monkeypatch.setattr(local_chamfer, 'REVERSE_CHAMFER_WEIGHT', weight)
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
    def mean(axis):
        return torch.where(local.any(axis), restricted.min(axis).values,
                           distances.min(axis).values).mean()

    expected = 2 * (mean(1) + weight * mean(0)) / (1 + weight)
    actual = match(vertices)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, vertices)[0],
                               torch.autograd.grad(expected, vertices)[0])


def test_empty_neighbourhood_and_upper_face(monkeypatch):
    monkeypatch.setattr(local_chamfer, 'REVERSE_CHAMFER_WEIGHT', 0.)
    level, = build_pointmap_pyramid(np.array([[0., 0., 0.], [1., 0., 0.]]), (16,))
    v = torch.tensor([[1., 0., 0.]])
    match = LocalChamfer(level, v)
    assert match(v).item() == 0.
    assert match(v + 10).isfinite()
    with pytest.raises(ValueError):
        match(v[:0])


@pytest.mark.parametrize('axis', [0, 2])
def test_body_refinement_on_translated_surface(monkeypatch, axis):
    from io import StringIO
    from functools import partial
    from tqdm import tqdm
    from morphalo.nodes.modeling3d.utils import anny_body_fitting as fitting

    monkeypatch.setattr(local_chamfer, 'REVERSE_CHAMFER_WEIGHT', 0.)
    stream = StringIO()
    monkeypatch.setattr(fitting, 'tqdm', partial(tqdm, file=stream))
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
    offset = np.eye(3)[axis] * .04
    target = visible.detach().numpy() + np.array(offset, dtype=np.float32)
    pyramid = build_pointmap_pyramid(target)
    measure = LocalChamfer(pyramid[-1], visible)
    records = []
    # Keep both constraints satisfied so only the translated cloud
    # supplies a gradient in this test. Camera Z is positive.
    # Track actual z-buffer and expansion calls across all 31 stages.
    # A pass must refresh both masks exactly once, even when P0 and P1
    # happen to end on grids with the same resolution.
    from unittest.mock import Mock

    visibility = Mock(wraps=fitting.select_visible_vertices)
    monkeypatch.setattr(fitting, 'select_visible_vertices', visibility)
    expansion = Mock(side_effect=LocalChamfer.select_surface)
    monkeypatch.setattr(LocalChamfer, 'select_surface',
                        lambda self, xyz, front: expansion(self, xyz, front))
    fitted = fit_body(model, body, grid, pyramid, diagnostics=records, max_iterations=2,
                      silhouette=np.ones((640, 640), dtype=bool),
                      depth=np.full((640, 640), .1, dtype=np.float32),
                      show_progress=True)
    for phase, count in [('P0', 16), ('P1', 3), ('P2', 12)]:
        assert any(f'Anny {phase}' in line and f'{count}/{count}' in line
                   for line in stream.getvalue().splitlines())
    assert 'G1 res=16 step=0/2' in stream.getvalue()
    assert visibility.call_count == expansion.call_count == 3
    for phase, finest in [('P0', 128), ('P1', 128), ('P2', 256)]:
        rows = [r for r in records if r['phase'] == phase]
        assert {r['selection_resolution'] for r in rows} == {finest}
        for stage in {r['stage'] for r in rows}:
            counts = {(r['visible_vertices'], r['supplementary_vertices'])
                      for r in rows if r['stage'] == stage}
            assert len(counts) == 1
    assert len(records) == 31
    assert [r['phase'] for r in records] == ['P0'] * 16 + ['P1'] * 3 + ['P2'] * 12
    assert records[0]['region'] == 'G0'
    assert records[16]['region'] == 'body'
    assert fitted.camera.translation[axis] > camera.translation[axis]
    assert tuple(records[-1]['root_translation']) == fitted.camera.translation
    # A new resolution resets rates, never the accepted phenotype.
    for previous, current in zip(records, records[1:]):
        if current['phase'] == 'P2':
            frozen = ['muscle', 'weight', 'proportions']
            if current['stage'] == 'G0':
                frozen.append('gender')
            for name in frozen:
                assert current['phenotype_values'][name] == previous['phenotype_values'][name]
                assert current['phenotype_delta'][name] == 0.
    assert records[-1]['phenotype_values']['gender'] == fitted.anthropometry.phenotypes['gender']
    for offset in (0, 4, 8, 12, 19, 23, 27):
        sweep = records[offset:offset + 4]
        assert [r['stage'] for r in sweep] == ['G0', 'G1', 'G2', 'G3']
        assert len({r['resolution'] for r in sweep}) == 1
        for previous, current in zip(sweep, sweep[1:]):
            rates = current['learning_rates']
            assert previous['learning_rates'].keys() <= rates.keys()
            assert rates['root'] == previous['learning_rates']['root'] * .5
            assert previous['reductions'] == 0
    for row in records:
        level = next(l for l in pyramid if l.resolution == row['resolution'])
        assert row['voxel_depth'] == pytest.approx(level.cell_size)
        for loss in (row['initial_loss'], row['best_loss']):
            assert set(loss) == {'total', 'chamfer', 'xy', 'z', 'orientation'}
            assert loss['orientation'] == 0.
            assert loss['total'] == loss['chamfer']
        assert row['best_loss']['total'] <= row['initial_loss']['total']
        assert row['visible_vertices'] > 0
        assert row['supplementary_vertices'] >= 0
    for i in set(range(31)) - {3, 7, 11, 16, 17, 22, 26}:
        assert records[i]['next_coverage'] is None
        assert not records[i]['forced_advance']
    refined, uv = project(fitted)
    mask = select_visible_vertices(uv, refined[:, 2], grid)
    assert measure(refined[mask]) < measure(visible)
    assert body.to_dict() == original
    assert fitted.anthropometry.phenotypes['age'] == .5
    assert fitted.camera.fx == camera.fx
    assert AnnyBody.from_dict(fitted.to_dict()) == fitted


def test_skinning_regions():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import _region_masks

    class Rig:
        bone_labels = ['upperleg01.L', 'upperleg02.L', 'lowerleg01.L']
        vertex_bone_indices = torch.tensor([[0, 1, 2], [0, 1, 2]])
        vertex_bone_weights = torch.tensor([[.3, .3, .4], [.2, .1, .7]])

    rig = Rig()
    masks = _region_masks(rig)
    assert masks is _region_masks(rig)
    assert masks['upperlegs'].tolist() == [True, False]
    assert masks['lowerlegs'].tolist() == [False, True]
    assert (torch.stack(list(masks.values())).sum(0) == 1).all()
    other = Rig()
    other.bone_labels = ['unknown', *rig.bone_labels[1:]]
    with pytest.raises(ValueError, match='Unmapped'):
        _region_masks(other)


def test_surface_schedule():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import (
        _PASSES, _REGIONS, _SHAPE_GROUPS, _surface_rates, _joint_group,
    )

    labels = [k for group in _SHAPE_GROUPS.values() for k in group.anny_params]
    assert len(labels) == len(set(labels)) == 111
    assert set(labels).isdisjoint({
        'height', 'age', 'hip-trans-forward', 'torso-trans-out',
        'neck-double-incr', 'bulge-incr', 'stomach-pregnant-incr',
    })
    for phase, levels, tolerances, *_ in _PASSES:
        assert len(levels) == len(tolerances)
        for res in levels:
            for region in (('body',) if phase == 'P1' else _REGIONS):
                rates = _surface_rates(phase, region, res, 1.)
                for key in rates.keys() & _SHAPE_GROUPS.keys():
                    assert region == 'body' or _SHAPE_GROUPS[key].region == region
                assert not any(key.startswith('pointmap') for key in rates)
                for group, owner in [('fingers', 'hands'), ('toes', 'feet')]:
                    assert (group in rates) == (phase == 'P2' and res >= 128 and region == owner)
    thigh = _surface_rates('P0', 'upperlegs', 16, 1.)
    assert _joint_group('upperleg01.L') in thigh
    assert _joint_group('lowerleg01.R') not in thigh
    assert _joint_group('upperarm02.L') is None
    assert _joint_group('upperarm01.L') == 'shoulders'
    assert _joint_group('clavicle.L') == _joint_group('shoulder01.R') == 'girdle'
    for phase, level in [('P0', 16), ('P1', 32), ('P2', 64)]:
        assert 'girdle' in _surface_rates(phase, 'body', level, 1.)
    assert _joint_group('metacarpal1.R') is None
    assert 'upperlegs.measure-thigh-circ' in thigh
    assert 'body.constitution' in _surface_rates('P1', 'body', 32, 1.)
    assert 'trunk.navel' not in _surface_rates('P2', 'trunk', 128, 1.)
    assert 'trunk.navel' in _surface_rates('P2', 'trunk', 256, 1.)


def test_gender_activation_and_decay():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import _stage_rates

    for stage in range(4):
        assert 'body.gender' not in _stage_rates('P0', stage, 128, 1.)
        assert 'body.gender' not in _stage_rates('P2', stage, 32, 1.)
    for resolution in (32, 64, 128):
        rates = _stage_rates('P1', 3, resolution, 1.)
        assert rates['body.gender'] == rates['body.constitution'] == .003
    for resolution in (64, 128, 256):
        for stage, rate in enumerate((None, .003, .0015, .00075)):
            rates = _stage_rates('P2', stage, resolution, 1.)
            assert rates.get('body.gender') == rate
            assert 'body.constitution' not in rates
            if stage == 1:
                assert 'wrists' not in rates and 'knees' not in rates
    assert _stage_rates('P2', 2, 128, .5)['body.gender'] == .00075


def test_lower_loss_wins_despite_lost_coverage():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import _optimize_level

    active = {k: torch.zeros((), requires_grad=True) for k in ('body', 'depth')}

    def evaluate():
        loss = sum((x - 1).square() for x in active.values())
        initial = active['depth'].item() == 0.
        return loss, dict(total=loss.item(),
                          coverage=1. if initial else .4)

    report = _optimize_level(active, dict.fromkeys(active, .1), evaluate,
                             lambda: None, 1, 1, 1, .001)
    assert report['best_step'] == 1
    assert report['peak_coverage'] == 1.
    assert report['final_coverage'] == .4
    assert all(x.item() > 0. for x in active.values())
    report = _optimize_level(active, dict.fromkeys(active, .1), lambda: None,
                             lambda: None, 1, 1, 1, .001)
    assert report['stop_reason'] == 'no_observations'


def test_regional_matching_excludes_distant_rows():
    level, = build_pointmap_pyramid(np.array([[0., 0., 0.], [1., 0., 0.]]), (16,))
    v = torch.tensor([[.07, 0., 0.], [.5, 0., 0.]], requires_grad=True)
    match = LocalChamfer(level, v)
    match.points.requires_grad_()
    assert not match.occupied(v).any()
    assert match.regional_loss(v[1:]) is None
    loss, mesh = match.regional_loss(v)
    assert mesh == 1
    assert loss.item() == pytest.approx(2 * .07**2)
    loss.backward()
    assert v.grad[0, 0] > 0 and match.points.grad[0, 0] < 0
    assert not v.grad[1].any() and not match.points.grad[1].any()


def test_paired_increments_preserve_asymmetry_and_bounds():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import _shape_parameters

    groups, bounds, expand = _shape_parameters(
        ['height', 'r-leg-valgus-incr', 'l-leg-valgus-incr'],
        torch.tensor([.5, .9, -.8]), 1,
    )
    x = groups['upperlegs.leg-valgus'].requires_grad_()
    expand().sum().backward()
    assert x.grad.item() == 2.
    with torch.no_grad():
        x.fill_(1.).clamp_(*bounds['upperlegs.leg-valgus'])
        assert expand().tolist() == pytest.approx([0., .1, .1])
        x.fill_(-1.).clamp_(*bounds['upperlegs.leg-valgus'])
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


def test_unused_observation_exerts_no_reverse_attraction(monkeypatch):
    monkeypatch.setattr(local_chamfer, 'REVERSE_CHAMFER_WEIGHT', 0.)
    level, = build_pointmap_pyramid(np.array([[0., 0., 0.], [1., 0., 0.]]), (16,))
    v = torch.tensor([[.01, 0., 0.], [.05, 0., 0.]])
    match = LocalChamfer(level, v)
    selected, _ = match.select_surface(v, torch.tensor([True, False]))
    assert selected.all()
    # Only the observation at zero is selected by these two mesh vertices.
    loss = match(v, visible=torch.tensor([True, False]))
    assert loss.item() == pytest.approx(.01**2 + .05**2)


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


def test_higher_coverage_cannot_evict_minimum_loss():
    report, x = _coverage_run([(1., .90, None), (2., .904, None), (3., .908, None)])
    assert report['best_step'] == 0
    assert report['final_coverage'] == .90
    assert report['peak_coverage'] == .908
    assert not report['forced_advance']
    assert x == 0.


def test_next_coverage_uses_retained_body_and_minimum():
    report, _ = _coverage_run([(3., .95, .91), (2., .95, .92), (1., .95, .93)],
                              minimum=2)
    assert report['stop_reason'] == 'next_coverage'
    assert report['updates'] == 2
    report, _ = _coverage_run([(3., .95, .8), (4., .91, .99)])
    assert report['forced_advance']
    assert report['next_coverage'] == .8
    assert report['best_step'] == 0


def test_falling_coverage_does_not_restart_or_stop():
    report, x = _coverage_run([(10. - i, 1. - i / 10, None) for i in range(8)])
    assert report['stop_reason'] == 'budget'
    assert report['reductions'] == 0
    assert x == pytest.approx(-.7)


def test_crop_containment_gradients():
    from morphalo.nodes.modeling3d.utils import anny_body_fitting as fitting

    camera = AnnyCamera(640, 640, 700., 700., 320., 320., (0., 0., 3.))
    mask = np.ones((8, 8), bool)
    mask[:, :3] = False
    depth = np.full(mask.shape, 3.)
    depth[4, 5] = np.nan
    xyz = torch.tensor([[0., 0., v] for v in (2., 2., 4., 2., 2.)], requires_grad=True)
    uv = torch.tensor([[10., 24.], [14., 24.], [14., 25.], [15., 24.], [21., 24.]],
                      requires_grad=True)
    evaluate = fitting._containment(mask, depth, (10, 20), camera, xyz, 2.)
    lateral, front = evaluate(xyz, uv)
    (lateral + front).backward()
    assert uv.grad[0, 0] < 0
    assert uv.grad[-1, 0] > 0
    assert xyz.grad[1, 2] < 0
    assert not xyz.grad[[0, 2, 3, 4]].any()


@pytest.mark.parametrize('region,stage,width,length', [
    ('upperarms', 1, 'vert', 'horiz'),
    ('lowerarms', 2, 'vert', 'horiz'),
    ('upperlegs', 1, 'horiz', 'vert'),
    ('lowerlegs', 2, 'horiz', 'vert'),
])
def test_anatomical_limb_axes(region, stage, width, length):
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import (
        _SHAPE_GROUPS, _stage_rates,
    )

    for role, axis in [('width', width), ('length', length), ('depth', 'depth')]:
        assert _SHAPE_GROUPS[f'{region}.{role}'].anny_params == tuple(
            f'{side}-{region[:-1]}-scale-{axis}-incr' for side in ('l', 'r')
        )

    for phase, level in [('P0', 16), ('P1', 32), ('P2', 64)]:
        if phase != 'P1':
            assert f'{region}.width' not in _stage_rates(phase, stage - 1, level, 1.)
        rates = _stage_rates(phase, stage, level, 1.)
        assert rates[f'{region}.width'] == pytest.approx(.005)
        if level < 64:
            assert f'{region}.depth' not in rates
            assert f'{region}.length' not in rates

        rates = _stage_rates(phase, stage, 64, 1.)
        assert rates[f'{region}.depth'] == pytest.approx(.00075)
        if phase == 'P2':
            assert f'{region}.length' not in rates
        else:
            assert rates[f'{region}.length'] == pytest.approx(.00075)


def test_trunk_width_schedule():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import (
        _SHAPE_GROUPS, _stage_rates,
    )

    for group, label in [
        ('trunk.hip-width', 'hip-scale-horiz-incr'),
        ('trunk.shoulder-width', 'measure-shoulder-dist-incr'),
        ('trunk.torso-width', 'torso-scale-horiz-incr'),
    ]:
        assert _SHAPE_GROUPS[group].anny_params == (label,)
        assert _stage_rates('P0', 0, 16, 1.)[group] == pytest.approx(.005)
        assert _stage_rates('P0', 1, 16, 1.)[group] == pytest.approx(.0025)
        assert _stage_rates('P1', 3, 32, 1.)[group] == pytest.approx(.005)
        assert _stage_rates('P2', 0, 64, 1.)[group] == pytest.approx(.00125)

    for phase in ('P1', 'P2'):
        rates = _stage_rates(phase, 0, 64, 1.)
        for group in ('hip-depth', 'torso-depth', 'circumferences'):
            assert rates[f'trunk.{group}'] == pytest.approx(.00125)
    assert 'trunk.torso-height' not in _stage_rates('P2', 0, 128, 1.)


def test_shape_group_rates_are_independent_of_phase_order():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import PhaseRate, ShapeGroup

    group = ShapeGroup(
        region='trunk',
        learning_rate=0.005,
        phases={'P2': PhaseRate(64, multiplier=0.1), 'P0': PhaseRate(32)},
        anny_params=('hip-scale-horiz-incr',),
    )
    assert group.rate('P0', 16) is None
    assert group.rate('P0', 32) == pytest.approx(0.005)
    assert group.rate('P1', 128) is None
    assert group.rate('P2', 32) is None
    for resolution in (64, 128, 256):
        assert group.rate('P2', resolution, scale=0.5) == pytest.approx(0.00025)


def test_shape_group_rejects_misspelled_phase():
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import PhaseRate, ShapeGroup

    with pytest.raises(ValueError, match='P20'):
        ShapeGroup('trunk', 0.005, {'P20': PhaseRate(64)}, ('hip-scale-horiz-incr',))


@pytest.mark.parametrize('resolution, multiplier', [
    (-64, 1.), (0, 1.), (32, 0.), (32, -0.1), (32, float('nan')), (32, float('inf')),
])
def test_phase_rate_rejects_invalid_settings(resolution, multiplier):
    from morphalo.nodes.modeling3d.utils.anny_body_fitting import PhaseRate

    with pytest.raises(ValueError):
        PhaseRate(resolution, multiplier=multiplier)
