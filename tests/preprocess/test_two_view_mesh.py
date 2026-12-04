import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from morphalo.dag import DAG
from morphalo.dag.validation import validate_dag
from morphalo.nodes.file_image import FileImage
from morphalo.nodes.preprocess import two_view_mesh
from morphalo.nodes.preprocess.utils.two_view_geometry import (
    join_surfaces, read_mesh_template, triangulate_view,
)


def test_uneven_seam_sampling_closes_contiguous_border_and_rounds_surfaces():
    rgb = np.zeros((48, 40, 3), dtype=np.uint8)
    rgb[8:38, 12:28] = (200, 80, 120)
    rgb[5:8, 12:28] = (0, 0, 255)
    depth = np.ones(rgb.shape[:2])
    front, back = [
        triangulate_view(
            read_mesh_template(rgb, side),
            depth,
            side=side,
            frame=(40, 48),
            registration=(1, np.zeros(2)),
            sample_step=step,
            thickness=0.1,
            relief=0,
        )
        for side, step in (('front', 2), ('back', 3))
    ]
    assert len(front.seam_edges) != len(back.seam_edges)

    vertices, triangles, _, _, bridge_count = join_surfaces(
        front, back, tolerance=0.09, bend_width=0.2,
    )
    assert bridge_count == len(front.seam_edges) + len(back.seam_edges)
    seam_vertices = np.unique(triangles[-bridge_count:])
    assert np.abs(vertices[seam_vertices, 2]).max() < 0.01
    assert np.abs(vertices[:, 2]).max() == pytest.approx(0.05)

    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    edge_keys, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    joined_edges = set(map(tuple, edge_keys[counts == 2]))
    for surface, offset in ((front, 0), (back, len(front.vertices))):
        assert set(map(tuple, np.sort(surface.seam_edges + offset, axis=1))) <= joined_edges


@pytest.mark.parametrize('back_seam', [True, False])
def test_two_view_mesh_wiring_landmarks_and_bilateral_seams(tmp_path, monkeypatch, back_seam):
    def make_template(name, color, seam):
        rgb = np.zeros((48, 40, 3), dtype=np.uint8)
        rgb[8:32, 12:28] = color
        rgb[33:42, 4:11] = (255, 255, 255)
        rgb[20:22, 18:20] = (0, 255, 0)
        rgb[35:37, 7:9] = (0, 255, 0)
        if seam:
            rgb[5:8, 12:28] = (0, 0, 255)
            rgb[7, 12:28] = (40, 32, 220)
        path = tmp_path / f'{name}.png'
        Image.fromarray(rgb).save(path)
        return path

    front_color, back_color = (200, 80, 120), (180, 90, 130)
    front_path = make_template('front', front_color, True)
    back_path = make_template('back', back_color, back_seam)
    seen_colors = []

    def infer_pil(image, *, output_type):
        assert output_type == 'numpy'
        rgb = np.asarray(image)
        assert tuple(rgb[6, 20]) == (0, 0, 0)
        assert tuple(rgb[7, 20]) == (0, 0, 0)
        assert tuple(rgb[20, 18]) == tuple(rgb[17, 18])
        seen_colors.append(tuple(rgb[17, 18]))
        return np.broadcast_to(np.linspace(1.0, 2.0, image.width), (image.height, image.width))

    def build_annotator(kind, device):
        assert (kind, device) == ('depth_zoe', 'cpu')
        return SimpleNamespace(model=SimpleNamespace(infer_pil=infer_pil))

    monkeypatch.setattr(two_view_mesh, 'build_aux_annotator', build_annotator)
    with DAG('mesh_test', out_dir=tmp_path) as dag:
        front = FileImage(name='front', path=front_path)
        back = FileImage(name='back', path=back_path)
        mesh = two_view_mesh.TwoViewMesh(name='mesh', spec={
            'model': {'device': 'cpu'},
            'params': {'sample_step': 2},
            'debug': {'save_debug': back_seam},
        })
        front >> mesh
        back >> mesh.back()

    validate_dag(dag)
    assert {edge.input_id for edge in dag.edges} == {'default', 'back'}
    result = mesh.run(tmp_path, {
        'default': {'image': front_path},
        'back': {'image': back_path},
    })
    assert seen_colors == [front_color, back_color]
    assert (result['geometry']['seam_triangles'] > 0) == back_seam

    for side, direction in [('front', 1), ('back', -1)]:
        landmarks = result['landmarks'][side]
        assert landmarks['marker_1']['pixel_xy'] == [18.5, 20.5]
        assert direction * landmarks['marker_1']['xyz'][2] > 0
        assert landmarks['marker_2']['xyz'] is None
        assert len(landmarks['marker_2']['xy']) == 2

    with np.load(result['mesh'], allow_pickle=False) as data:
        assert data['vertices'].shape == (result['geometry']['vertices'], 3)
        assert data['triangles'].shape == (result['geometry']['triangles'], 3)
        assert set(map(tuple, data['colors'])) == {front_color, back_color}
        assert np.isfinite(data['vertices']).all()
        triangles = data['triangles']
        edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
        _, inverse, counts = np.unique(
            np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True,
        )
        assert counts.max() <= 2
        winding = np.bincount(inverse, weights=np.sign(edges[:, 1] - edges[:, 0]))
        assert (winding[counts == 2] == 0).all()

    assert json.loads(Path(result['metadata']).read_text())['landmarks'] == result['landmarks']
    if back_seam:
        views = result['debug']['views']
        assert set(views) == {'front', 'back', 'right', 'left', 'top', 'bottom'}
        for path in views.values():
            with Image.open(path) as image:
                assert image.size == (512, 512)
                assert np.ptp(np.asarray(image), axis=(0, 1)).any()
    else:
        assert 'debug' not in result
