import pytest
from PIL import Image

from morphalo.core.paths import load_latest_output
from morphalo.dag import DAG
from morphalo.dag.runner import DAGRunner
from morphalo.nodes import FileImage
from morphalo.nodes.process import CombineMasks


def _save_mask(path, pixels):
    with Image.frombytes('L', (len(pixels), 1), bytes(pixels)) as image:
        image.save(path)
    return path


def test_combine_masks_preserves_grays_and_applies_operations_in_registration_order(tmp_path):
    base_path = _save_mask(tmp_path / 'base.png', [255, 32, 0, 180, 255, 255, 0, 80])
    extra_path = _save_mask(tmp_path / 'extra.png', [0, 80, 40, 120, 0, 0, 0, 80])
    exclude_path = _save_mask(tmp_path / 'exclude.png', [0, 100, 255, 200, 127, 255, 255, 0])
    restore_path = _save_mask(tmp_path / 'restore.png', [0, 0, 20, 0, 0, 0, 0, 80])

    with DAG('combine_masks', out_dir=tmp_path) as dag:
        base = FileImage(name='base', path=base_path)
        extra = FileImage(name='extra', path=extra_path)
        exclude = FileImage(name='exclude', path=exclude_path)
        restore = FileImage(name='restore', path=restore_path)
        combined = CombineMasks(name='combined')

        add_extra = combined.masks.add(operation='union', key='extra')
        subtract = combined.masks.add(operation='subtract')
        add_restore = combined.masks.add(operation='union', key='restore')
        restore >> add_restore
        exclude >> subtract
        extra >> add_extra
        base >> combined

    DAGRunner(dag).run()

    out = load_latest_output(tmp_path, combined.id)
    with Image.open(out['image']) as image:
        assert image.mode == 'L'
        assert image.size == (8, 1)
        assert image.tobytes() == bytes([255, 80, 20, 55, 128, 0, 0, 80])
    assert [op['key'] for op in out['operations']] == ['extra', 'mask1', 'restore']


def test_combine_masks_rejects_mismatched_sizes_with_slot_name(tmp_path):
    base_path = _save_mask(tmp_path / 'base.png', [255, 0])
    exclude_path = _save_mask(tmp_path / 'exclude.png', [255])

    with DAG('bad_mask_size', out_dir=tmp_path):
        combined = CombineMasks(name='combined')
        exclude = combined.masks.add(operation='subtract', key='exclude')

    with pytest.raises(ValueError, match=r'mask:exclude has size .*expected base mask size'):
        combined.run(tmp_path, input={
            'default': {'image': str(base_path)},
            exclude.input_id: {'image': str(exclude_path)},
        })
