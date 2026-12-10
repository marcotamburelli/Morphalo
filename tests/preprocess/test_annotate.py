import pytest
from PIL import Image, ImageDraw

from morphalo.core.paths import load_latest_output
from morphalo.dag import DAG
from morphalo.dag.runner import DAGRunner
from morphalo.nodes import FileImage
from morphalo.nodes.preprocess import Annotate
from morphalo.nodes.process import CombineMasks


def _save_mask(path, box, fill):
    with Image.new('L', (64, 48)) as image:
        ImageDraw.Draw(image).rectangle(box, fill=fill)
        image.save(path)
    return path


def test_annotate_draws_combined_and_imported_masks_in_slot_order(tmp_path):
    original_color = (23, 45, 67)
    base_path = tmp_path / 'base.png'
    Image.new('RGB', (64, 48), original_color).save(base_path)
    main_path = _save_mask(tmp_path / 'main.png', (8, 8, 34, 30), 128)
    extra_path = _save_mask(tmp_path / 'extra.png', (42, 34, 54, 42), 255)
    upper_path = _save_mask(tmp_path / 'upper.png', (20, 8, 44, 24), 255)
    below_path = _save_mask(tmp_path / 'below.png', (50, 8, 58, 20), 127)

    with DAG('annotation', out_dir=tmp_path) as dag:
        base = FileImage(name='base', path=base_path)
        main = FileImage(name='main', path=main_path)
        extra = FileImage(name='extra', path=extra_path)
        below_threshold = FileImage(name='below_threshold', path=below_path)
        upper = FileImage(name='upper', path=upper_path)
        combined = CombineMasks(name='combined')
        annotated = Annotate(name='annotated')

        main >> combined
        extra >> combined.masks.add(operation='union')
        below_threshold >> combined.masks.add(operation='union')
        base >> annotated
        upper >> annotated.masks.add(5, border_color='#00FF00', border_width=2)
        combined >> annotated.masks.add(0, border_width=2)

    DAGRunner(dag).run()

    out = load_latest_output(tmp_path, annotated.id)
    assert out['input_size'] == out['output_size'] == [64, 48]
    assert [mask['index'] for mask in out['masks']] == [0, 5]
    assert [mask['border_color'] for mask in out['masks']] == ['#FF0000', '#00FF00']

    with Image.open(out['image']) as image:
        assert image.mode == 'RGB'
        assert image.getpixel((14, 8)) == (255, 0, 0)
        assert image.getpixel((28, 8)) == (0, 255, 0)
        assert image.getpixel((48, 34)) == (255, 0, 0)
        assert image.getpixel((55, 8)) == original_color
        assert image.getpixel((14, 15)) == original_color
        assert image.getpixel((3, 3)) == original_color


@pytest.mark.parametrize(('size', 'message'), [
    ((12, 12), r'mask:3 has size .*expected base image size'),
    ((24, 24), r'mask:3: .*empty mask'),
])
def test_annotate_reports_the_slot_for_invalid_mask_geometry(tmp_path, size, message):
    base_path = tmp_path / 'base.png'
    mask_path = tmp_path / 'mask.png'
    Image.new('RGB', (24, 24)).save(base_path)
    Image.new('L', size, 0).save(mask_path)

    with DAG('invalid_mask', out_dir=tmp_path):
        annotated = Annotate(name='annotated', path=base_path)
        annotated.masks.add(3)

    with pytest.raises(ValueError, match=message):
        annotated.run(tmp_path, input={'mask:3': {'path': mask_path}})


def test_annotate_rejects_duplicate_and_unwired_slots(tmp_path):
    base_path = tmp_path / 'base.png'
    Image.new('RGB', (24, 24)).save(base_path)

    with DAG('unwired_mask', out_dir=tmp_path):
        annotated = Annotate(name='annotated', path=base_path)
        annotated.masks.add(1)
        with pytest.raises(ValueError, match='duplicate mask index 1'):
            annotated.masks.add(1)

    with pytest.raises(ValueError, match="missing input 'mask:1'"):
        annotated.run(tmp_path)
