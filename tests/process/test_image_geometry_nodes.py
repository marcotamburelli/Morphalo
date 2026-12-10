import pytest
import numpy as np
from PIL import Image

from morphalo.core.paths import load_latest_output
from morphalo.dag import DAG
from morphalo.dag.runner import DAGRunner
from morphalo.nodes import FileImage
from morphalo.nodes.preprocess import BoxCrop, ImageLayerPlacement
from morphalo.nodes.process import (
    ColorTint,
    FlipImage,
    ImageStack,
    LuminanceColorize,
    ResizeImage,
    TransposeImage,
)
from morphalo.nodes.preprocess.mask_insert_layer import (
    MaskInsertLayer,
    _place_overlay_on_local_canvas,
    _resize_overlay_to_box,
)
from morphalo.nodes.preprocess.utils import read_spatial_transform, resolve_size_expr
from morphalo.nodes.preprocess.utils.geometry import expand_clip_bbox_by_size_expr
from morphalo.nodes.preprocess.utils.mask_ops import cleanup_shape_mask


def _save_grid(path):
    img = Image.new('RGB', (3, 2))
    pixels = img.load()
    colors = [
        [(255, 0, 0), (0, 255, 0), (0, 0, 255)],
        [(255, 255, 0), (255, 0, 255), (0, 255, 255)],
    ]
    for y, row in enumerate(colors):
        for x, color in enumerate(row):
            pixels[x, y] = color
    img.save(path)
    return colors


def _pixels(path):
    img = Image.open(path).convert('RGB')
    return [
        [img.getpixel((x, y)) for x in range(img.width)]
        for y in range(img.height)
    ]


def test_expand_clip_bbox_by_size_expr_resolves_pixels_and_percentages():
    assert expand_clip_bbox_by_size_expr(
        20, 30, 60, 80, 100, 100, '10%'
    ) == (16, 25, 64, 85)

    assert expand_clip_bbox_by_size_expr(
        20, 30, 60, 80, 100, 100, '8px'
    ) == (12, 22, 68, 88)

    assert expand_clip_bbox_by_size_expr(
        4, 5, 20, 25, 30, 30, 10
    ) == (0, 0, 30, 30)


def test_cleanup_shape_mask_fills_limited_internal_holes():
    mask = np.ones((8, 8), dtype=bool)
    mask[3:5, 3:5] = False
    mask[0, 0] = False

    out = cleanup_shape_mask(mask, fill_holes=4)

    assert out[3:5, 3:5].all()
    assert not out[0, 0]


def test_cleanup_shape_mask_can_keep_biggest_component():
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:3, 1:3] = True
    mask[4:8, 4:8] = True

    out = cleanup_shape_mask(mask, min_component_area='biggest')

    assert not out[1:3, 1:3].any()
    assert out[4:8, 4:8].all()


def test_cleanup_shape_mask_opening_removes_thin_lines():
    mask = np.zeros((9, 9), dtype=bool)
    mask[2:7, 2:7] = True
    mask[4, 7:9] = True

    out = cleanup_shape_mask(mask, morph_open_radius=1)

    assert out[4, 4]
    assert not out[4, 8]


def test_transpose_image_clockwise_rotates_quarter_turn(tmp_path):
    src = tmp_path / 'src.png'
    colors = _save_grid(src)

    with DAG('test', out_dir=tmp_path):
        node = TransposeImage(
            name='turn',
            path=src,
            spec={'params': {'direction': 'clockwise'}},
        )

    out = node.run(tmp_path)

    assert out['input_size'] == [3, 2]
    assert out['output_size'] == [2, 3]
    assert out['transpose']['direction'] == 'clockwise'
    assert _pixels(out['image']) == [
        [colors[1][0], colors[0][0]],
        [colors[1][1], colors[0][1]],
        [colors[1][2], colors[0][2]],
    ]


def test_transpose_image_anti_clockwise_rotates_quarter_turn(tmp_path):
    src = tmp_path / 'src.png'
    colors = _save_grid(src)

    with DAG('test', out_dir=tmp_path):
        node = TransposeImage(
            name='turn',
            path=src,
            spec={'params': {'direction': 'anti_clockwise'}},
        )

    out = node.run(tmp_path)

    assert out['output_size'] == [2, 3]
    assert _pixels(out['image']) == [
        [colors[0][2], colors[1][2]],
        [colors[0][1], colors[1][1]],
        [colors[0][0], colors[1][0]],
    ]


@pytest.mark.parametrize(
    ('axis', 'expected'),
    [
        (
            'horizontal',
            [
                [(0, 0, 255), (0, 255, 0), (255, 0, 0)],
                [(0, 255, 255), (255, 0, 255), (255, 255, 0)],
            ],
        ),
        (
            'vertical',
            [
                [(255, 255, 0), (255, 0, 255), (0, 255, 255)],
                [(255, 0, 0), (0, 255, 0), (0, 0, 255)],
            ],
        ),
    ],
)
def test_flip_image_mirrors_requested_axis(tmp_path, axis, expected):
    src = tmp_path / 'src.png'
    _save_grid(src)

    with DAG('test', out_dir=tmp_path):
        node = FlipImage(
            name='flip',
            path=src,
            spec={'params': {'axis': axis}},
        )

    out = node.run(tmp_path)

    assert out['input_size'] == [3, 2]
    assert out['output_size'] == [3, 2]
    assert out['flip']['axis'] == axis
    assert _pixels(out['image']) == expected


def test_luminance_colorize_maps_brightness_to_target_color(tmp_path):
    src = tmp_path / 'src.png'
    img = Image.new('RGBA', (4, 1))
    img.putdata([
        (0, 0, 0, 255),
        (128, 128, 128, 255),
        (255, 255, 255, 255),
        (255, 255, 255, 64),
    ])
    img.save(src)

    with DAG('test', out_dir=tmp_path):
        node = LuminanceColorize(
            name='colorize',
            path=src,
            spec={'params': {'color': '#00ccff'}},
        )

    out = node.run(tmp_path)
    result = Image.open(out['image']).convert('RGBA')

    assert out['input_size'] == [4, 1]
    assert out['output_size'] == [4, 1]
    assert out['colorize']['color'] == [0, 204, 255]
    assert [result.getpixel((x, 0)) for x in range(result.width)] == [
        (0, 0, 0, 255),
        (0, 102, 128, 255),
        (0, 204, 255, 255),
        (0, 204, 255, 64),
    ]


def test_color_tint_moves_pixels_toward_target_by_luminance(tmp_path):
    src = tmp_path / 'src.png'
    img = Image.new('RGBA', (4, 1))
    img.putdata([
        (0, 0, 0, 255),
        (0, 0, 128, 255),
        (128, 128, 255, 255),
        (255, 255, 255, 64),
    ])
    img.save(src)

    with DAG('test', out_dir=tmp_path):
        node = ColorTint(
            name='tint',
            path=src,
            spec={'params': {'color': '#ff0000'}},
        )

    out = node.run(tmp_path)
    result = Image.open(out['image']).convert('RGBA')

    assert out['input_size'] == [4, 1]
    assert out['output_size'] == [4, 1]
    assert out['tint']['color'] == [255, 0, 0]
    assert out['tint']['mode'] == 'luminance'
    assert [result.getpixel((x, 0)) for x in range(result.width)] == [
        (0, 0, 0, 255),
        (15, 0, 121, 255),
        (199, 56, 113, 255),
        (255, 0, 0, 64),
    ]


@pytest.mark.parametrize('mask_options, expected_colorize, expected_tint', [
    ({}, [(128, 128, 128), (128, 112, 112), (128, 64, 64)],
     [(128, 128, 128), (136, 120, 120), (160, 96, 96)]),
    ({'reverted': True}, [(128, 64, 64), (128, 80, 80), (128, 128, 128)],
     [(160, 96, 96), (152, 104, 104), (128, 128, 128)]),
])
def test_color_effects_accept_a_wired_soft_mask(
    tmp_path, mask_options, expected_colorize, expected_tint,
):
    src = tmp_path / 'src.png'
    Image.new('RGBA', (6, 1), (128, 128, 128, 64)).save(src)
    mask_path = tmp_path / 'mask.png'
    mask_image = Image.new('L', (3, 1))
    mask_image.putdata([0, 64, 255])
    mask_image.save(mask_path)
    spec = {'params': {'color': '#ff0000', 'strength': 0.5}}

    with DAG('masked_color_effects', out_dir=tmp_path) as dag:
        image = FileImage(name='source', path=src)
        mask = FileImage(name='effect_mask', path=mask_path)
        colorize = LuminanceColorize(name='colorize', spec=spec)
        tint = ColorTint(name='tint', spec=spec)
        image >> colorize
        image >> tint
        mask >> colorize.mask(**mask_options)
        mask >> tint.mask(**mask_options)

    DAGRunner(dag).run()

    for node, expected in ((colorize, expected_colorize), (tint, expected_tint)):
        out = load_latest_output(tmp_path, node.id)
        assert out['mask_image'] == str(mask_path)
        assert out['output_size'] == [6, 1]
        with Image.open(out['image']) as result:
            assert [result.getpixel((x, 0)) for x in range(result.width)] == [
                (*rgb, 64) for rgb in expected for _ in range(2)
            ]


def test_resize_image_resolves_percentages_against_input_axes(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGB', (200, 100), color=(10, 20, 30)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = ResizeImage(
            name='resize',
            path=src,
            spec={'params': {'size': ['50%', '80%']}},
        )

    out = node.run(tmp_path)

    assert out['input_size'] == [200, 100]
    assert out['output_size'] == [100, 80]
    assert out['resize']['size'] == ['50%', '80%']
    assert out['resize']['resolved_size'] == [100, 80]
    assert Image.open(out['image']).size == (100, 80)


def test_resize_image_preserves_aspect_ratio_for_missing_axis(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGB', (200, 100), color=(10, 20, 30)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = ResizeImage(
            name='resize',
            path=src,
            spec={'params': {'size': [50, None]}},
        )

    out = node.run(tmp_path)

    assert out['output_size'] == [50, 25]
    assert Image.open(out['image']).size == (50, 25)


def test_resize_image_transform_sink_targets_transform_input(tmp_path):
    with DAG('test', out_dir=tmp_path):
        node = ResizeImage(name='resize', spec={'params': {'size': [10, 10]}})
        sink = node.transform()

    assert sink.target is node
    assert sink.input_id == 'transform'


def test_resize_image_uses_transform_crop_bbox_size(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGB', (200, 100), color=(10, 20, 30)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = ResizeImage(
            name='resize',
            path=src,
            spec={'params': {'size': [50, 50]}},
        )

    out = node.run(
        tmp_path,
        input={
            'transform': {
                'crop': {
                    'bbox_size': [80, 40],
                }
            }
        },
    )

    assert out['output_size'] == [80, 40]
    assert out['resize']['size'] == [80, 40]
    assert out['resize']['source'] == 'transform'
    assert out['params']['size'] == [50, 50]
    assert Image.open(out['image']).size == (80, 40)


def test_resize_image_accepts_transform_bbox_size_without_params_size(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGB', (200, 100), color=(10, 20, 30)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = ResizeImage(
            name='resize',
            path=src,
            spec={},
        )

    out = node.run(
        tmp_path,
        input={
            'transform': {
                'placement': {
                    'bbox_size': [None, 25],
                }
            }
        },
    )

    assert out['output_size'] == [50, 25]
    assert out['resize']['size'] == [None, 25]
    assert out['resize']['source'] == 'transform'
    assert out['params']['size'] is None


def test_resize_image_requires_size_or_transform_bbox_size(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGB', (200, 100), color=(10, 20, 30)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = ResizeImage(
            name='resize',
            path=src,
            spec={},
        )

    with pytest.raises(ValueError, match='missing params.size'):
        node.run(tmp_path)


def test_mask_insert_layer_insets_can_expand_content_box():
    overlay = Image.new('RGBA', (10, 10), color=(255, 0, 0, 255))

    resized, content_box = _resize_overlay_to_box(
        overlay,
        box_width=100,
        box_height=80,
        inset_left='-10%',
        inset_right='5%',
        inset_top='10%',
        inset_bottom='0%',
        resize='stretch',
    )

    assert content_box == (-10, 8, 105, 72)
    assert resized.size == (105, 72)


def test_mask_insert_layer_place_overlay_preserves_overflow_by_default():
    overlay = Image.new('RGBA', (40, 20), color=(255, 0, 0, 255))

    canvas, origin = _place_overlay_on_local_canvas(
        overlay,
        box_width=100,
        box_height=80,
        content_box=(-20, 10, 100, 40),
        position='left',
    )

    assert origin == (-20.0, 0.0)
    assert canvas.size == (120, 80)


def test_mask_insert_layer_can_keep_overlay_outside_mask(tmp_path):
    mask = np.zeros((64, 64), dtype=bool)
    mask[18:43, 20:44] = True
    mask_path = tmp_path / 'mask.png'
    Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
    overlay_path = tmp_path / 'overlay.png'
    Image.new('RGBA', (12, 12), color=(200, 80, 40, 160)).save(overlay_path)

    params = {'inset_left': '-25%', 'inset_right': '-25%', 'inset_bottom': '-50%'}
    with DAG('mask_insert', out_dir=tmp_path):
        clipped = MaskInsertLayer(
            name='clipped', path=mask_path, spec={'params': params},
        )
        overflow = MaskInsertLayer(
            name='overflow', path=mask_path,
            spec={'params': {**params, 'clip_to_mask': False}},
        )
        clipped.overlay(position='top', resize='stretch')
        overflow.overlay(position='top', resize='stretch')

    inputs = {'overlay': {'image': str(overlay_path)}}
    clipped_result = clipped.run(tmp_path, input=inputs)
    overflow_result = overflow.run(tmp_path, input=inputs)
    with Image.open(clipped_result['image']) as image:
        clipped_pixels = np.array(image)
    with Image.open(overflow_result['image']) as image:
        overflow_pixels = np.array(image)

    assert clipped_result['params']['clip_to_mask'] is True
    assert overflow_result['params']['clip_to_mask'] is False
    assert clipped_result['rect'] == overflow_result['rect']
    assert clipped_result['placement'] == overflow_result['placement']
    assert clipped_pixels.shape == overflow_pixels.shape == (64, 64, 4)
    np.testing.assert_array_equal(clipped_pixels[mask], overflow_pixels[mask])
    assert not clipped_pixels[~mask, 3].any()
    assert overflow_pixels[30, :20, 3].max() == 160
    assert overflow_pixels[43:, 32, 3].max() == 160


def test_image_stack_brightness_changes_rgb_and_preserves_alpha(tmp_path):
    src = tmp_path / 'layer.png'
    Image.new('RGBA', (4, 4), color=(200, 100, 50, 128)).save(src)

    with DAG('test', out_dir=tmp_path):
        stack = ImageStack(
            name='stack',
            spec={
                'params': {
                    'width': 4,
                    'height': 4,
                    'background': None,
                    'out_mode': 'RGBA',
                }
            },
        )
        stack.image(idx=0, brightness=-0.5)

    out = stack.run(
        tmp_path,
        input={'image:0': {'image': str(src)}},
    )
    result = Image.open(out['image']).convert('RGBA')

    assert result.getpixel((2, 2)) == (100, 50, 25, 128)
    assert out['params']['layers'][0]['brightness'] == -0.5


def test_image_stack_color_transfer_matches_underlying_canvas(tmp_path):
    layer = tmp_path / 'layer.png'
    layer_img = Image.new('RGBA', (2, 2), color=(220, 40, 20, 255))
    layer_img.putpixel((1, 1), (0, 255, 0, 0))
    layer_img.save(layer)

    with DAG('test', out_dir=tmp_path):
        stack = ImageStack(
            name='stack',
            spec={
                'params': {
                    'width': 4,
                    'height': 4,
                    'background': [20, 120, 200],
                    'out_mode': 'RGBA',
                }
            },
        )
        stack.image(idx=0, position='top-left', color_transfer=1.0)

    out = stack.run(
        tmp_path,
        input={'image:0': {'image': str(layer)}},
    )
    result = Image.open(out['image']).convert('RGBA')
    pixel = np.asarray(result.getpixel((0, 0))[:3])

    assert np.max(np.abs(pixel - np.asarray([20, 120, 200]))) <= 2
    assert result.getpixel((0, 0))[3] == 255
    assert out['params']['layers'][0]['color_transfer'] == 1.0


def test_image_stack_default_input_overrides_canvas_params(tmp_path):
    background = tmp_path / 'background.png'
    layer = tmp_path / 'layer.png'
    Image.new('RGB', (6, 5), color=(10, 20, 30)).save(background)
    Image.new('RGBA', (1, 1), color=(255, 0, 0, 0)).save(layer)

    with DAG('test', out_dir=tmp_path):
        stack = ImageStack(
            name='stack',
            spec={
                'params': {
                    'width': 99,
                    'height': 77,
                    'background': 'white',
                    'out_mode': 'RGBA',
                }
            },
        )
        stack.image(idx=0)

    out = stack.run(
        tmp_path,
        input={
            'default': {'path': str(background)},
            'image:0': {'image': str(layer)},
        },
    )
    result = Image.open(out['image']).convert('RGBA')

    assert result.size == (6, 5)
    assert result.getpixel((0, 0)) == (10, 20, 30, 255)
    assert out['params']['width'] == 6
    assert out['params']['height'] == 5
    assert out['params']['background'] == str(background)
    assert out['params']['background_source'] == 'input:default'


@pytest.mark.parametrize('brightness', [-1.1, 1.1])
def test_image_stack_rejects_brightness_outside_range(tmp_path, brightness):
    with DAG('test', out_dir=tmp_path):
        stack = ImageStack(name='stack')

    with pytest.raises(ValueError, match='brightness'):
        stack.image(idx=0, brightness=brightness)


@pytest.mark.parametrize('color_transfer', [-0.1, 1.1])
def test_image_stack_rejects_color_transfer_outside_range(tmp_path, color_transfer):
    with DAG('test', out_dir=tmp_path):
        stack = ImageStack(name='stack')

    with pytest.raises(ValueError, match='color_transfer'):
        stack.image(idx=0, color_transfer=color_transfer)


@pytest.mark.parametrize(
    'value, expected',
    [(0, 1), ('0%', 1), ('25%', 3), ('2.5px', 2)],
)
def test_size_expr_default_rounding_and_minimum(value, expected):
    result = resolve_size_expr(value, reference=13)
    assert result == expected
    assert isinstance(result, int)
    with pytest.raises(ValueError):
        resolve_size_expr('-25%', reference=13)


@pytest.mark.parametrize(
    'value, expected',
    [('-25%', -3.25), ('25%', 3.25), ('-1.5px', -1.5), (0, 0)],
)
def test_size_expr_preserves_signed_fractional_coordinates(value, expected):
    assert resolve_size_expr(
        value, reference=13, min_size=None,
        allow_negative=True, round_result=False,
    ) == expected


def test_box_crop_emits_local_anchor_and_global_position(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGBA', (20, 20), color=(255, 255, 255, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(
            name='crop',
            path=src,
            spec={
                'params': {
                    'bbox_format': 'xyxy',
                    'bbox': [4, 6, 14, 16],
                }
            },
        )

    out = node.run(tmp_path)

    assert out['crop']['anchor_xy'] == [5, 5]
    assert out['crop']['position'] == [9, 11]
    assert out['crop']['bbox_size'] == [10, 10]
    assert out['crop']['bbox_xyxy'] == [4, 6, 14, 16]
    assert out['bbox_source'] == 'params'
    assert out['mode'] == 'default'
    assert out['input_size'] == [20, 20]
    assert out['output_size'] == [10, 10]
    assert Image.open(out['image']).mode == 'RGBA'


@pytest.mark.parametrize('mode', ['mask', 'negative-mask'])
@pytest.mark.parametrize(
    'bbox, expected_bbox',
    [
        (['0px', '75%', '100%', '25%'], [0, 6, 12, 8]),
        ([-2, 2, 6, 10], [0, 2, 4, 8]),
    ],
)
def test_box_crop_full_frame_mask(tmp_path, mode, bbox, expected_bbox):
    src = tmp_path / 'src.png'
    Image.new('RGBA', (12, 8), (255, 0, 0, 0)).save(src)
    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(
            name='region',
            spec={'params': {'bbox_format': 'xywh', 'bbox': bbox, 'mode': mode}},
        )
    out = node.run(tmp_path, input={'default': {'image': str(src)}})
    result = Image.open(out['image'])
    expected = np.zeros((8, 12), dtype=np.uint8)
    x1, y1, x2, y2 = expected_bbox
    expected[y1:y2, x1:x2] = 255
    if mode == 'negative-mask':
        expected = 255 - expected

    assert result.mode == 'L'
    assert result.size == (12, 8)
    np.testing.assert_array_equal(np.asarray(result), expected)
    assert out['mode'] == out['params']['mode'] == mode
    assert out['input_size'] == out['output_size'] == [12, 8]
    assert out['crop']['bbox_xyxy'] == expected_bbox
    assert out['crop']['bbox_size'] == [x2 - x1, y2 - y1]


@pytest.mark.parametrize('radius', [2, -2])
def test_box_crop_mask_processing_and_inversion(tmp_path, radius):
    src = tmp_path / 'src.png'
    Image.new('RGB', (24, 24)).save(src)
    results = {}
    for mode in ('default', 'mask', 'negative-mask'):
        with DAG('test', out_dir=tmp_path):
            node = BoxCrop(
                name=mode, path=src,
                spec={'params': {
                    'bbox': [8, 8, 16, 16], 'mode': mode,
                    'close_radius': 1, 'dilate_radius': radius, 'smoothing_radius': 1,
                }},
            )
        out = node.run(tmp_path)
        results[mode] = np.asarray(Image.open(out['image']))
        assert out['crop']['bbox_xyxy'] == [8, 8, 16, 16]
        assert out['params']['close_radius'] == 1
        assert out['params']['dilate_radius'] == radius
        assert out['params']['smoothing_radius'] == 1

    positive = results['mask']
    if radius > 0:
        assert positive[12, 6] > 0  # Dilation extends beyond the rectangle.
        assert 0 < positive[12, 5] < 255
    else:
        assert positive[12, 8] == 0  # Erosion retreats inside the rectangle.
        assert 0 < positive[12, 9] < 255
    assert positive[12, 12] == 255
    assert positive[0, 0] == 0
    np.testing.assert_array_equal(results['negative-mask'], 255 - positive)
    assert results['default'].shape == (8, 8, 3)
    assert not results['default'].any()


def test_box_crop_mask_uses_scaled_transform_bbox(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGB', (16, 12)).save(src)
    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(
            name='region', path=src,
            spec={'params': {
                'mode': 'mask', 'scale_transform_to_image': True,
                'bbox': [0, 0, 1, 1],
            }},
        )
    out = node.run(tmp_path, input={'transform': {
        'input_size': [8, 6], 'crop': {'bbox_xyxy': [1, 1, 5, 4]},
    }})
    expected = np.zeros((12, 16), dtype=np.uint8)
    expected[2:8, 2:10] = 255
    np.testing.assert_array_equal(np.asarray(Image.open(out['image'])), expected)
    assert out['bbox_source'] == 'transform'
    assert out['crop']['bbox_xyxy'] == [2, 2, 10, 8]


@pytest.mark.parametrize(
    'params, error',
    [
        ({'mode': 'crop'}, 'invalid mode'),
        ({'mode': 'unknown'}, 'invalid mode'),
        ({'close_radius': -1}, 'close_radius must be >= 0'),
        ({'smoothing_radius': -1}, 'smoothing_radius must be >= 0'),
    ],
)
def test_box_crop_rejects_invalid_mask_config(tmp_path, params, error):
    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(name='crop', spec={'params': params})
    with pytest.raises(ValueError, match=error):
        node.run(tmp_path)


@pytest.mark.parametrize(
    'size, bbox_format, bbox, original, expected',
    [
        ((1200, 800), 'xywh', ['0px', '75%', '100%', '25%'],
         [0, 600, 1200, 800], [0, 600, 1200, 800]),
        ((20, 12), 'xyxy', [2, '25%', '75%', '10px'],
         [2, 3, 15, 10], [2, 3, 15, 10]),
        ((1200, 800), 'xyl', [0, 0, '25%'],
         [0, 0, 300, 300], [0, 0, 300, 300]),
        ((800, 1200), 'xyl', ['25%', '25%', '25%'],
         [200, 300, 500, 600], [200, 300, 500, 600]),
        ((13, 7), 'xywh', ['25%', '25%', '25%', '25%'],
         [3, 1, 7, 4], [3, 1, 7, 4]),
        ((13, 7), 'xyxy', ['25%', '25%', '50%', '50%'],
         [3, 1, 7, 4], [3, 1, 7, 4]),
        ((20, 12), 'xywh', ['-10%', '75%', '120%', '50%'],
         [-2, 9, 22, 15], [0, 9, 20, 12]),
        ((20, 12), 'xyl', [0, 0, '100%'],
         [0, 0, 20, 20], [0, 0, 20, 12]),
        ((20, 12), 'xywh', ['1.5px', '2.5px', '3px', '4px'],
         [1, 2, 5, 7], [1, 2, 5, 7]),
    ],
)
def test_box_crop_resolves_mixed_units(
    tmp_path, size, bbox_format, bbox, original, expected,
):
    src = tmp_path / 'src.png'
    Image.new('RGB', size).save(src)
    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(
            name='crop', path=src,
            spec={'params': {'bbox_format': bbox_format, 'bbox': bbox}},
        )

    out = node.run(tmp_path)

    assert out['bbox'] == bbox
    assert out['params']['bbox'] == bbox
    assert out['original_bbox_xyxy'] == original
    assert out['crop']['bbox_xyxy'] == expected
    expected_size = (expected[2] - expected[0], expected[3] - expected[1])
    assert Image.open(out['image']).size == expected_size
    assert out['crop']['bbox_size'] == list(expected_size)
    assert out['crop']['position'] == [
        (expected[0] + expected[2]) // 2, (expected[1] + expected[3]) // 2,
    ]


@pytest.mark.parametrize('value', ['12em', '%', 'px', 'nan%', 'infpx', None, {}])
def test_box_crop_rejects_invalid_unit_coordinates(tmp_path, value):
    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(
            name='crop',
            spec={'params': {'bbox_format': 'xywh', 'bbox': [0, value, 10, 10]}},
        )
    with pytest.raises(ValueError, match='invalid params.bbox coordinate'):
        node.run(tmp_path)


@pytest.mark.parametrize('extent', ['0%', '-1%'])
def test_box_crop_rejects_empty_fractional_boxes(tmp_path, extent):
    src = tmp_path / 'src.png'
    Image.new('RGB', (13, 7)).save(src)
    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(
            name='crop', path=src,
            spec={'params': {
                'bbox_format': 'xywh', 'bbox': ['25%', 0, extent, '100%'],
            }},
        )
    with pytest.raises(ValueError, match='Invalid bbox'):
        node.run(tmp_path)


def test_box_crop_transform_bbox_overrides_params_bbox(tmp_path):
    src = tmp_path / 'src.png'
    img = Image.new('RGB', (6, 5), color=(0, 0, 0))
    img.putpixel((3, 2), (255, 0, 0))
    img.putpixel((4, 3), (0, 255, 0))
    img.save(src)

    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(
            name='crop',
            path=src,
            spec={
                'params': {
                    'bbox_format': 'xyxy',
                    'bbox': ['0px', '0%', '100%', '100%'],
                }
            },
        )

    out = node.run(
        tmp_path,
        input={
            'transform': {
                'crop': {
                    'bbox_xyxy': [3, 2, 5, 4],
                },
            },
        },
    )
    result = Image.open(out['image']).convert('RGB')

    assert result.size == (2, 2)
    assert result.getpixel((0, 0)) == (255, 0, 0)
    assert result.getpixel((1, 1)) == (0, 255, 0)
    assert out['bbox_source'] == 'transform'
    assert out['bbox'] == [3, 2, 5, 4]
    assert out['original_bbox_xyxy'] == [3, 2, 5, 4]
    assert out['crop']['bbox_xyxy'] == [3, 2, 5, 4]


def test_box_crop_accepts_transform_bbox_without_params_bbox(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGB', (8, 8), color=(255, 255, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(name='crop', path=src)

    out = node.run(
        tmp_path,
        input={
            'transform': {
                'crop': {
                    'bbox_xyxy': [1, 2, 6, 7],
                },
            },
        },
    )

    assert out['bbox_source'] == 'transform'
    assert out['params']['bbox'] is None
    assert out['crop']['bbox_size'] == [5, 5]


@pytest.mark.parametrize(
    'source_size, bbox, expected',
    [
        ([8, 6], [1, 1, 5, 4], [2, 2, 10, 8]),
        ([10, 8], [1, 1, 5, 4], [1, 1, 8, 6]),
        ([8, 6], [-1, 1, 10, 8], [0, 2, 16, 12]),
    ],
)
def test_box_crop_scales_proxy_bbox_to_input_image(tmp_path, source_size, bbox, expected):
    src = tmp_path / 'src.png'
    Image.new('RGB', (16, 12), color=(255, 0, 0)).save(src)
    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(
            name='crop', path=src,
            spec={'params': {'scale_transform_to_image': True}},
        )
    out = node.run(tmp_path, input={'transform': {
        'input_size': source_size,
        'crop': {'bbox_xyxy': bbox},
    }})
    assert out['crop']['bbox_xyxy'] == expected
    assert Image.open(out['image']).size == (
        expected[2] - expected[0], expected[3] - expected[1],
    )


@pytest.mark.parametrize('source_size', [None, [0, 8], [8], ['8', 8]])
def test_box_crop_proxy_scaling_requires_valid_source_size(tmp_path, source_size):
    src = tmp_path / 'src.png'
    Image.new('RGB', (16, 12)).save(src)
    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(
            name='crop', path=src,
            spec={'params': {'scale_transform_to_image': True}},
        )
    with pytest.raises(ValueError, match='transform.input_size'):
        node.run(tmp_path, input={'transform': {
            'input_size': source_size,
            'crop': {'bbox_xyxy': [1, 1, 5, 4]},
        }})


def test_box_crop_does_not_scale_proxy_bbox_by_default(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGB', (16, 12)).save(src)
    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(name='crop', path=src)
    out = node.run(tmp_path, input={'transform': {
        'input_size': [8, 6],
        'crop': {'bbox_xyxy': [1, 1, 5, 4]},
    }})
    assert out['crop']['bbox_xyxy'] == [1, 1, 5, 4]


def test_box_crop_requires_bbox_or_transform_bbox(tmp_path):
    src = tmp_path / 'src.png'
    Image.new('RGB', (8, 8), color=(255, 255, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(name='crop', path=src)

    with pytest.raises(ValueError, match='missing params.bbox'):
        node.run(tmp_path)


def test_box_crop_border_draws_dilated_selection_on_full_image(tmp_path):
    src = tmp_path / 'src.png'
    original = (23, 45, 67)
    color = (19, 171, 126)
    Image.new('RGB', (48, 36), color=original).save(src)

    with DAG('test', out_dir=tmp_path):
        node = BoxCrop(name='crop', path=src, spec={'params': {
            'mode': 'border',
            'bbox': [12, 10, 36, 26],
            'dilate_radius': 4,
            'border_color': '#13AB7E',
            'border_width': 2,
        }})

    out = node.run(tmp_path)
    with Image.open(out['image']) as image:
        assert image.mode == 'RGB'
        assert image.size == (48, 36)
        assert image.getpixel((8, 18)) == color
        assert image.getpixel((12, 18)) == original
        assert image.getpixel((24, 18)) == original
        assert image.getpixel((0, 0)) == original

    assert out['params']['border_color'] == '#13AB7E'
    assert out['params']['border_width'] == 2


@pytest.mark.parametrize(('param', 'value'), [
    ('border_color', 'red'), ('border_width', 0), ('border_width', 2.5),
])
def test_box_crop_border_params_are_validated_only_in_border_mode(tmp_path, param, value):
    src = tmp_path / 'src.png'
    Image.new('RGB', (16, 16)).save(src)
    params = {'bbox': [2, 2, 14, 14], param: value}

    with DAG('test', out_dir=tmp_path):
        border = BoxCrop(name='border', path=src, spec={'params': {**params, 'mode': 'border'}})
        mask = BoxCrop(name='mask', path=src, spec={'params': {**params, 'mode': 'mask'}})

    with pytest.raises(ValueError, match=param):
        border.run(tmp_path)
    out = mask.run(tmp_path)
    assert param not in out['params']
    with Image.open(out['image']) as image:
        assert image.mode == 'L'


def test_image_stack_transform_uses_new_crop_contract(tmp_path):
    src = tmp_path / 'layer.png'
    Image.new('RGBA', (4, 4), color=(255, 0, 0, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        stack = ImageStack(
            name='stack',
            spec={
                'params': {
                    'width': 16,
                    'height': 16,
                    'background': None,
                    'out_mode': 'RGBA',
                }
            },
        )
        stack.image(idx=0)

    with pytest.raises(ValueError, match='both crop and placement'):
        stack.run(
            tmp_path,
            input={
                'image:0': {'image': str(src)},
                'transform:0': {
                    'crop': {'anchor_xy': [2, 2]},
                    'placement': {'anchor_xy': [2, 2]},
                },
            },
        )
        stack.image(idx=0)

    out = stack.run(
        tmp_path,
        input={
            'image:0': {'image': str(src)},
            'transform:0': {
                'crop': {
                    'anchor_xy': [2, 2],
                    'position': [10, 8],
                    'bbox_size': [4, 4],
                }
            },
        },
    )
    result = Image.open(out['image']).convert('RGBA')

    assert result.getpixel((7, 6)) == (0, 0, 0, 0)
    assert result.getpixel((8, 6)) == (255, 0, 0, 255)
    assert result.getpixel((11, 9)) == (255, 0, 0, 255)
    assert result.getpixel((12, 10)) == (0, 0, 0, 0)


def test_image_stack_transform_accepts_placement_metadata(tmp_path):
    src = tmp_path / 'layer.png'
    Image.new('RGBA', (4, 4), color=(255, 0, 0, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        stack = ImageStack(
            name='stack',
            spec={
                'params': {
                    'width': 16,
                    'height': 16,
                    'background': None,
                    'out_mode': 'RGBA',
                }
            },
        )
        stack.image(idx=0, position='bottom-right')

    out = stack.run(
        tmp_path,
        input={
            'image:0': {'image': str(src)},
            'transform:0': {
                'placement': {
                    'anchor_xy': [0, 0],
                    'position': [5, 6],
                }
            },
        },
    )
    result = Image.open(out['image']).convert('RGBA')

    assert result.getpixel((4, 6)) == (0, 0, 0, 0)
    assert result.getpixel((5, 6)) == (255, 0, 0, 255)
    assert result.getpixel((8, 9)) == (255, 0, 0, 255)


def test_image_stack_transform_defaults_missing_anchor_to_layer_center(tmp_path):
    src = tmp_path / 'layer.png'
    Image.new('RGBA', (4, 4), color=(255, 0, 0, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        stack = ImageStack(
            name='stack',
            spec={
                'params': {
                    'width': 16,
                    'height': 16,
                    'background': None,
                    'out_mode': 'RGBA',
                }
            },
        )
        stack.image(idx=0, position='bottom-right')

    out = stack.run(
        tmp_path,
        input={
            'image:0': {'image': str(src)},
            'transform:0': {
                'placement': {
                    'position': [8, 8],
                }
            },
        },
    )
    result = Image.open(out['image']).convert('RGBA')

    assert result.getpixel((5, 6)) == (0, 0, 0, 0)
    assert result.getpixel((6, 6)) == (255, 0, 0, 255)
    assert result.getpixel((9, 9)) == (255, 0, 0, 255)
    assert result.getpixel((10, 10)) == (0, 0, 0, 0)


def test_image_stack_transform_rejects_crop_and_placement_together(tmp_path):
    src = tmp_path / 'layer.png'
    Image.new('RGBA', (4, 4), color=(255, 0, 0, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        stack = ImageStack(
            name='stack',
            spec={
                'params': {
                    'width': 16,
                    'height': 16,
                    'background': None,
                    'out_mode': 'RGBA',
                }
            },
        )


def test_read_spatial_transform_rejects_none_anchor():
    with pytest.raises(ValueError, match='anchor_xy cannot be None'):
        read_spatial_transform(
            {'crop': {'anchor_xy': None}},
            node_id='node',
        )


def test_image_layer_placement_emits_geometry_anchor(tmp_path):
    src = tmp_path / 'layer.png'
    Image.new('RGBA', (10, 6), color=(255, 0, 0, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = ImageLayerPlacement(
            name='place',
            path=src,
            spec={
                'params': {
                    'anchor': 'bottom-center',
                    'position': ['50%', None],
                    'bbox_size': [20, None],
                }
            },
        )

    out = node.run(tmp_path)

    assert out['input_size'] == [10, 6]
    assert out['placement']['anchor_xy'] == [5.0, 6.0]
    assert out['placement']['position'] == ['50%', None]
    assert out['placement']['bbox_size'] == [20, None]
    assert out['params']['anchor'] == 'bottom-center'


def test_image_layer_placement_alpha_bbox_anchor(tmp_path):
    src = tmp_path / 'layer.png'
    img = Image.new('RGBA', (8, 8), color=(0, 0, 0, 0))
    for y in range(2, 6):
        for x in range(1, 5):
            img.putpixel((x, y), (255, 0, 0, 255))
    img.save(src)

    with DAG('test', out_dir=tmp_path):
        node = ImageLayerPlacement(
            name='place',
            path=src,
            spec={'params': {'anchor': 'alpha-bbox-center'}},
        )

    out = node.run(tmp_path)

    assert out['placement']['anchor_xy'] == [3.0, 4.0]
    assert 'position' not in out['placement']
    assert 'bbox_size' not in out['placement']


def test_image_layer_placement_rejects_fit_cover_bbox_size(tmp_path):
    src = tmp_path / 'layer.png'
    Image.new('RGBA', (8, 8), color=(255, 0, 0, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = ImageLayerPlacement(
            name='place',
            path=src,
            spec={'params': {'bbox_size': 'fit'}},
        )

    with pytest.raises(ValueError, match='bbox_size'):
        node.run(tmp_path)


def test_image_layer_placement_can_drive_image_stack(tmp_path):
    src = tmp_path / 'layer.png'
    Image.new('RGBA', (4, 4), color=(255, 0, 0, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        placement_node = ImageLayerPlacement(
            name='place',
            path=src,
            spec={
                'params': {
                    'anchor': 'top-left',
                    'position': [6, 7],
                }
            },
        )
        stack = ImageStack(
            name='stack',
            spec={
                'params': {
                    'width': 16,
                    'height': 16,
                    'background': None,
                    'out_mode': 'RGBA',
                }
            },
        )
        stack.image(idx=0)

    placement = placement_node.run(tmp_path)
    out = stack.run(
        tmp_path,
        input={
            'image:0': {'image': str(src)},
            'transform:0': placement,
        },
    )
    result = Image.open(out['image']).convert('RGBA')

    assert result.getpixel((5, 7)) == (0, 0, 0, 0)
    assert result.getpixel((6, 7)) == (255, 0, 0, 255)
    assert result.getpixel((9, 10)) == (255, 0, 0, 255)


@pytest.mark.parametrize(
    ('anchor', 'expected'),
    [
        ('shoulder-center', [50.0, 20.0]),
        ('hips-center', [50.0, 80.0]),
        ('torso-center', [50.0, 50.0]),
        ('body-center', [50.0, 56.0]),
        ('head-center', [50.0, pytest.approx(28.0 / 3.0)]),
    ],
)
def test_image_layer_placement_human_landmark_anchors(
    tmp_path,
    monkeypatch,
    anchor,
    expected,
):
    src = tmp_path / 'person.png'
    Image.new('RGBA', (100, 100), color=(255, 255, 255, 255)).save(src)

    pose_xy = np.full((33, 2), -1, dtype=np.int32)
    pose_xy[0] = [50, 8]
    pose_xy[2] = [45, 10]
    pose_xy[5] = [55, 10]
    pose_xy[11] = [40, 20]
    pose_xy[12] = [60, 20]
    pose_xy[23] = [45, 80]
    pose_xy[24] = [55, 80]

    def fake_get_pose_landmarker(*, model_asset_path, device):
        assert model_asset_path == 'pose.task'
        assert device == 'cpu'
        return object()

    def fake_pose_landmarks_xy(img_rgb, *, pose_landmarker):
        assert img_rgb.shape == (100, 100, 3)
        assert pose_landmarker is not None
        return pose_xy

    monkeypatch.setattr(
        'morphalo.nodes.preprocess.image_layer_placement.'
        'get_mediapipe_pose_landmarker',
        fake_get_pose_landmarker,
    )
    monkeypatch.setattr(
        'morphalo.nodes.preprocess.image_layer_placement.mp_pose_landmarks_xy',
        fake_pose_landmarks_xy,
    )

    with DAG('test', out_dir=tmp_path):
        node = ImageLayerPlacement(
            name='place',
            path=src,
            spec={
                'model': {
                    'device': 'cpu',
                    'pose_landmarker_task': 'pose.task',
                },
                'params': {'anchor': anchor},
            },
        )

    out = node.run(tmp_path)

    assert out['placement']['anchor_xy'] == expected
    assert out['params']['device'] == 'cpu'
    assert out['params']['pose_landmarker_task'] == 'pose.task'


def test_image_layer_placement_human_anchor_requires_pose_model(tmp_path):
    src = tmp_path / 'person.png'
    Image.new('RGBA', (100, 100), color=(255, 255, 255, 255)).save(src)

    with DAG('test', out_dir=tmp_path):
        node = ImageLayerPlacement(
            name='place',
            path=src,
            spec={'params': {'anchor': 'body-center'}},
        )

    with pytest.raises(ValueError, match='pose_landmarker_task'):
        node.run(tmp_path)


def test_image_layer_placement_human_anchor_fails_on_missing_landmark(
    tmp_path,
    monkeypatch,
):
    src = tmp_path / 'person.png'
    Image.new('RGBA', (100, 100), color=(255, 255, 255, 255)).save(src)

    pose_xy = np.full((33, 2), -1, dtype=np.int32)
    pose_xy[11] = [40, 20]
    pose_xy[23] = [45, 80]
    pose_xy[24] = [55, 80]

    monkeypatch.setattr(
        'morphalo.nodes.preprocess.image_layer_placement.'
        'get_mediapipe_pose_landmarker',
        lambda *, model_asset_path, device: object(),
    )
    monkeypatch.setattr(
        'morphalo.nodes.preprocess.image_layer_placement.mp_pose_landmarks_xy',
        lambda img_rgb, *, pose_landmarker: pose_xy,
    )

    with DAG('test', out_dir=tmp_path):
        node = ImageLayerPlacement(
            name='place',
            path=src,
            spec={
                'model': {'pose_landmarker_task': 'pose.task'},
                'params': {'anchor': 'body-center'},
            },
        )

    with pytest.raises(RuntimeError, match='right_shoulder'):
        node.run(tmp_path)
