"""
MHR body reconstruction, outfit rendering, and wearable mesh reconstruction.

This example renders two mannequins in the pose and camera frame of the target
image. The first uses the target's own proportions. The second uses the mean
proportions estimated from reference photos of another person.
The dressing graph colors a mannequin using garment maps, then uses the
colored render as the initial image for SDXL Img2Img.
The hair graph uses ZoeDepth to reconstruct a standalone mesh from two
annotated views.

Conceptual graph
----------------
Target image -----> MHRMannequinRender (target_body) -> RGBA PNG
Target image -----> MHRMannequinRender (transferred_body) -> RGBA PNG
Reference views --> transferred_body.source()

Target image + reference views + garment maps --> dressed_body --> Img2Img

Front hair template --> TwoViewMesh (hair_mesh) --> NPZ and landmark JSON
Back hair template ---> FlipImage (horizontal) ---> hair_mesh.back()

How to run
----------
Set the input image paths. From the repository root, run:

    ./bin/run_dag.sh demo.10A_mhr_body_reconstruction --dag body_geometry_map
    ./bin/run_dag.sh demo.10A_mhr_body_reconstruction --dag body_geometry_map_dress
    ./bin/run_dag.sh demo.10A_mhr_body_reconstruction --dag body_geometry_map_hair

Inputs (local paths)
--------------------
- Target image: a photo of the person in the desired pose.
- Reference views: one photo, a list of photos, or a directory of photos of
  the same person. In each input, the node uses the largest detected person box.
- MHR rig: run ``./fetch_mhr.sh`` to install ``~/models/mhr/mhr_model.pt``,
  or point ``model.mhr_model_pt`` at an existing local copy.
- InstantHMR: the node downloads the Medium-commercial checkpoint from
  Hugging Face on first use and reuses the Hub cache.
- Person detector: Ultralytics loads ``yolov8n.pt`` from ``~/models/yolo``
  or downloads it to that directory on first use.
- Pose refinement: run ``./fetch_media_pipe.sh`` and provide the pose task.
  Both renders fit the pelvis and spine, refine projected torso widths, then
  align the limbs using MediaPipe joint positions and relative depth order.
  Set ``params.split_pose_detection`` to ``True`` to redetect the upper and
  lower body in overlapping crops before fitting.
- Dressing graph: provide the garment and glasses PNGs below and the local
  Juggernaut XL checkpoint. Use a white silhouette with the head on black,
  gray for coverage, and pure green (``#00FF00``) for the 17 landmarks.
- Hair graph: provide the front and back hair PNGs below. Use black for the
  background, white for the alignment silhouette, pure green for landmarks,
  and pure blue (``#0000FF``) along borders to join across both views.
  These two templates were drawn on the same silhouette. ``FlipImage`` turns
  the rear template into a rear-facing view before reconstruction. An input
  already drawn from behind connects directly to ``hair_mesh.back()``.
  The graph runs ZoeDepth on CUDA. Set ``model.device`` to ``'cpu'`` for CPU inference.

Outputs
-------
The two RGBA PNGs are saved under ``outputs/body_geometry_map``. Both have a
transparent background by default. Set ``params.long_side`` to resize the
base canvas proportionally to the target. By default, ``params.canvas_ops``
is ``['fit_canvas']`` and expands the canvas around the mesh. Use ``[]``
for target-size output, ``['trim']`` for a tight crop of the mesh visible
in the target frame, or ``['fit_canvas', 'trim']`` for a tight crop of the
full mannequin.
Set ``background_color`` to an RGB color to render on an opaque background.
The debug folders contain a ``pose_overlay.png`` comparing the rendered
skeleton with the target landmarks.
The dressing graph writes the colored mannequin and SDXL result to
``outputs/body_geometry_map/dressed_body`` and ``outputs/body_geometry_map/outfit``.
The hair graph writes the mesh, landmark JSON, and six orthographic debug
views to ``outputs/body_geometry_map_hair/hair_mesh``.
"""

from pathlib import Path

from morphalo.dag import DAG
from morphalo.nodes import FileImage, Img2Img
from morphalo.nodes.preprocess import MHRMannequinRender, TwoViewMesh
from morphalo.nodes.process.flip_image import FlipImage

ROOT = Path(__file__).resolve().parents[1]

TARGET_IMG = '~/images/init_img_4.png'
# TARGET_IMG = '~/images/xxx_14.jpg'

SOURCE_VIEWS = '~/images/body_x'

MAP_GLASSES_FRONT = '~/images/map_glasses_front.png'
MAP_SHIRT_FRONT = '~/images/map_shirt_front.png'
MAP_SHIRT_BACK = '~/images/map_shirt_back.png'
MAP_TROUSERS = '~/images/map_trousers.png'
MAP_SHOES = '~/images/map_shoes.png'
MAP_HAIR_FRONT = '~/images/map_hair_front.png'
MAP_HAIR_BACK = '~/images/map_hair_back.png'


BODY_SPEC = {
    'model': {
        'device': 'cuda',
        'mhr_model_pt': '~/models/mhr/mhr_model.pt',
        'pose_landmarker_task': '~/models/mediapipe/pose_landmarker_heavy.task',
    },
    'params': {
        'split_pose_detection': True,
        'body_color': '#b8b8b8',
        'background_color': None,
    },
    'debug': {'save_debug': True},
}

with DAG(
    name='body_geometry_map',
    out_dir=ROOT / 'outputs' / 'body_geometry_map',
):
    target = FileImage(name='target', path=TARGET_IMG)
    references = FileImage(name='references', path=SOURCE_VIEWS)

    target_body = MHRMannequinRender(
        name='target_body',
        spec=BODY_SPEC,
    )
    target >> target_body

    transferred_body = MHRMannequinRender(
        name='transferred_body',
        spec={
            **BODY_SPEC,
            'params': {
                **BODY_SPEC['params'],
                'gender': 'f',
                'body_volume': 1,
                'chest_volume': 0.5,
                'hip_volume': 0.3,
                'waist_size': 0.90,
            },
        },
    )
    target >> transferred_body
    references >> transferred_body.source()


with DAG(
    name='body_geometry_map_dress',
    out_dir=ROOT / 'outputs' / 'body_geometry_map',
):
    dress_target = FileImage(name='target', path=TARGET_IMG)
    dress_references = FileImage(name='references', path=SOURCE_VIEWS)
    glasses_front = FileImage(name='glasses_front', path=MAP_GLASSES_FRONT)
    shirt_front = FileImage(name='shirt_front', path=MAP_SHIRT_FRONT)
    shirt_back = FileImage(name='shirt_back', path=MAP_SHIRT_BACK)
    trousers = FileImage(name='trousers', path=MAP_TROUSERS)
    shoes = FileImage(name='shoes', path=MAP_SHOES)

    dressed_body = MHRMannequinRender(
        name='dressed_body',
        spec={
            **BODY_SPEC,
            'params': {
                **BODY_SPEC['params'],
                'body_color': '#f8e5cb',
                'background_color': '#eeeeee',
            },
        },
    )
    dress_target >> dressed_body
    dress_references >> dressed_body.source()
    shoes >> dressed_body.maps.add(depth=0, side='both', color='#f5f5f0')
    trousers >> dressed_body.maps.add(depth=1, side='both', color='#353840')
    shirt_front >> dressed_body.maps.add(
        depth=2, side='front', color='#93394f')
    shirt_back >> dressed_body.maps.add(depth=2, side='back', color='#93394f')
    glasses_front >> dressed_body.maps.add(
        depth=3, side='front', color='#28212b')

    outfit = Img2Img(
        name='outfit',
        spec={
            'model': {
                'path': '~/models/juggernaut/juggernautXL_ragnarokBy.safetensors',
                'device': 'cuda',
                'dtype': 'bf16',
            },
            'prompt': [
                'Full-body studio photograph of a person in the same pose and framing.',
                'A burgundy short-sleeve cotton T-shirt, charcoal trousers and off-white sneakers.',
                'Dark round sunglasses.',
                'Natural garment fit, realistic fabric folds, soft light, light gray backdrop.',
            ],
            'negative_prompt': ['mannequin, plastic skin, blurry fabric, cropped feet'],
            'params': {
                'steps': 30,
                'cfg': 5.0,
                'strength': 0.45,
                'long_side': 1024,
            },
            'seed': 12345,
        },
    )
    dressed_body >> outfit


with DAG(
    name='body_geometry_map_hair',
    out_dir=ROOT / 'outputs' / 'body_geometry_map_hair',
):
    hair_front = FileImage(name='hair_front', path=MAP_HAIR_FRONT)
    hair_back = FileImage(name='hair_back', path=MAP_HAIR_BACK)

    flip = FlipImage(name='flip', spec={'axis': 'horizontal'})

    hair_mesh = TwoViewMesh(
        name='hair_mesh',
        spec={
            'model': {'device': 'cuda'},
            'debug': {'save_debug': True},
        },
    )
    hair_front >> hair_mesh
    hair_back >> flip >> hair_mesh.back()

    hair_target = FileImage(name='hair_target', path=TARGET_IMG)
    mannequin_with_hair = MHRMannequinRender(name='mannequin_with_hair', spec=BODY_SPEC)
    hair_target >> mannequin_with_hair
    hair_mesh >> mannequin_with_hair.wearables.add(key='hair', mode='hair')
