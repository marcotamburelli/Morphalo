"""
Fit an Anny mannequin to one photograph and inspect the reconstruction.

Run from the repository root with the same target as the MHR example:

    ./bin/run_dag.sh demo.10B_anny_body_reconstruction --dag anny_body_reconstruction

Set SOURCE_VIEWS to a full-body photograph and install the MediaPipe pose
task with ./fetch_media_pipe.sh. The reconstruction node handles person
detection, landmark initialization, surface estimation and fitting.

The outputs/anny_body_reconstruction/body directory contains the fitted
channels in a .pt file and a JSON sidecar. Follow debug.source_views in
the sidecar to inspect the twelve diagnostic images. Check alignment_region,
alignment_front and alignment_side before comparing initial_overlay
with fitted_overlay, then check fitted_side for depth errors.
"""

from pathlib import Path

from morphalo.dag import DAG
from morphalo.nodes import FileImage
from morphalo.nodes.modeling3d.anny_body_reconstruction import \
    AnnyBodyReconstruction

ROOT = Path(__file__).resolve().parents[1]
SOURCE_VIEWS = '~/images/xxx_40.jpg'

with DAG(
    name='anny_body_reconstruction',
    out_dir=ROOT / 'outputs' / 'anny_body_reconstruction',
):
    references = FileImage(name='references', path=SOURCE_VIEWS)

    body = AnnyBodyReconstruction(
        name='body',
        spec={
            'model': {
                'device': 'cuda',
                'pose_landmarker_task': '~/models/mediapipe/pose_landmarker_heavy.task',
            },
            'params': {
                'outputs': ['anthropometry', 'pose', 'camera'],
            },
            'debug': {'save_debug': True},
        },
    )

    references >> body
