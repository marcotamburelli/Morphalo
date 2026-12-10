import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageColor


@dataclass(frozen=True)
class CropBorder:
    """
    Rendering settings for a crop border.

    Attributes
    ----------
    color : str
        RGB contour color in ``'#RRGGBB'`` format.
    width : int or None
        Stroke width in pixels. If ``None``, use 0.4% of the longer image
        side, rounded to the nearest pixel with a minimum of 2 pixels.
    """
    color: str
    width: int | None

    def as_params(self) -> dict:
        """
        Return the border settings for the node metadata.

        Returns
        -------
        dict
            Settings under ``border_color`` and ``border_width``. An automatic
            width is represented by ``None``.
        """
        return {'border_color': self.color, 'border_width': self.width}

    def draw(self, rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
        """
        Draw the external contours of the prepared positive mask.

        Parameters
        ----------
        rgb : np.ndarray
            Full-frame RGB image as an ``(H, W, 3)`` uint8 array.
        mask : np.ndarray
            Prepared positive mask as an ``(H, W)`` uint8 array in the same
            coordinates. Pixels at or above 128 out of 255 form the foreground
            used for contour extraction.

        Returns
        -------
        PIL.Image.Image
            Full-frame RGB image with antialiased contours drawn on a copy.

        Raises
        ------
        ValueError
            If the thresholded mask has no contours.

        Notes
        -----
        Gaussian smoothing applied to the mask upstream can round corners or
        remove thin features at the threshold. Contours are then drawn with
        antialiasing and the configured stroke width.
        """
        width = self.width

        if width is None:
            width = max(2, round(max(rgb.shape[:2]) * 0.004))

        binary_mask = (mask >= 128).astype(np.uint8)
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            raise ValueError('Cannot draw a crop border around an empty mask')

        annotated = rgb.copy()
        cv2.drawContours(
            annotated, contours, -
            1, ImageColor.getrgb(self.color), width, cv2.LINE_AA,
        )

        return Image.fromarray(annotated)


def read_crop_border(params: dict, *, mode: str, node_id: str) -> CropBorder | None:
    """
    Read and validate border settings for a crop node.

    Parameters
    ----------
    params : dict
        Node parameters. ``border_color`` defaults to ``'#FF0000'`` and
        ``border_width`` defaults to automatic sizing.
    mode : str
        Crop output mode. Border settings are read only in ``'border'`` mode.
    node_id : str
        Node identifier used in validation errors.

    Returns
    -------
    CropBorder or None
        Validated border settings in ``'border'`` mode. Other modes return
        ``None``.

    Raises
    ------
    ValueError
        If the color is outside the ``'#RRGGBB'`` format or the explicit width
        lies outside the integer range from 1 to 32767.
    """
    if mode != 'border':
        return None

    return parse_crop_border(
        color=params.get('border_color', '#FF0000'),
        width=params.get('border_width'),
        node_id=node_id,
    )


def parse_crop_border(*, color: str, width: int | None, node_id: str) -> CropBorder:
    """
    Validate contour settings from a crop mode or an annotation slot.

    Parameters
    ----------
    color : str
        RGB contour color in ``'#RRGGBB'`` format.
    width : int or None
        Integer stroke width from 1 to 32767 pixels, or ``None`` for automatic
        width.
    node_id : str
        Node or slot identifier used in validation errors.

    Returns
    -------
    CropBorder
        Validated contour settings.

    Raises
    ------
    ValueError
        If the color or width is invalid.
    """

    if not isinstance(color, str) or re.fullmatch(r'#[0-9a-fA-F]{6}', color) is None:
        raise ValueError(
            f"'{node_id}': border_color must use the #RRGGBB format")

    if width is not None and (type(width) is not int or not 1 <= width <= 32767):
        raise ValueError(
            f"'{node_id}': border_width must be an integer from 1 to 32767"
        )

    return CropBorder(color=color, width=width)
