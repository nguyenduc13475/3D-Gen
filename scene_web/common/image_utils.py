"""Common image processing utilities."""

import numpy as np
from PIL import Image


def resized_mask(mask, size):
    return np.asarray(
        Image.fromarray(np.asarray(mask, bool)).resize(
            tuple(size), Image.Resampling.NEAREST
        ),
        bool,
    )
