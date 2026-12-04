import numpy as np


def mirror_hsi(height, width, band, input_normalize, patch=5):
    padding = patch // 2
    mirror_hsi = np.zeros(
        (height + 2 * padding, width + 2 * padding, band), dtype=float
    )
    # Copy the original image into the center.
    mirror_hsi[
        padding : (padding + height), padding : (padding + width), :
    ] = input_normalize
    # Mirror the left edge.
    for i in range(padding):
        mirror_hsi[padding : (height + padding), i, :] = input_normalize[
            :, padding - i - 1, :
        ]
    # Mirror the right edge.
    for i in range(padding):
        mirror_hsi[
            padding : (height + padding), width + padding + i, :
        ] = input_normalize[:, width - 1 - i, :]
    # Mirror the top edge.
    for i in range(padding):
        mirror_hsi[i, :, :] = mirror_hsi[padding * 2 - i - 1, :, :]
    # Mirror the bottom edge.
    for i in range(padding):
        mirror_hsi[height + padding + i, :, :] = mirror_hsi[
            height + padding - 1 - i, :, :
        ]

    return mirror_hsi
