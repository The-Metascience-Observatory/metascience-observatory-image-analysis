"""Sampling geometry shared by visual measurements, separate from pixel values."""
import numpy as np


def neighborhood(valid, radius):
    if valid is None:
        return None
    import cv2
    radius = int(np.ceil(radius))
    return cv2.erode(np.asarray(valid, np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)


def resize_valid(valid, shape):
    if valid is None:
        return None
    import cv2
    return cv2.resize(np.asarray(valid, np.float32), (shape[1], shape[0]),
                      interpolation=cv2.INTER_AREA) >= 1.-1e-7


def aligned(valid_a, valid_b, matrix, shape_a, shape_b, *, flip=False):
    import cv2
    a = np.ones(shape_a, bool) if valid_a is None else np.asarray(valid_a, bool)
    b = np.ones(shape_b, bool) if valid_b is None else np.asarray(valid_b, bool)
    if a.shape != tuple(shape_a) or b.shape != tuple(shape_b):
        raise ValueError('Eligibility and analysis pixel dimensions differ')
    if flip:
        b = b[:, ::-1]
    # Require every bilinear contributor to be eligible, including coverage.
    warped = cv2.warpAffine(a.astype(np.float32), matrix, (shape_b[1], shape_b[0]),
                            flags=cv2.INTER_LINEAR, borderValue=0)
    return (warped >= 1.-1e-7) & b
