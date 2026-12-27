"""Equal-shape CRAFT batching without changed resize, padding or thresholds."""

import numpy as np


def polygons(detector, images):
    from easyocr.detection import test_net
    from ..image_forensics.text_regions import CONFIG

    if not images or len({im.shape for im in images}) != 1:
        raise ValueError("CRAFT batches require identical original image shapes")
    rgb = np.stack([np.ascontiguousarray(im[:, :, ::-1]) for im in images])
    width = rgb.shape[2]
    output = [[] for _ in images]
    with detector.torch.inference_mode():
        for turns in (0, 1):
            view = np.ascontiguousarray(np.rot90(rgb, turns, axes=(1, 2)))
            _, groups = test_net(
                CONFIG["canvas"],
                CONFIG["magnification"],
                detector.reader.detector,
                view,
                CONFIG["text_threshold"],
                CONFIG["link_threshold"],
                CONFIG["low_text"],
                True,
                detector.device,
            )
            for result, group in zip(output, groups):
                for polygon in group:
                    p = np.asarray(polygon, dtype=float).reshape(-1, 2)
                    if turns:
                        p = np.column_stack([width - 1 - p[:, 1], p[:, 0]])
                    result.append(p.tolist())
    return output


def localize(store, images):
    """Compute misses together, then use the canonical atomic record writer.

    A concurrent cache writer can win after lookup; it returns its validated
    identical record. Batches never overwrite a completed incompatible artifact.
    """
    from ..image_forensics.text_regions import TextRegionStore

    missing = {
        image.pixel_sha256: image for image in images if store.lookup(image.pixel_sha256) is None
    }
    shapes = {im.pixels.shape for im in images}
    if len(shapes) != 1:
        raise ValueError("CRAFT batch shape mismatch")
    detected = polygons(store.detector, [im.pixels for im in missing.values()]) if missing else []
    results = dict(zip(missing, detected))
    output = []
    for image in images:
        # The injected detector only returns this image's computed polygons.
        # All mask encoding, content hashes, guards and locks stay canonical.
        writer = TextRegionStore(
            store.root, lambda pixels: results[image.pixel_sha256], store.signature
        )
        output.append(writer.localize(image))
    return output
