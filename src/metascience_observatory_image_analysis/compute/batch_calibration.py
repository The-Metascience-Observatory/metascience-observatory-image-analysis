"""Shape-specific CRAFT batch qualification, bounded by actual device admission."""

from collections import defaultdict
from pathlib import Path
import math
import time
import statistics


def measure(refs, cpu_records, execution, hardware, client, cache_root, serial_seconds=None):
    from ..image_forensics.text_regions import signature

    groups = defaultdict(list)
    for ref in refs:
        groups[tuple(ref["shape"])].append(ref)
    expected = {row["pixel_sha256"]: row["mask_sha256"] for row in cpu_records}
    batches = {}
    for shape, group in groups.items():
        if len(group) < 2:
            continue
        sizes = [1]
        trials = []
        estimates = []
        for size in (2, 4, 8, 16, 32):
            # Different images, not repeated cached copies, qualify a shape.
            if size > len(group):
                break
            success = True
            for repeat in range(2):
                selected = group[repeat % len(group) :] + group[: repeat % len(group)]
                selected = selected[:size]
                cache = Path(cache_root) / f"{shape}-{size}-{repeat}"
                task = dict(
                    workload="craft",
                    path=selected[0]["path"],
                    paths=[r["path"] for r in selected],
                    signature=signature(execution),
                    cache_root=str(cache),
                    execution=execution.record(),
                    hardware=hardware,
                    timeout=180,
                    device_peak_bytes=3 * 1024**3,
                )
                start = time.monotonic()
                try:
                    result = client.execute(task)
                    equal = all(
                        row["record"]["status"] == "measured"
                        and row["record"]["mask_sha256"] == expected[row["record"]["pixel_sha256"]]
                        for row in result["records"]
                    )
                    peak = result["compute"].get("device_peak_incremental")
                    if peak is None:
                        raise RuntimeError("Backend has no measured incremental batch memory")
                    estimates.append(math.ceil(1.3 * peak / size) + 64 * 1024**2)
                    trials.append(
                        dict(
                            size=size,
                            repeat=repeat,
                            seconds=time.monotonic() - start,
                            identical_masks=equal,
                            compute=result["compute"],
                            serial_seconds=sum(
                                (serial_seconds or {}).get(r["sha"], 0) for r in selected
                            ),
                        )
                    )
                    success = success and equal
                except (RuntimeError, MemoryError, TimeoutError) as exc:
                    trials.append(
                        dict(size=size, repeat=repeat, incomplete=f"{type(exc).__name__}: {exc}")
                    )
                    success = False
                if not success:
                    break
            if not success:
                break
            sizes.append(size)
        speedups = {
            size: statistics.median(
                r["serial_seconds"] / r["seconds"]
                for r in trials
                if r["size"] == size and "serial_seconds" in r
            )
            for size in sizes
            if size > 1
        }
        fastest = max(speedups, key=speedups.get) if speedups else 1
        selected_size = fastest if speedups.get(fastest, 0) > 1.05 else 1
        batches["x".join(map(str, shape))] = dict(
            sizes=sizes,
            selected_size=selected_size,
            enabled_sizes=[1] + [n for n in sizes if speedups.get(n, 0) > 1.05],
            speedups=speedups,
            identical_masks=len(sizes) > 1,
            trials=trials,
            unique_images=len(group),
            incremental_bytes_per_image=max(estimates, default=3 * 1024**3),
        )
    return batches
