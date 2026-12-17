"""Batch processing list for the November 2026 APS glycerol SAXS run.

Run from the Code directory:
    python run_saxs_batch.py --dry-run
    python run_saxs_batch.py

Or from a notebook:
    from run_saxs_batch import run_batch
    run_batch()

Ranges are inclusive, grouped by nominal temperature and sample load.
Scans below 106 and files outside the supplied setpoint tolerance are
not included. Attenuation-11 scans within a range are left in the range;
xpcs_funs.average_saxs_scans skips those acquisitions automatically.
"""
from pathlib import Path
import argparse
import re


# (nominal temperature K, sample, first scan, last scan)
SCAN_RANGES = [
    (170, "4mil_glyc2", 106, 107),
    (170, "4mil_glyc6", 147, 168),
    (170, "4mil_glyc6", 170, 174),

    (175, "4mil_glyc2", 109, 112),
    (175, "4mil_glyc6", 186, 197),
    (175, "4mil_glyc6", 282, 293),

    (180, "4mil_glyc2", 113, 121),

    (185, "4mil_glyc6", 198, 208),
    (185, "4mil_glyc6", 294, 305),

    (190, "4mil_glyc2", 122, 130),

    (195, "4mil_glyc6", 210, 212),
    (195, "4mil_glyc6", 214, 221),
    (195, "4mil_glyc6", 229, 231),
    # Scan 233 has only attenuation-11 data; no usable acquisitions.
    (195, "4mil_glyc6", 306, 306),
    (195, "4mil_glyc6", 308, 313),

    (200, "4mil_glyc2", 131, 135),

    (205, "4mil_glyc6", 246, 257),

    (215, "4mil_glyc6", 258, 269),

    (220, "4mil_glyc6", 175, 185),

    (225, "4mil_glyc6", 270, 281),

    # Keep different room-temperature sample loads separate.
    (300, "4mil_glyc3", 139, 140),
    (300, "4mil_glyc4", 141, 142),
    (300, "4mil_glyc5", 143, 143),
    (300, "4mil_glyc5", 145, 145),
    (300, "4mil_glyc6", 146, 146),
]


def make_file_filter(temperature, sample):
    """Select only standard per-acquisition files for this sample/setpoint.

    The original listing used a ±1 K tolerance about the setpoint.
    Do not include aggregate or segmented HDF files, to avoid counting
    an acquisition twice. Include a0011 here so the original workflow
    can handle its known attenuation/configuration exclusion.
    """
    pattern = re.compile(
        rf"A\d{{4}}_{re.escape(sample)}(?:_.*?)?_a(?:0001|0011)"
        r"_T(\d+)K_f\d+_r\d+_results\.hdf$"
    )

    def file_filter(path):
        match = pattern.fullmatch(path.name)
        return match is not None and abs(int(match.group(1)) - temperature) <= 1

    return file_filter


def run_batch(*, base_dir=None, output_dir=None, overwrite=False,
              dry_run=False):
    """Process the scan groups; return a summary of completed/skipped/failed.

    By default, skip existing result archives, so an interrupted batch
    can be resumed. A failure in one group is reported and does not
    prevent later groups from being processed.
    """
    output_dir = (
        Path(__file__).resolve().parent.parent / "Results"
        if output_dir is None else Path(output_dir)
    )
    summary = {"completed": [], "skipped": [], "failed": [], "planned": []}

    # Import the beamline dependencies only when actually processing.
    if not dry_run:
        from saxs_workflow import process_saxs

    print(f"Output directory: {output_dir}")
    print(f"Datasets in processing list: {len(SCAN_RANGES)}")

    for i, (temperature, sample, first, last) in enumerate(SCAN_RANGES, 1):
        label = f"{temperature} K | {sample} | {first:04d}-{last:04d}"
        output_file = output_dir / f"SAXS_{first:04d}-{last:04d}_masked.npz"
        print(f"\n[{i:02d}/{len(SCAN_RANGES)}] {label}", flush=True)

        if output_file.exists() and not overwrite:
            print(f"Skipping existing file: {output_file.name}")
            summary["skipped"].append(output_file)
            continue

        if dry_run:
            print(f"Would create: {output_file.name}")
            summary["planned"].append(output_file)
            continue

        try:
            saved_file = process_saxs(
                first, last,
                base_dir=base_dir,
                output_dir=output_dir,
                file_filter=make_file_filter(temperature, sample),
                overwrite=overwrite,
            )
            summary["completed"].append(saved_file)
        except Exception as exc:
            print(f"FAILED: {type(exc).__name__}: {exc}", flush=True)
            summary["failed"].append((label, str(exc)))

    print("\nBatch summary")
    for key, items in summary.items():
        print(f"  {key.capitalize():10s}: {len(items)}")
    if summary["failed"]:
        print("\nFailed datasets:")
        for label, error in summary["failed"]:
            print(f"  {label}: {error}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = run_batch(
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    raise SystemExit(bool(summary["failed"]))
