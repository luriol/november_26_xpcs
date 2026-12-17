"""Batch-ready SAXS processing for the November 2026 APS XPCS run.

Place this module alongside xpcs_funs.py. No plotting is performed.
"""
from pathlib import Path
from types import SimpleNamespace
from operator import index
import socket

import numpy as np
from scipy.ndimage import uniform_filter

import xpcs_funs as xfuns


# EIGER 4M detector geometry: slice stops are exclusive.
X_RANGES = ((0, 513), (515, 1028), (1040, 1553), (1555, 2068))
Y_RANGES = ((0, 512), (550, 1062), (1100, 1612), (1650, 2162))
DETECTOR_SHAPE = (2162, 2068)


def default_base_dir():
    """Use the same paths as process_SAXS.ipynb."""
    if socket.gethostname().lower() == "mica.xray.aps.anl.gov":
        return Path.home() / "Runs" / "2026-03" / "XPCS" / "Multitau"
    return (
        Path.home()
        / "OneDrive - Northern Illinois University"
        / "Lurio Research Group - November 2026 run"
        / "XPCS"
        / "Multitau"
    )


def make_saxs_mask(saxs, mask, sqmap, q, *, boxcar_width=30,
                   log_cutoff_high=0.04, pad_half_width=30, pad_height=30):
    """Apply the approved characterize_detector_clean.ipynb algorithm.

    Inputs are the unsmoothed SAXS image, the original good-pixel mask,
    the one-based static Q label map, and the list of static Q values.
    True means good in detector_mask/final_mask and rejected in pad_mask/
    bragg_mask. No low-intensity rejection, region growth, or dilation.
    """
    saxs = np.asarray(saxs, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    sqmap = np.asarray(sqmap)
    q = np.asarray(q).ravel()

    if not (saxs.shape == mask.shape == sqmap.shape == DETECTOR_SHAPE):
        raise ValueError(f"Expected matching arrays of shape {DETECTOR_SHAPE}")
    if not len(q):
        raise ValueError("No static Q partitions")
    boxcar_width = index(boxcar_width)
    pad_half_width = index(pad_half_width)
    pad_height = index(pad_height)
    if boxcar_width < 1 or not (0 <= pad_half_width <= 513) or not (0 <= pad_height <= 512):
        raise ValueError("Invalid boxcar or pad dimensions")
    if not np.isfinite(log_cutoff_high) or log_cutoff_high <= 0:
        raise ValueError("log_cutoff_high must be positive and finite")

    # Repeated rectangular pads on the two physical modules in each row.
    pad_mask = np.zeros_like(mask)
    for y0, _ in Y_RANGES:
        for x0 in (0, 1040):
            pad_mask[y0:y0 + pad_height,
                     x0 + 514 - pad_half_width:x0 + 514 + pad_half_width] = True
            pad_mask[y0:y0 + pad_height,
                     x0 + 1028 - pad_half_width:x0 + 1028] = True
    detector_mask = mask & ~pad_mask

    # Mask-aware boxcar, independently within the 16 active regions.
    saxs_smooth = np.full(saxs.shape, np.nan)
    for y0, y1 in Y_RANGES:
        for x0, x1 in X_RANGES:
            region = np.s_[y0:y1, x0:x1]
            img = saxs[region]
            valid = detector_mask[region] & np.isfinite(img)
            numerator = uniform_filter(
                np.where(valid, img, 0.0), size=boxcar_width, mode="constant"
            )
            denominator = uniform_filter(
                valid.astype(float), size=boxcar_width, mode="constant"
            )
            smooth = np.full(img.shape, np.nan)
            np.divide(numerator, denominator, out=smooth, where=denominator > 0)
            saxs_smooth[region] = np.where(valid, smooth, np.nan)

    # Median normalization in each Q partition across the entire detector.
    normalized_saxs = np.full(saxs.shape, np.nan)
    median_I = np.full(len(q), np.nan)
    eligible = detector_mask & np.isfinite(saxs_smooth) & (saxs_smooth > 0)
    for i in range(len(q)):
        valid = eligible & (sqmap == i + 1)
        if valid.any():
            median_I[i] = np.median(saxs_smooth[valid])
            normalized_saxs[valid] = saxs_smooth[valid] / median_I[i]

    scored = detector_mask & np.isfinite(normalized_saxs)
    bragg_mask = scored & (normalized_saxs > 10**log_cutoff_high)
    final_mask = detector_mask & ~bragg_mask

    return {
        "pad_mask": pad_mask,
        "detector_mask": detector_mask,
        "bragg_mask": bragg_mask,
        "final_mask": final_mask,
        "scored_mask": scored,
        "median_I": median_I,
    }


def process_saxs(start_scan, end_scan=None, *, base_dir=None, output_dir=None,
                 file_filter=None, boxcar_width=30, log_cutoff_high=0.04,
                 pad_half_width=30, pad_height=30,
                 require_all_acquisitions=True, overwrite=False):
    """Load acquisitions, mask Bragg scattering, circularly average, save NPZ.

    start_scan, end_scan : int
        Inclusive scan-number range; omit end_scan for a single scan.
    base_dir : path, optional
        Directory containing the HDF files. Defaults to the host-specific
        path in process_SAXS.ipynb.
    output_dir : path, optional
        Defaults to the Results directory alongside the Code directory
        containing this module.
    file_filter : callable, optional
        Passed to xfuns.average_saxs_scans; receives each candidate Path.
    require_all_acquisitions : bool
        By default, reject pixels missing data from any loaded acquisition,
        as in the older process_SAXS notebook. Set False to use partial
        coverage; in that case the mask is derived from the acquisition
        mean rather than the sum to avoid coverage-dependent thresholds.
    overwrite : bool
        Allow replacing an existing output archive (default False).

    Returns
    -------
    pathlib.Path
        Path to SAXS_<start>-<end>_masked.npz.

    Notes
    -----
    Reuses xfuns.average_saxs_scans, including its file-selection rules,
    attenuation-10 exclusion and metadata consistency checks. Each loaded
    acquisition contributes equally after attenuation/exposure normalization.
    The summed image is a sum of normalized rates, NOT raw photon counts.
    All original metadata and original (unremasked) 1D curves are preserved.
    """
    start_scan = index(start_scan)
    end_scan = start_scan if end_scan is None else index(end_scan)
    if start_scan < 0 or end_scan < start_scan:
        raise ValueError("Scan numbers must satisfy 0 <= start_scan <= end_scan")

    base_dir = default_base_dir() if base_dir is None else Path(base_dir)
    output_dir = (
        Path(__file__).resolve().parent.parent / "Results"
        if output_dir is None else Path(output_dir)
    )
    output_file = output_dir / f"SAXS_{start_scan:04d}-{end_scan:04d}_masked.npz"
    if output_file.exists() and not overwrite:
        raise FileExistsError(f"{output_file} already exists; use overwrite=True")

    # The existing loader normalizes each image by attenuation / exposure.
    results = xfuns.average_saxs_scans(
        range(start_scan, end_scan + 1), base_dir, file_filter=file_filter
    )
    saxs_avg = np.asarray(results["saxs_2d_avg"], dtype=float)
    n_valid_2d = np.asarray(results["n_valid_2d"])
    original_mask = np.asarray(results["mask"], dtype=bool)
    sqmap = np.asarray(results["sqmap"])
    q = np.asarray(results["sqlist"]).ravel()
    n_acquisitions = int(results["n_acquisitions"])

    if not (saxs_avg.shape == n_valid_2d.shape == original_mask.shape
            == sqmap.shape == DETECTOR_SHAPE):
        raise ValueError(f"Unexpected detector shape; expected {DETECTOR_SHAPE}")
    if n_acquisitions < 1 or np.any(n_valid_2d > n_acquisitions):
        raise ValueError("Invalid acquisition counts")
    if not len(q) or not np.issubdtype(sqmap.dtype, np.integer):
        # Accept integer-valued floating maps as well.
        if not len(q) or not np.all(np.isfinite(sqmap) & (sqmap == np.floor(sqmap))):
            raise ValueError("Invalid static Q labels")

    # Recover the accumulated normalized rates from mean * valid count.
    # Pixels with no data have zero sum (n_valid_2d records this explicitly).
    saxs_sum = np.zeros_like(saxs_avg, dtype=float)
    np.multiply(saxs_avg, n_valid_2d, out=saxs_sum,
                where=(n_valid_2d > 0) & np.isfinite(saxs_avg))

    coverage_mask = (n_valid_2d > 0) & np.isfinite(saxs_avg)
    if require_all_acquisitions:
        coverage_mask &= n_valid_2d == n_acquisitions
    input_mask = original_mask & coverage_mask
    if not input_mask.any():
        raise ValueError("No valid pixels after applying acquisition coverage mask")

    # For complete coverage the sum and mean differ only by a constant,
    # so the median-normalized rejection is the same.
    masking_image = saxs_sum if require_all_acquisitions else saxs_avg
    masks = make_saxs_mask(
        masking_image, input_mask, sqmap, q,
        boxcar_width=boxcar_width, log_cutoff_high=log_cutoff_high,
        pad_half_width=pad_half_width, pad_height=pad_height
    )

    # The SAXS 1D curves use ORIGINAL unsmoothed intensities. Restrict to
    # actual static Q labels; final_mask still preserves the geometric
    # acceptance outside the labelled Q bins for any later use.
    final_mask = masks["final_mask"]
    saxs_masked_q = final_mask & (sqmap >= 1) & (sqmap <= len(q))

    def circular_average(image):
        xf = SimpleNamespace(saxs_2d=image, mask=saxs_masked_q,
                             sqmap=sqmap, sqlist=q)
        return xfuns.circular_average_with_mask(xf)

    curve_avg = circular_average(saxs_avg)
    curve_sum = circular_average(saxs_sum)
    counts = curve_avg["counts"]
    if not np.array_equal(counts, curve_sum["counts"]):
        raise ValueError("Inconsistent valid-pixel counts in the two SAXS curves")
    # The helper returns per-pixel means. Recover sums; empty bins sum to
    # zero, with NaN means and zero retained pixel counts.
    I_sum_masked = np.zeros(len(q), dtype=float)
    np.multiply(curve_sum["Iq"], counts, out=I_sum_masked, where=counts > 0)
    I_sum_mean_image_masked = np.zeros(len(q), dtype=float)
    np.multiply(curve_avg["Iq"], counts, out=I_sum_mean_image_masked,
                where=counts > 0)

    # Per-Q diagnostics; fractions refer to the pre-Bragg detector mask.
    def pixel_counts(pixel_mask):
        labels = sqmap[pixel_mask & (sqmap >= 1) & (sqmap <= len(q))]
        return np.bincount(labels.astype(int), minlength=len(q) + 1)[1:]

    n_geometric = pixel_counts(masks["detector_mask"])
    n_scored = pixel_counts(masks["scored_mask"])
    n_rejected = pixel_counts(masks["bragg_mask"])
    rejected_fraction = np.full(len(q), np.nan)
    np.divide(n_rejected, n_geometric, out=rejected_fraction,
              where=n_geometric > 0)

    # Keep all metadata and legacy unremasked curves from the loader.
    results.update(masks)
    results.update({
        "coverage_mask": coverage_mask,
        "input_mask": input_mask,
        "saxs_2d_sum": saxs_sum,
        "q_masked": q,
        "I_avg_masked": curve_avg["Iq"],
        "I_sum_masked": I_sum_masked,
        "I_sum_mean_image_masked": I_sum_mean_image_masked,
        "n_pixels_masked": counts,
        "n_pixels_geometric": n_geometric,
        "n_pixels_scored": n_scored,
        "n_pixels_bragg_rejected": n_rejected,
        "bragg_rejected_fraction": rejected_fraction,
        "boxcar_width": boxcar_width,
        "log_cutoff_high": log_cutoff_high,
        "pad_half_width": pad_half_width,
        "pad_height": pad_height,
        "x_ranges": np.asarray(X_RANGES),
        "y_ranges": np.asarray(Y_RANGES),
        "require_all_acquisitions": require_all_acquisitions,
        "masking_image": "saxs_2d_sum" if require_all_acquisitions else "saxs_2d_avg",
        "intensity_normalization": "attenuation / exposure; equal acquisition weights",
        "workflow_version": "1.0",
    })

    output_dir.mkdir(parents=True, exist_ok=True)
    # Write to an adjacent temporary file, so a processing/write failure
    # does not leave an incomplete final archive.
    import tempfile
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_dir, suffix=".npz", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        np.savez_compressed(tmp_path, **results)
        if output_file.exists() and not overwrite:
            raise FileExistsError(output_file)
        tmp_path.replace(output_file)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    print(f"Saved: {output_file}")
    print(f"Acquisitions: {n_acquisitions}; "
          f"Bragg pixels rejected: {int(n_rejected.sum()):,}; "
          f"pixels retained in Q bins: {int(counts.sum()):,}")
    return output_file
