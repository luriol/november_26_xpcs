from pathlib import Path
import re
import numpy as np
from pyxpcsviewer.xpcs_file import XpcsFile
import matplotlib.pyplot as plt
import h5py
import hashlib
import shutil
from pathlib import Path

def get_attenuation(filename):
    match = re.search(r"_a(\d{4})_T", filename.name)

    if match is None:
        raise ValueError(f"No attenuation code found in {filename}")

    attenuation_factors = {
        "0001": 1.0,
        "0011": 10.0,
    }
    return attenuation_factors[match.group(1)]

def get_temperature(filename):
    match = re.search(r"_T(\d+)K_", filename.name)

    if match is None:
        raise ValueError(f"No temperature found in {filename}")

    return int(match.group(1))
def load_normalized_file(data_file):

    temperature = get_temperature(data_file)

    xf = XpcsFile(data_file)
    q, Iq, xlabel, ylabel = xf.get_saxs1d_data()

    exposure = xf.t1
    attenuation = get_attenuation(data_file)

    I = Iq[0] * attenuation / exposure

    print(f"{data_file.name}: exposure = {exposure:.6g} s, "
          f"attenuation = {attenuation}, "
          f"T = {temperature} K")

    return q, I, temperature


def load_normalized_scan(scan_number):

    files = sorted(base_dir.glob(f"A{scan_number:04d}_*.hdf"))

    if not files:
        raise FileNotFoundError(f"Scan {scan_number} not found")

    return load_normalized_file(files[0])

def load_dataset_segments(file_number, base_dir):
    """
    Find all segment files for one scan, open segment 0 as the reference
    XpcsFile object, and replace xf.saxs_2d with the average SAXS image
    over all segments.

    Victoria: change base_dir in the notebook to match the location of
    the Multitau directory on your computer.
    """

    prefix = f"A{file_number:04d}_"

    dataset_dirs = sorted(
        [p for p in base_dir.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    )

    if len(dataset_dirs) == 0:
        raise FileNotFoundError(f"No dataset found with prefix {prefix}")

    if len(dataset_dirs) > 1:
        print("Multiple matching dataset directories found:")
        for d in dataset_dirs:
            print("   ", d.name)
        raise RuntimeError("Dataset name is ambiguous.")

    dataset_dir = dataset_dirs[0]
    dataset_name = dataset_dir.name

    print(f"Dataset directory: {dataset_name}")

    hdf_files = sorted(dataset_dir.glob("*_segment_*_results.hdf"))

    if len(hdf_files) == 0:
        raise FileNotFoundError(f"No segment HDF files found in {dataset_dir}")

    segment_numbers = []
    segment_file_paths = []

    for hdf_file in hdf_files:
        match = re.search(r"_segment_(\d+)_results\.hdf$", hdf_file.name)
        if match:
            segment_numbers.append(int(match.group(1)))
            segment_file_paths.append(hdf_file)

    if len(segment_numbers) == 0:
        raise FileNotFoundError("HDF files were found, but no valid segment numbers were detected.")

    segment_numbers = np.array(segment_numbers)

    order = np.argsort(segment_numbers)
    segment_numbers = segment_numbers[order]
    segment_file_paths = [segment_file_paths[i] for i in order]

    print("\nAvailable segment numbers:")
    print(segment_numbers)

    print("\nSegment files:")
    for seg, path in zip(segment_numbers, segment_file_paths):
        print(f"segment {seg:2d} : {path.name}")

    if 0 not in segment_numbers:
        raise RuntimeError("No segment 0 file found to use as the reference object.")

    segment0_index = np.where(segment_numbers == 0)[0][0]
    segment0_file = segment_file_paths[segment0_index]

    xf = XpcsFile(segment0_file)

    saxs_sum = None
    n_segments_summed = 0

    for seg, path in zip(segment_numbers, segment_file_paths):
        print(f"Adding segment {seg}: {path.name}")

        xf_tmp = XpcsFile(path)
        img = np.asarray(xf_tmp.saxs_2d, dtype=float)

        if saxs_sum is None:
            saxs_sum = np.zeros_like(img, dtype=float)

        saxs_sum += img
        n_segments_summed += 1

    saxs_avg = saxs_sum / n_segments_summed
    xf.saxs_2d = saxs_avg

    return xf, dataset_dir, dataset_name, segment_numbers, segment_file_paths, n_segments_summed

def get_n_exposures_from_xf(xf):
    Int_t = np.asarray(xf.Int_t)

    if Int_t.ndim == 1:
        return Int_t.size

    return Int_t.shape[-1]
def make_corner_cut_mask(xf):
    """
    Return detector mask with the bad upper-left corner excluded.

    Assumes:
        True  = valid pixel
        False = masked pixel
    """

    mask0 = np.asarray(xf.mask) > 0

    ny, nx = mask0.shape
    y, x = np.indices((ny, nx))

    x1, y1 = 0, 1900
    x2, y2 = 250, 2150

    slope = (y2 - y1) / (x2 - x1)
    y_line = y1 + slope * (x - x1)

    corner_shadow = (x <= x2) & (y >= y_line)

    custom_mask = mask0 & (~corner_shadow)

    return custom_mask

def plot_newly_rejected_mask(newly_rejected_mask, xf, vmax=None, vmin=None):
    """
    Display:
      1) Newly rejected pixels
      2) Raw SAXS image
      3) SAXS image with rejected pixels removed
      4) Final mask (original mask + new rejection mask)

    Parameters
    ----------
    vmax : float or None
        Maximum intensity used for LogNorm scaling of SAXS images.
    """

    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    img = np.asarray(xf.saxs_2d, dtype=float)

    original_mask = np.asarray(xf.mask) > 0
    final_mask = original_mask & (~newly_rejected_mask)

    masked_img = img * final_mask

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    # --------------------------------------------------
    # 1. Newly rejected pixels
    # --------------------------------------------------
    axes[0].imshow(newly_rejected_mask, origin="lower")
    axes[0].set_title("Newly Rejected Pixels")

    # --------------------------------------------------
    # 2. Raw SAXS image
    # --------------------------------------------------
    raw_vmax = img.max() if vmax is None else vmax

    axes[1].imshow(
        img,
        origin="lower",
        norm=LogNorm(
            vmin=max(img[img > 0].min(), 1e-6) if vmin is None else vmin,
            vmax=raw_vmax if vmax is None else vmax
        )
    )
    axes[1].set_title("Raw SAXS Image")

    # --------------------------------------------------
    # 3. SAXS image after masking
    # --------------------------------------------------
    masked_positive = masked_img[masked_img > 0]

    if masked_positive.size > 0:
        masked_vmin = max(masked_positive.min(), 1e-6)
    else:
        masked_vmin = 1e-6

    masked_vmax = masked_img.max() if vmax is None else vmax
    masked_vmin = masked_vmin if vmin is None else vmin

    axes[2].imshow(
        masked_img,
        origin="lower",
        norm=LogNorm(
            vmin=masked_vmin,
            vmax=masked_vmax
        )
    )
    axes[2].set_title("SAXS × Final Mask")

    # --------------------------------------------------
    # 4. original mask
    # --------------------------------------------------
    axes[3].imshow(original_mask, origin="lower")
    axes[3].set_title("Original Mask")

    for ax in axes:
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")

    plt.tight_layout()

    return fig, axes

def make_phi_boxcar_rejection_mask(
    xf,
    N_effective,
    boxcar_width=25,
    z_target=10,
    step_factor=0.5,
    final_nsigma=4,
    max_iter=100,
    min_pixels=50,
    initial_cutoff=None,
):
    """
    Create a new rejection mask using phi-ordered boxcar averaging inside
    each static q partition.

    If initial_cutoff is not None, points with smoothed_intensity > initial_cutoff
    are excluded from the initial clean-statistics calculation.

    Final rule:
        reject pixel if smoothed_intensity > mean_clean + final_nsigma * sig_clean
    """

    img = np.asarray(xf.saxs_2d, dtype=float)
    sqmap = np.asarray(xf.sqmap)
    mask = np.asarray(xf.mask) > 0
    q = np.asarray(xf.sqlist)
    phi = np.mod(
        np.asarray(xf.qmap.qmap["phi"], dtype=float),
        360.0
    )

    n_bins = len(q)

    newly_rejected_mask = np.zeros_like(mask, dtype=bool)
    per_q_results = []

    for q_index in range(n_bins):
        q_label = q_index + 1

        region = (
            mask
            & (sqmap == q_label)
            & np.isfinite(img)
            & np.isfinite(phi)
        )

        vals = img[region]
        phi_vals = phi[region]

        if vals.size < min_pixels:
            per_q_results.append({
                "q_index": q_index,
                "q_label": q_label,
                "q_value": q[q_index],
                "status": "skipped_too_few_pixels",
                "n_total": vals.size,
            })
            continue

        order = np.argsort(phi_vals)

        vals_sorted = vals[order]
        phi_sorted = phi_vals[order]

        smooth_sorted = boxcar_average(vals_sorted, boxcar_width)

        if initial_cutoff is not None:
            initial_keep = smooth_sorted <= initial_cutoff
            smooth_for_clean = smooth_sorted[initial_keep]
        else:
            initial_keep = np.ones_like(smooth_sorted, dtype=bool)
            smooth_for_clean = smooth_sorted

        if smooth_for_clean.size < min_pixels:
            per_q_results.append({
                "q_index": q_index,
                "q_label": q_label,
                "q_value": q[q_index],
                "status": "skipped_too_few_after_initial_cutoff",
                "n_total": vals.size,
                "n_used_initial": smooth_for_clean.size,
                "initial_cutoff": initial_cutoff,
            })
            continue

        clean = find_clean_stats_from_phi_boxcar(
            smooth_for_clean,
            N_effective=N_effective,
            boxcar_width=boxcar_width,
            z_target=z_target,
            step_factor=step_factor,
            max_iter=max_iter
        )

        if clean is None:
            per_q_results.append({
                "q_index": q_index,
                "q_label": q_label,
                "q_value": q[q_index],
                "status": "failed",
                "n_total": vals.size,
                "n_used_initial": smooth_for_clean.size,
                "initial_cutoff": initial_cutoff,
            })
            continue

        I_final = clean["mean_clean"] + final_nsigma * clean["sig_clean"]

        rejected_sorted = smooth_sorted > I_final

        rejected_unsorted = np.zeros_like(rejected_sorted, dtype=bool)
        rejected_unsorted[order] = rejected_sorted

        full_indices = np.where(region)
        newly_rejected_mask[full_indices] = rejected_unsorted

        per_q_results.append({
            "q_index": q_index,
            "q_label": q_label,
            "q_value": q[q_index],
            "status": "processed",
            "n_total": vals.size,
            "n_used_initial": smooth_for_clean.size,
            "n_initial_cut": vals.size - smooth_for_clean.size,
            "initial_cutoff": initial_cutoff,
            "n_removed": np.sum(rejected_unsorted),
            "fraction_removed": np.sum(rejected_unsorted) / vals.size,
            "I_final": I_final,
            "mean_clean": clean["mean_clean"],
            "sig_clean": clean["sig_clean"],
            "Z_clean": clean["Z_clean"],
            "iterations": len(clean["history"]),
        })

    refined_mask = mask & (~newly_rejected_mask)

    return {
        "newly_rejected_mask": newly_rejected_mask,
        "refined_mask": refined_mask,
        "per_q_results": per_q_results,
    }

def run_phi_boxcar_masking(
    xf,
    N_effective,
    boxcar_width=50,
    z_target=10,
    step_factor=0.5,
    final_nsigma=10,
    max_iter=1000,
    initial_cutoff=100
):
    phi_mask_result = make_phi_boxcar_rejection_mask(
        xf,
        N_effective=N_effective,
        boxcar_width=boxcar_width,
        z_target=z_target,
        step_factor=step_factor,
        final_nsigma=final_nsigma,
        max_iter=max_iter,
        initial_cutoff=initial_cutoff
    )

    newly_rejected_mask = phi_mask_result["newly_rejected_mask"]
    refined_mask = phi_mask_result["refined_mask"]

    n_original_valid = np.sum(np.asarray(xf.mask) > 0)
    n_rejected = np.sum(newly_rejected_mask)

    print(f"Total originally valid pixels: {n_original_valid}")
    print(f"Total newly rejected pixels: {n_rejected}")
    print(f"Fraction rejected: {n_rejected / n_original_valid:.4%}")

    return phi_mask_result

def boxcar_average(y, width):
    """
    Centered boxcar average with edge normalization.
    """
    y = np.asarray(y, dtype=float)

    kernel = np.ones(width, dtype=float)

    numerator = np.convolve(y, kernel, mode="same")
    denominator = np.convolve(np.ones_like(y), kernel, mode="same")

    return numerator / denominator

def find_clean_stats_from_phi_boxcar(
    smooth_vals,
    N_effective,
    boxcar_width,
    z_target=10,
    step_factor=0.5,
    max_iter=100
):
    """
    Given boxcar-smoothed intensity values in one q-bin, estimate the clean
    distribution by lowering a temporary cutoff until the observed std is
    close enough to the expected photon-statistical std.

    Photon statistics are adjusted by:
        N_effective * boxcar_width

    because each smoothed point averages over boxcar_width pixels and
    N_effective exposures.
    """

    smooth_vals = np.asarray(smooth_vals, dtype=float)
    smooth_vals = smooth_vals[np.isfinite(smooth_vals)]

    if smooth_vals.size < 3:
        return None

    N_total = N_effective * boxcar_width

    # Start at the mean
    I_cut = np.mean(smooth_vals)
    #I_cut = np.max(smooth_vals)

    history = []

    for iteration in range(max_iter):
        kept = smooth_vals <= I_cut
        vals_kept = smooth_vals[kept]

        if vals_kept.size < 3:
            break

        mean = np.mean(vals_kept)
        sig = np.std(vals_kept, ddof=1)

        sig0 = np.sqrt(mean / N_total)
        sigsig0 = sig0 / np.sqrt(2 * (vals_kept.size - 1))

        Z = (sig - sig0) / sigsig0

        history.append({
            "iteration": iteration,
            "I_cut": I_cut,
            "mean": mean,
            "sig": sig,
            "sig0": sig0,
            "sigsig0": sigsig0,
            "Z": Z,
            "n_kept": vals_kept.size,
        })

        if Z <= z_target:
            break

        I_cut = I_cut - step_factor * sig

    if len(history) == 0:
        return None

    final = history[-1]

    return {
        "mean_clean": final["mean"],
        "sig_clean": final["sig"],
        "sig0_clean": final["sig0"],
        "sigsig0_clean": final["sigsig0"],
        "Z_clean": final["Z"],
        "I_temp": final["I_cut"],
        "history": history,
    }

from scipy.ndimage import binary_dilation, binary_closing

def expand_and_close_rejected_mask(
    newly_rejected_mask,
    buffer_pixels=25,
    closing_pixels=25,
):
    """
    Expand a boolean rejection mask and then close small holes/gaps.

    Parameters
    ----------
    newly_rejected_mask : ndarray of bool
        Boolean mask where True indicates pixels to reject.

    buffer_pixels : int, optional
        Number of pixels to expand in all directions. For example,
        buffer_pixels=25 uses a 51 x 51 dilation window.

    closing_pixels : int, optional
        Size of the square structuring element used for binary closing.
        For example, closing_pixels=25 uses a 25 x 25 closing window.

    Returns
    -------
    closed_rejected_mask : ndarray of bool
        Boolean rejection mask after dilation and closing.
    """
    newly_rejected_mask = np.asarray(newly_rejected_mask, dtype=bool)

    dilation_structure = np.ones(
        (2 * buffer_pixels + 1, 2 * buffer_pixels + 1),
        dtype=bool,
    )

    expanded_rejected_mask = binary_dilation(
        newly_rejected_mask,
        structure=dilation_structure,
    )

    closing_structure = np.ones(
        (closing_pixels, closing_pixels),
        dtype=bool,
    )

    closed_rejected_mask = binary_closing(
        expanded_rejected_mask,
        structure=closing_structure,
    )

    return closed_rejected_mask

def circular_average_with_mask(xf, extra_rejection_mask=None):
    """
    Calculate I(q) using xf.saxs_2d, xf.sqmap, xf.sqlist, xf.mask,
    and an optional extra rejection mask.

    Parameters
    ----------
    xf : XpcsFile
        Loaded XpcsFile object.

    extra_rejection_mask : array-like of bool, optional
        True where pixels should be additionally rejected.

    Returns
    -------
    result : dict
        q, Iq, counts
    """

    img = np.asarray(xf.saxs_2d, dtype=float)
    sqmap = np.asarray(xf.sqmap)
    original_mask = np.asarray(xf.mask) > 0
    q = np.asarray(xf.sqlist)

    n_bins = len(q)

    if extra_rejection_mask is None:
        extra_good_mask = np.ones_like(original_mask, dtype=bool)
    else:
        extra_rejection_mask = np.asarray(extra_rejection_mask, dtype=bool)
        extra_good_mask = ~extra_rejection_mask

    # Important: original mask AND new mask
    combined_mask = original_mask & extra_good_mask

    valid = combined_mask & (sqmap > 0) & np.isfinite(img)

    bin_index = sqmap[valid].astype(int)
    intensity = img[valid]

    counts = np.bincount(bin_index, minlength=n_bins + 1)[1:n_bins + 1]
    sums = np.bincount(
        bin_index,
        weights=intensity,
        minlength=n_bins + 1
    )[1:n_bins + 1]

    Iq = np.full(n_bins, np.nan)
    good_bins = counts > 0
    Iq[good_bins] = sums[good_bins] / counts[good_bins]

    return {
        "q": q,
        "Iq": Iq,
        "counts": counts,
        "combined_mask": combined_mask,
    }

def plot_circular_average_with_extra_mask(
    xf,
    extra_rejection_mask=None,
    q_range=None,
    figsize=(8, 5),
):
    """
    Compute and plot a circular average using an additional rejection mask.

    Parameters
    ----------
    xf : XpcsFile
        pyXPCSViewer XpcsFile object containing the SAXS data.

    extra_rejection_mask : ndarray of bool, optional
        Boolean mask where True indicates pixels to reject in addition
        to the base detector mask.

    q_range : tuple (qmin, qmax), optional
        If provided, set the x-axis limits to this range.

    figsize : tuple, optional
        Figure size passed to matplotlib.

    Returns
    -------
    result : dict
        Dictionary returned by circular_average_with_mask() containing
        at least:
            - "q"
            - "Iq"

    fig : matplotlib.figure.Figure
        The generated figure.

    ax : matplotlib.axes.Axes
        The generated axes.
    """
    # Compute circular average with additional masking
    result = circular_average_with_mask(
        xf,
        extra_rejection_mask=extra_rejection_mask,
    )

    q_refined = result["q"]
    Iq_refined = result["Iq"]

    # Original stored SAXS curve from the file
    q_original = xf.saxs_1d["q"]
    Iq_original = xf.saxs_1d["Iq"][0]

    # Create plot
    fig, ax = plt.subplots(figsize=figsize)

    ax.semilogy(
        q_original,
        Iq_original,
        "o-",
        label="Original segment-0 stored S(q)",
    )

    ax.semilogy(
        q_refined,
        Iq_refined,
        "o-",
        label="New mask S(q)",
    )

    ax.set_xlabel("q")
    ax.set_ylabel("I(q)")
    ax.legend()

    if q_range is not None:
        ax.set_xlim(*q_range)

    fig.tight_layout()
    plt.show()

    return result, fig, ax




def write_refined_qmap(
    final_good_mask,
    file_number,
    save_dir=None,
    original_qmap_filename="eiger4m_qmap_S30x1_D3x1_new.hdf",
    output_filename=None,
    verify=True,
    verbose=True,
):
    """
    Write a new qmap HDF file using a refined detector mask.

    The function:
    1. Copies the original qmap file.
    2. Replaces /qmap/mask with final_good_mask.
    3. Zeros masked pixels in static_roi_map and dynamic_roi_map.
    4. Recomputes the MD5 hash stored in /qmap.attrs['hash'].
    5. Optionally verifies the saved contents.

    Parameters
    ----------
    final_good_mask : ndarray of bool
        Final detector mask where True indicates good pixels.

    file_number : str
        Dataset identifier such as "A0198". Used to construct the
        default output filename: qmap_A0198.hdf

    save_dir : str or Path, optional
        Directory containing the original qmap file and where the new
        qmap will be written. If None, defaults to the XPCS directory
        in the user's OneDrive.

    original_qmap_filename : str, optional
        Name of the template qmap file to copy.

    output_filename : str, optional
        Name of the output file. If None, uses qmap_{file_number}.hdf

    verify : bool, optional
        If True, reopen the file and perform consistency checks.

    verbose : bool, optional
        If True, print diagnostic information.

    Returns
    -------
    output_qmap_file : Path
        Full path to the newly written qmap file.
    """
    # ------------------------------------------------------------------
    # Default directory
    # ------------------------------------------------------------------
    if save_dir is None:
        save_dir = (
            Path.home()
            / "OneDrive - Northern Illinois University"
            / "Lurio Research Group - March 2026 run"
            / "XPCS"
        )
    else:
        save_dir = Path(save_dir)

    # ------------------------------------------------------------------
    # File names
    # ------------------------------------------------------------------
    original_qmap_file = save_dir / original_qmap_filename

    if output_filename is None:
        output_filename = f"qmap_{file_number}.hdf"

    output_qmap_file = save_dir / output_filename

    # ------------------------------------------------------------------
    # Ensure boolean mask
    # ------------------------------------------------------------------
    final_good_mask = np.asarray(final_good_mask, dtype=bool)

    # ------------------------------------------------------------------
    # Copy template file
    # ------------------------------------------------------------------
    shutil.copy2(original_qmap_file, output_qmap_file)

    # ------------------------------------------------------------------
    # Modify qmap contents
    # ------------------------------------------------------------------
    with h5py.File(output_qmap_file, "r+") as f:
        g = f["qmap"]

        # Verify shape
        old_mask = g["mask"][...]
        if old_mask.shape != final_good_mask.shape:
            raise ValueError(
                f"Mask shape mismatch: original {old_mask.shape}, "
                f"new {final_good_mask.shape}"
            )

        # Replace mask
        g["mask"][...] = final_good_mask

        # Zero masked pixels in ROI maps
        static_roi_map = g["static_roi_map"][...]
        dynamic_roi_map = g["dynamic_roi_map"][...]

        static_roi_map[~final_good_mask] = 0
        dynamic_roi_map[~final_good_mask] = 0

        g["static_roi_map"][...] = static_roi_map
        g["dynamic_roi_map"][...] = dynamic_roi_map

        # Recompute MD5 hash
        h = hashlib.md5()

        for name in sorted(g.keys()):
            data = g[name][()]

            h.update(name.encode("utf-8"))
            h.update(
                str(getattr(data, "shape", "scalar")).encode("utf-8")
            )
            h.update(
                str(getattr(data, "dtype", type(data).__name__)).encode(
                    "utf-8"
                )
            )

            if hasattr(data, "tobytes"):
                h.update(data.tobytes())
            else:
                h.update(str(data).encode("utf-8"))

        saved_hash = h.hexdigest()
        g.attrs["hash"] = saved_hash

    if verbose:
        print("Wrote:", output_qmap_file)

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    if verify:
        with h5py.File(output_qmap_file, "r") as f:
            saved_mask = f["qmap/mask"][...]
            saved_blemish = f["qmap/blemish"][...]
            saved_static_roi_map = f["qmap/static_roi_map"][...]
            saved_dynamic_roi_map = f["qmap/dynamic_roi_map"][...]

        if verbose:
            print(
                "Saved mask:",
                saved_mask.dtype,
                saved_mask.shape,
                np.unique(saved_mask, return_counts=True),
            )

            print(
                "Saved blemish:",
                saved_blemish.dtype,
                saved_blemish.shape,
                np.unique(saved_blemish, return_counts=True),
            )

            print(
                "Static ROI nonzero on masked pixels:",
                np.count_nonzero(
                    saved_static_roi_map[~saved_mask]
                ),
            )

            print(
                "Dynamic ROI nonzero on masked pixels:",
                np.count_nonzero(
                    saved_dynamic_roi_map[~saved_mask]
                ),
            )

            print("Hash:", saved_hash)

    return output_qmap_file

def plot_I_vs_phi_by_static_qbin(
    xf,
    min_pixels=50,
    use_mask=True,
    sort_by_phi=True,
    alpha=0.5,
    markersize=2,
    figsize=(10, 6),
    stride=20,
):
    """
    Plot SAXS intensity I versus phi for each static q-bin.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """

    img = np.asarray(xf.saxs_2d, dtype=float)
    sqmap = np.asarray(xf.sqmap)
    phi = np.asarray(xf.qmap.qmap["phi"], dtype=float)
    q = np.asarray(xf.sqlist)

    if use_mask:
        mask = np.asarray(xf.mask) > 0
    else:
        mask = np.ones_like(img, dtype=bool)

    fig, ax = plt.subplots(figsize=figsize)

    n_bins = len(q)

    for q_index in range(n_bins):
        q_label = q_index + 1

        region = (
            mask
            & (sqmap == q_label)
            & np.isfinite(img)
            & np.isfinite(phi)
        )

        vals = img[region]
        phi_vals = phi[region]

        if vals.size < min_pixels:
            continue

        if sort_by_phi:
            order = np.argsort(phi_vals)
            phi_vals = phi_vals[order]
            vals = vals[order]

            ax.plot(
                phi_vals[::stride],
                vals[::stride],
                ".",
                markersize=markersize,
                alpha=alpha,
                label=f"q{q_label}: {q[q_index]:.4g}"
            )

    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel("Intensity I")
    ax.set_title("Intensity vs phi by static q-bin")
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout()

    return fig, ax

from pathlib import Path
import numpy as np

SAXS_METADATA = [
    "sqlist",
    "sqmap",
    "mask",
    "bcx",
    "bcy",
    "det_dist",
    "pixel_size",
    "X_energy",
    "splist",
    "static_num_pts",
    "map_names",
    "map_units",
]


def average_saxs_scans(scan_numbers, base_dir, file_filter=None):

    base_dir = Path(base_dir)
    scan_numbers = list(scan_numbers)

    I_scans = []
    temperatures = []
    exposures = []
    attenuations = []
    filenames = []
    acquisition_scan_numbers = []

    q_ref = None
    metadata = None
    sum_2d = None
    count_2d = None

    for scan_number in scan_numbers:
        files = sorted(base_dir.glob(f"A{scan_number:04d}_*.hdf"))

        if file_filter is not None:
            files = [f for f in files if file_filter(f)]

        if not files:
            raise FileNotFoundError(
                f"Scan {scan_number} not found"
            )

        for data_file in files:

            attenuation = get_attenuation(data_file)

            # Exclude scans with incorrect detector configuration
            if attenuation == 10.0:
                print(f"Skipping {data_file.name}: "
                    "incorrect detector configuration")
                continue

            xf = XpcsFile(data_file)

            temperature = get_temperature(data_file)
            exposure = xf.t1

            norm_factor = attenuation / exposure

            # Normalized 1D SAXS
            q, Iq, _, _ = xf.get_saxs1d_data()
            I_1d = np.asarray(Iq[0], dtype=np.float64)
            I_1d *= norm_factor

            # Normalized 2D SAXS
            I_2d = np.asarray(
                xf.saxs_2d, dtype=np.float64
            )
            I_2d *= norm_factor

            # Save shared metadata from the first file
            if metadata is None:

                metadata = {
                    key: np.array(getattr(xf, key), copy=True)
                    for key in SAXS_METADATA
                }

                q_ref = np.array(q, copy=True)

                sum_2d = np.zeros_like(I_2d)
                count_2d = np.zeros(I_2d.shape, dtype=np.uint32)

            else:

                # Verify that metadata are identical
                for key in SAXS_METADATA:

                    if not np.array_equal(
                        metadata[key], getattr(xf, key)
                    ):
                        raise ValueError(
                            f"Metadata mismatch: {key} "
                            f"in {data_file.name}"
                        )

                if not np.array_equal(q_ref, q):
                    raise ValueError(
                        f"q grid mismatch in {data_file.name}"
                    )

            # Accumulate 2D data, ignoring nonfinite values
            valid = np.isfinite(I_2d)

            np.add(sum_2d, I_2d,
                   out=sum_2d, where=valid)

            count_2d += valid

            # Retain individual 1D curves and metadata
            I_scans.append(I_1d)
            temperatures.append(temperature)
            exposures.append(exposure)
            attenuations.append(attenuation)
            filenames.append(data_file.name)
            acquisition_scan_numbers.append(scan_number)

            print(f"{data_file.name}: "
                  f"T = {temperature} K, "
                  f"exposure = {exposure:.6g} s, "
                  f"attenuation = {attenuation}")

            del xf, I_2d

    if not I_scans:
        raise ValueError("No acquisitions found")

    # Calculate average 1D SAXS
    I_scans = np.array(I_scans)

    I_avg = np.nanmean(I_scans, axis=0)
    n_valid = np.sum(np.isfinite(I_scans), axis=0)

    if len(I_scans) > 1:
        I_std = np.nanstd(I_scans, axis=0, ddof=1)
    else:
        I_std = np.full_like(I_avg, np.nan)

    I_sem = I_std / np.sqrt(np.maximum(n_valid, 1))

    # Calculate average 2D SAXS
    saxs_2d_avg = np.full_like(sum_2d, np.nan)

    np.divide(
        sum_2d,
        count_2d,
        out=saxs_2d_avg,
        where=count_2d > 0
    )

    # Assemble results into a dictionary
    results = {
        "q": q_ref,
        "I_scans": I_scans,
        "I_avg": I_avg,
        "I_std": I_std,
        "I_sem": I_sem,
        "n_valid": n_valid,
        "saxs_2d_avg": saxs_2d_avg,
        "n_valid_2d": count_2d,
        "temperatures": np.array(temperatures),
        "T_avg": np.mean(temperatures),
        "T_std": np.std(temperatures),
        "exposures": np.array(exposures),
        "attenuations": np.array(attenuations),
        "filenames": np.array(filenames),
        "acquisition_scan_numbers":np.array(acquisition_scan_numbers),
        "n_acquisitions": len(I_scans),
        "requested_scan_numbers": np.array(scan_numbers),
        "scan_numbers": np.unique(acquisition_scan_numbers),
        "n_scans": len(np.unique(acquisition_scan_numbers))
    }

    # Add one copy of the shared metadata
    results.update(metadata)

    return results