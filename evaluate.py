"""
evaluate.py — reproduce the Tier 1 / Tier 3 metrics of the NIMARC-MRI paper.

Computes slice-wise SSIM and PSNR between corrected (or raw input) volumes
and clean targets, averaged per volume, then across volumes, and writes a CSV.

Metrics exactly follow the paper (Sec. 3.7):
    SSIM : Gaussian window, sigma = 1.5, window 11 x 11, dynamic range 1.0
    PSNR : 20 * log10(1.0 / sqrt(MSE))

Usage
-----
    # corrected vs target (Tier 1 style)
    python evaluate.py --pred outputs/ --target targets/ --out tier1_results.csv

    # also score the uncorrected input (paper baseline: SSIM 0.816 +/- 0.059)
    python evaluate.py --pred outputs/ --input inputs/ --target targets/ \
                       --out tier1_results.csv

All folders must contain .npz volumes with identical filenames. The array key
is auto-detected (first array in the archive). Volumes must be in [0, 1].
"""

import argparse
import csv
import os
import numpy as np
from skimage.metrics import structural_similarity


def _load_npz_first_array(path):
    with np.load(path) as z:
        return z[list(z.keys())[0]].astype(np.float32)


def ssim_slice(pred, target):
    return structural_similarity(
        target, pred, data_range=1.0,
        gaussian_weights=True, sigma=1.5, win_size=11,
        use_sample_covariance=False,
    )


def psnr_slice(pred, target):
    mse = float(np.mean((pred - target) ** 2))
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(1.0 / np.sqrt(mse))


def score_volume(pred_vol, target_vol):
    """Slice-wise SSIM / PSNR, averaged per volume (paper convention)."""
    ss, ps = [], []
    for i in range(pred_vol.shape[0]):
        ss.append(ssim_slice(pred_vol[i], target_vol[i]))
        ps.append(psnr_slice(pred_vol[i], target_vol[i]))
    return float(np.mean(ss)), float(np.mean(ps))


def main():
    ap = argparse.ArgumentParser(description="NIMARC-MRI benchmark evaluation")
    ap.add_argument("--pred", required=True, help="folder of corrected .npz volumes")
    ap.add_argument("--target", required=True, help="folder of clean target .npz volumes")
    ap.add_argument("--input", default=None,
                    help="optional folder of uncorrected input .npz volumes "
                         "(adds baseline SSIM/PSNR columns)")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.pred) if f.endswith(".npz"))
    if not files:
        raise SystemExit(f"No .npz files found in {args.pred}")

    rows, summary = [], {"corr_ssim": [], "corr_psnr": [], "base_ssim": [], "base_psnr": []}
    for f in files:
        tpath = os.path.join(args.target, f)
        if not os.path.exists(tpath):
            raise SystemExit(f"Target volume not found for case '{f}': {tpath}\n"
                             "Pred, input and target folders must use identical filenames.")
        pred = _load_npz_first_array(os.path.join(args.pred, f))
        tgt = _load_npz_first_array(tpath)
        if pred.ndim == 2:
            pred, tgt = pred[None], tgt[None]

        cs, cp = score_volume(pred, tgt)
        summary["corr_ssim"].append(cs); summary["corr_psnr"].append(cp)

        row = {"case": f, "corrected_ssim": f"{cs:.4f}", "corrected_psnr_db": f"{cp:.2f}"}
        if args.input:
            inp = _load_npz_first_array(os.path.join(args.input, f))
            if inp.ndim == 2:
                inp = inp[None]
            bs, bp = score_volume(inp, tgt)
            summary["base_ssim"].append(bs); summary["base_psnr"].append(bp)
            row.update({"input_ssim": f"{bs:.4f}", "input_psnr_db": f"{bp:.2f}"})
        rows.append(row)

    fieldnames = list(rows[0].keys())
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)

    def ms(v):
        return f"{np.mean(v):.3f} +/- {np.std(v):.3f}"
    print(f"Wrote {args.out}  (n = {len(rows)} volumes)")
    print(f"Corrected  SSIM {ms(summary['corr_ssim'])} | PSNR {ms(summary['corr_psnr'])} dB")
    if args.input:
        print(f"Input      SSIM {ms(summary['base_ssim'])} | PSNR {ms(summary['base_psnr'])} dB")


if __name__ == "__main__":
    main()
