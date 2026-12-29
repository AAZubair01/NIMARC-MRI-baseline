# NIMARC-MRI Baseline U-Net

Official inference and evaluation code for the NIMARC-MRI benchmark.

> **Zubair et al.** — *NIMARC-MRI: Abdominal HASTE Dataset and a Baseline U-Net
> Exposing the Synthetic-to-Real Gap in Low-Resource Motion Correction.*
> MICCAI MIRASOL 2026 (Springer LNCS). Preprint on arXiv.
>
> Saidu Tukur saeedtukour-blip - Contributor

- **Dataset (restricted access):** https://doi.org/10.5281/zenodo.22115936
- **Model:** 2D U-Net, 7,701,825 parameters, trained on 3D-consistent synthetic
  respiratory motion (v8), L1 loss, Adam (lr 1e-4), PyTorch 2.1.0.
- **Weights:** `weights/best_model_ft.pth` (~30 MB). On GitHub, this file is
  distributed as a **https://github.com/AAZubair01/NIMARC-MRI-baseline/releases/tag/v1.0**, not in git history.

## Installation

```bash
pip install -r requirements.txt
```

## Run motion correction

```bash
python inference.py --input volume_motion.npz --output volume_corrected.npz
```

- Input: `.npz` containing a 3D volume (slices × 256 × 256) or a single 2D slice.
  The array key is auto-detected.
- Default preprocessing matches the paper (Sec. 3.3): per-volume 3.5 SD outlier
  clipping, then min-max normalisation to [0, 1]. Add `--raw` if the input is
  already in [0, 1] (e.g. the released preprocessed volumes).
- Output: `.npz` with key `volume`, float32, clamped to [0, 1].

## Reproduce the benchmark metrics

Tier 1 (synthetic test) and Tier 3 (paired TRIGGER) both use the same script —
only the folder contents differ:

```bash
python evaluate.py --pred outputs/ --target targets/ \
                   --input inputs/ --out tier1_results.csv
```

- `--pred`: corrected volumes (from `inference.py`)
- `--target`: clean reference volumes
- `--input` (optional): uncorrected volumes; adds the baseline SSIM/PSNR columns
  reported in the paper (e.g. Tier 1 input SSIM 0.816 ± 0.059)
- All three folders must contain `.npz` files with **identical filenames**.
- Metrics match the paper exactly (Sec. 3.7): slice-wise SSIM (Gaussian window,
  σ = 1.5, 11 × 11, dynamic range 1.0) and PSNR = 20·log10(1/√MSE),
  averaged per volume, then across volumes.

### Expected Tier 1 result (19 held-out synthetic patients)

| Condition | SSIM | PSNR (dB) |
|---|---|---|
| Input (synthetic motion) | 0.816 ± 0.059 | — |
| Corrected (this model) | 0.863 ± 0.042 | 30.06 ± 1.80 |

Tier 2 (blinded Likert scoring of native motion cases) is a human rater study
and is not automated here; see the paper for the protocol.

## Citation

If you use the weights, code, or dataset, please cite the paper and the dataset:

```
Zubair A.A., Muhammad N.M., Krah S., et al. NIMARC-MRI: Abdominal HASTE
Dataset and a Baseline U-Net Exposing the Synthetic-to-Real Gap in
Low-Resource Motion Correction. MICCAI MIRASOL 2026, Springer LNCS.
Dataset: https://doi.org/10.5281/zenodo.22115936
```

## License

Code is released under the MIT License (see `LICENSE`).
The dataset is distributed separately under its own controlled data-use
agreement via Zenodo and is **not** covered by the MIT License.

## Contact

Abdulrazaq A. Zubair — abdulrazaq.zubair@fuhsa.edu.ng, aazubair01@gmail.com
