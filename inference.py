"""
inference.py — run the NIMARC-MRI baseline U-Net on a .npz volume.

Usage
-----
    python inference.py --input  path/to/volume_motion.npz \
                        --output path/to/volume_corrected.npz \
                        --weights weights/best_model_ft.pth \
                        [--device cuda] [--slice-axis 0] [--raw]

Input volume
------------
.npz file containing a single 3D array (slices x 256 x 256 by default;
use --slice-axis to change the slice axis). If the array is 2D it is
treated as a single slice. The array key is auto-detected (first array
stored in the archive).

Preprocessing (default, matches the paper, Sec. 3.3)
----------------------------------------------------
Per volume: clip values to mean +/- 3.5 SD (outlier clipping), then
min-max normalise to [0, 1]. Use --raw to skip this (assumes the input
is already in [0, 1], e.g. the released preprocessed volumes).

Output
------
.npz with key ``volume``: corrected volume, float32, same shape as input,
clamped to [0, 1].
"""

import argparse
import numpy as np
import torch

from model import load_model


def _load_npz_first_array(path):
    with np.load(path) as z:
        key = list(z.keys())[0]
        return z[key].astype(np.float32)


def preprocess(volume: np.ndarray) -> np.ndarray:
    """3.5 SD outlier clipping followed by min-max scaling to [0, 1]."""
    mu, sd = volume.mean(), volume.std()
    v = np.clip(volume, mu - 3.5 * sd, mu + 3.5 * sd)
    v = (v - v.min()) / (v.max() - v.min() + 1e-8)
    return v.astype(np.float32)


def correct_volume(model, volume: np.ndarray, device: str, slice_axis: int = 0) -> np.ndarray:
    volume = np.moveaxis(volume, slice_axis, 0)          # -> (D, H, W)
    out = np.empty_like(volume, dtype=np.float32)
    with torch.no_grad():
        for i in range(volume.shape[0]):
            x = torch.from_numpy(volume[i][None, None]).to(device)
            out[i] = model(x)[0, 0].cpu().numpy()
    out = np.clip(out, 0.0, 1.0)
    return np.moveaxis(out, 0, slice_axis)


def main():
    ap = argparse.ArgumentParser(description="NIMARC-MRI baseline U-Net inference")
    ap.add_argument("--input", required=True, help="input .npz (motion-degraded volume)")
    ap.add_argument("--output", required=True, help="output .npz (corrected volume)")
    ap.add_argument("--weights", default="weights/best_model_ft.pth")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--slice-axis", type=int, default=0, help="slice axis of the volume (default 0)")
    ap.add_argument("--raw", action="store_true", help="skip 3.5-SD clipping + min-max (input already in [0,1])")
    args = ap.parse_args()

    vol = _load_npz_first_array(args.input)
    if vol.ndim == 2:
        vol = vol[None]                                  # single slice -> (1, H, W)
    if not args.raw:
        vol = preprocess(vol)

    model = load_model(args.weights, args.device)
    corrected = correct_volume(model, vol, args.device, args.slice_axis)

    np.savez_compressed(args.output, volume=corrected)
    print(f"Saved corrected volume -> {args.output}  shape={corrected.shape}")


if __name__ == "__main__":
    main()
