from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataio.dataset import XRayCTDataset, create_batch


def _try_save_preview(batch, output_png: Path) -> bool:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return False

    ct = batch["ct"]
    drr = batch["drr"]

    if hasattr(ct, "numpy"):
        ct = ct.numpy()
    if hasattr(drr, "numpy"):
        drr = drr.numpy()

    # First sample only
    ct0 = ct[0, 0]
    pa0 = drr[0, 0]
    lat0 = drr[0, 1]

    z_mid = ct0.shape[0] // 2
    y_mid = ct0.shape[1] // 2
    x_mid = ct0.shape[2] // 2

    fig, ax = plt.subplots(2, 3, figsize=(10, 7))
    ax[0, 0].imshow(pa0, cmap="gray")
    ax[0, 0].set_title("DRR PA")
    ax[0, 1].imshow(lat0, cmap="gray")
    ax[0, 1].set_title("DRR LAT")
    ax[0, 2].axis("off")

    ax[1, 0].imshow(ct0[z_mid], cmap="gray")
    ax[1, 0].set_title("CT Axial")
    ax[1, 1].imshow(ct0[:, y_mid, :], cmap="gray")
    ax[1, 1].set_title("CT Coronal")
    ax[1, 2].imshow(ct0[:, :, x_mid], cmap="gray")
    ax[1, 2].set_title("CT Sagittal")

    for row in ax:
        for col in row:
            col.axis("off")

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview one train/val/test batch from manifest")
    parser.add_argument("--manifest", default="data/index/manifest.csv", help="Manifest CSV path")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"], help="Split to load")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size for preview")
    parser.add_argument("--save-png", default="data/qc/train_batch_preview.png", help="Output preview PNG")
    parser.add_argument("--no-torch", action="store_true", help="Keep NumPy arrays instead of torch tensors")
    args = parser.parse_args()

    ds = XRayCTDataset(
        root=ROOT,
        manifest_csv=ROOT / args.manifest,
        split=args.split,
        limit=max(args.batch_size, 1),
        shuffle=False,
    )
    if len(ds) == 0:
        raise SystemExit(f"No samples found for split={args.split}")

    items = [ds[i] for i in range(min(args.batch_size, len(ds)))]
    batch = create_batch(items, as_torch=not args.no_torch)

    ct = batch["ct"]
    drr = batch["drr"]
    geometry = batch["geometry"]

    print(f"SPLIT={args.split}")
    print(f"BATCH_CASES={batch['case_id']}")
    print(f"CT_SHAPE={tuple(ct.shape)}")
    print(f"DRR_SHAPE={tuple(drr.shape)}")
    print(f"GEOMETRY_SHAPE={tuple(geometry.shape)}")

    saved = _try_save_preview(batch, ROOT / args.save_png)
    if saved:
        print(f"PREVIEW_SAVED={args.save_png}")
    else:
        print("PREVIEW_SAVED=0 (matplotlib not installed)")


if __name__ == "__main__":
    main()
