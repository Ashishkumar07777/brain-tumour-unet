import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

from data import get_cases, load_volume
from model import build_model, predict_volume, segmentation_scores


def surface(mask):
    structure = ndimage.generate_binary_structure(3, 1)
    eroded = ndimage.binary_erosion(
        mask,
        structure=structure,
        border_value=0,
    )
    return mask & ~eroded


def hd95(prediction, target, spacing):
    pred = prediction.astype(bool)
    true = target.astype(bool)

    if not pred.any() and not true.any():
        return 0.0
    if not pred.any() or not true.any():
        return float("nan")

    pred_surface = surface(pred)
    true_surface = surface(true)

    distance_to_true = ndimage.distance_transform_edt(
        ~true_surface,
        sampling=spacing,
    )
    distance_to_pred = ndimage.distance_transform_edt(
        ~pred_surface,
        sampling=spacing,
    )

    distances = np.concatenate([
        distance_to_true[pred_surface],
        distance_to_pred[true_surface],
    ])
    return float(np.percentile(distances, 95))


def save_overlay(image, target, prediction, path, title):
    occupied = target.any(axis=(0, 1)) | prediction.any(axis=(0, 1))
    slices = np.flatnonzero(occupied)
    z = int(slices[len(slices) // 2]) if slices.size else target.shape[2] // 2

    background = image[:, :, z, 0]
    nonzero = background[background != 0]

    if nonzero.size:
        vmin, vmax = np.percentile(nonzero, [1, 99])
        if vmax <= vmin:
            vmax = vmin + 1e-6
    else:
        vmin, vmax = 0.0, 1.0

    plt.figure(figsize=(6, 6))
    plt.imshow(
        background.T,
        cmap="gray",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
    )

    if target[:, :, z].any():
        plt.contour(
            target[:, :, z].T,
            levels=[0.5],
            colors=["lime"],
            linewidths=1.0,
        )
    if prediction[:, :, z].any():
        plt.contour(
            prediction[:, :, z].T,
            levels=[0.5],
            colors=["red"],
            linewidths=1.0,
        )

    plt.title(f"{title} | slice {z}\nGreen: ground truth; red: prediction")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def summarise(rows):
    result = {}

    for key in ("dice", "iou", "sensitivity", "hd95_mm"):
        values = np.array([row[key] for row in rows], dtype=float)
        finite = values[np.isfinite(values)]

        result[key] = {
            "mean": float(finite.mean()) if finite.size else None,
            "std": float(finite.std()) if finite.size else None,
            "n": int(finite.size),
        }

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--figures", type=int, default=6)
    parser.add_argument("--no-save-predictions", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir or args.checkpoint.parent / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    split_file = args.split_file or args.checkpoint.parent / "split.json"
    if not split_file.exists():
        raise FileNotFoundError(
            f"Missing {split_file}. Copy split.json from the training run."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # This checkpoint was created by train.py; only load checkpoints you trust.
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    config = checkpoint["config"]

    model = build_model(config.get("base_channels", 16))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    cases = get_cases(
        args.data_root,
        split_file,
        seed=config.get("seed", 42),
    )
    test_cases = cases["test"]

    prediction_dir = output_dir / "predictions"
    figure_dir = output_dir / "figures"
    prediction_dir.mkdir(exist_ok=True)
    figure_dir.mkdir(exist_ok=True)

    rows = []

    for index, case in enumerate(test_cases):
        case_id = case[0]
        image, target, spacing, reference = load_volume(case)

        prediction = predict_volume(
            model,
            image,
            device,
            threshold=config.get("threshold", 0.5),
        )

        scores = segmentation_scores(prediction, target)
        row = {
            "case_id": case_id,
            **scores,
            "hd95_mm": hd95(prediction, target, spacing),
        }
        rows.append(row)

        print(
            f"{index + 1:03d}/{len(test_cases)} | {case_id} | "
            f"Dice={row['dice']:.4f} | HD95={row['hd95_mm']:.3f}"
        )

        if index < args.figures:
            save_overlay(
                image,
                target,
                prediction,
                figure_dir / f"{case_id}.png",
                case_id,
            )

        if not args.no_save_predictions:
            output_nii = nib.Nifti1Image(
                prediction.astype(np.uint8),
                reference.affine,
            )
            output_nii.set_data_dtype(np.uint8)
            nib.save(
                output_nii,
                prediction_dir / f"{case_id}_prediction.nii.gz",
            )

    with (output_dir / "test_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "checkpoint": str(args.checkpoint),
        "test_cases": len(rows),
        "metrics": summarise(rows),
    }
    (output_dir / "test_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nTest summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()