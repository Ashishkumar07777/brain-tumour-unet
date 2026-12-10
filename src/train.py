import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

try:
    from .data import get_cases, load_volume, make_training_patches
    from .model import (
        build_model,
        predict_volume,
        segmentation_loss,
        segmentation_scores,
    )
except ImportError:
    from data import get_cases, load_volume, make_training_patches
    from model import (
        build_model,
        predict_volume,
        segmentation_loss,
        segmentation_scores,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the 2D U-Net tumour segmentation model."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--volumes-per-epoch", type=int, default=48)
    parser.add_argument("--slices-per-volume", type=int, default=16)
    parser.add_argument(
        "--val-volumes",
        type=int,
        default=24,
        help="Validation volumes per epoch; 0 uses all validation cases.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--loss",
        choices=("dice_bce", "dice"),
        default="dice_bce",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_split(source, destination):
    """
    Preserve the original Drive split while adapting 'validation' to the
    'val' key expected by src/data.py.
    """
    source = Path(source)
    destination = Path(destination)

    if not source.is_file():
        raise FileNotFoundError(f"Split file not found: {source}")

    saved = json.loads(source.read_text(encoding="utf-8"))

    validation = saved.get("validation", saved.get("val"))
    if validation is None:
        raise KeyError("Split contains neither 'validation' nor 'val'.")

    split = {
        "seed": saved.get("seed", 42),
        "train": saved["train"],
        "val": validation,
        "test": saved["test"],
    }

    train = set(split["train"])
    val = set(split["val"])
    test = set(split["test"])

    if len(train) != len(split["train"]):
        raise ValueError("Duplicate cases in training split.")
    if len(val) != len(split["val"]):
        raise ValueError("Duplicate cases in validation split.")
    if len(test) != len(split["test"]):
        raise ValueError("Duplicate cases in test split.")

    if not train.isdisjoint(val) or not train.isdisjoint(test) \
            or not val.isdisjoint(test):
        raise ValueError("Patient-level data leakage detected.")

    expected = (338, 73, 73)
    actual = (len(train), len(val), len(test))

    if actual != expected:
        raise ValueError(
            f"Unexpected split sizes {actual}; expected {expected}."
        )

    destination.write_text(
        json.dumps(split, indent=2),
        encoding="utf-8",
    )

    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    return split, fingerprint


def run_validation(model, cases, device, limit, threshold):
    model.eval()

    selected = (
        cases if limit == 0 else cases[:min(limit, len(cases))]
    )

    if not selected:
        raise ValueError("No validation cases were supplied.")

    rows = []

    for index, case in enumerate(selected, start=1):
        image, target, _, _ = load_volume(case)

        prediction = predict_volume(
            model,
            image,
            device,
            threshold=threshold,
            batch_size=8,
        )

        rows.append(segmentation_scores(prediction, target))

        if index % 8 == 0 or index == len(selected):
            print(
                f"  Validation: {index}/{len(selected)}",
                flush=True,
            )

    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def main():
    args = parse_args()

    if args.smoke_test:
        args.epochs = 1
        args.volumes_per_epoch = 2
        args.slices_per_volume = 4
        args.val_volumes = 1
        args.batch_size = 2

    set_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
    else:
        print("WARNING: Full CPU training is not recommended.")

    run_split_path = args.run_dir / "split.json"
    split, split_fingerprint = prepare_split(
        args.split_file,
        run_split_path,
    )

    print(f"Original split SHA-256: {split_fingerprint}")

    cases = get_cases(
        args.data_root,
        run_split_path,
        seed=args.seed,
    )

    print(
        f"Cases — train: {len(cases['train'])}, "
        f"validation: {len(cases['val'])}, "
        f"test: {len(cases['test'])} (not loaded)"
    )

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["split_sha256"] = split_fingerprint
    config["split_sizes"] = {
        "train": len(split["train"]),
        "validation": len(split["val"]),
        "test": len(split["test"]),
    }

    (args.run_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    model = build_model(args.base_channels).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    writer = SummaryWriter(
        log_dir=str(args.run_dir / "tensorboard")
    )

    rng = np.random.default_rng(args.seed)

    best_dice = -1.0
    stale_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        losses = []

        volume_count = min(
            args.volumes_per_epoch,
            len(cases["train"]),
        )
        order = rng.permutation(
            len(cases["train"])
        )[:volume_count]

        for volume_number, case_index in enumerate(order, start=1):
            image, target, _, _ = load_volume(
                cases["train"][int(case_index)]
            )

            patches = make_training_patches(
                image=image,
                target=target,
                patch_size=args.patch_size,
                count=args.slices_per_volume,
                rng=rng,
            )

            for start in range(0, len(patches), args.batch_size):
                batch = patches[start:start + args.batch_size]

                x_np = np.stack([item[0] for item in batch])
                y_np = np.stack([item[1] for item in batch])

                x = torch.from_numpy(x_np).to(device)
                y = torch.from_numpy(y_np).to(device)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=device.type,
                    enabled=use_amp,
                ):
                    logits = model(x)
                    loss, _ = segmentation_loss(
                        logits,
                        y,
                        kind=args.loss,
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    5.0,
                )

                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach().cpu()))

            if (
                volume_number % 8 == 0
                or volume_number == volume_count
            ):
                print(
                    f"Epoch {epoch:02d} | "
                    f"volume {volume_number}/{volume_count} | "
                    f"loss {np.mean(losses):.4f}",
                    flush=True,
                )

        train_loss = float(np.mean(losses))

        validation = run_validation(
            model,
            cases["val"],
            device,
            args.val_volumes,
            args.threshold,
        )

        scheduler.step(validation["dice"])

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar(
            "dice/validation",
            validation["dice"],
            epoch,
        )
        writer.add_scalar(
            "learning_rate",
            optimizer.param_groups[0]["lr"],
            epoch,
        )

        elapsed = time.time() - started

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation": validation,
            "seconds": elapsed,
        })

        (args.run_dir / "history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )

        print(
            f"Epoch {epoch:02d} complete | "
            f"loss={train_loss:.4f} | "
            f"val Dice={validation['dice']:.4f} | "
            f"val IoU={validation['iou']:.4f} | "
            f"{elapsed / 60:.1f} min"
        )

        if validation["dice"] > best_dice + 1e-4:
            best_dice = validation["dice"]
            stale_epochs = 0

            checkpoint_path = args.run_dir / "best.pt"

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "validation_dice": best_dice,
                },
                checkpoint_path,
            )

            print(f"Saved best checkpoint: {checkpoint_path}")
        else:
            stale_epochs += 1

        if stale_epochs >= args.patience:
            print("Early stopping triggered.")
            break

    writer.close()

    print(f"Best validation Dice: {best_dice:.4f}")
    print(f"Run directory: {args.run_dir}")
    print("No test images were loaded or evaluated.")


if __name__ == "__main__":
    main()