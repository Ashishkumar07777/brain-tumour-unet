"""Train a 2D U-Net for whole-tumour segmentation.

Example:
    python src/train.py ^
        --data-root data/Task01_BrainTumour ^
        --split-file /content/drive/MyDrive/brain-tumour-unet/split.json ^
        --run-dir /content/drive/MyDrive/brain-tumour-unet/runs/baseline

The test partition is indexed by get_cases() but its image and label
volumes are never loaded by this training script.
"""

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

    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Folder containing imagesTr and labelsTr.",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        required=True,
        help="Original patient-level split JSON stored in Drive.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory for checkpoints, logs, and configuration.",
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--volumes-per-epoch", type=int, default=48)
    parser.add_argument("--slices-per-volume", type=int, default=16)
    parser.add_argument(
        "--val-volumes",
        type=int,
        default=24,
        help="Validation volumes per epoch. Use 0 for all 73.",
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
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a very small pipeline test instead of full training.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint, normally run-dir/last.pt.",
    )

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def validate_unique(values, name):
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate cases found in {name} split.")


def prepare_split(source, destination):
    """
    Read the original split without modifying it and create a compatible
    copy using the 'val' key expected by src/data.py.
    """
    source = Path(source)
    destination = Path(destination)

    if not source.is_file():
        raise FileNotFoundError(f"Split file not found: {source}")

    saved = json.loads(source.read_text(encoding="utf-8"))

    validation = saved.get("validation")
    if validation is None:
        validation = saved.get("val")

    if validation is None:
        raise KeyError(
            "The split contains neither 'validation' nor 'val'."
        )

    split = {
        "seed": saved.get("seed", 42),
        "train": list(saved["train"]),
        "val": list(validation),
        "test": list(saved["test"]),
    }

    validate_unique(split["train"], "training")
    validate_unique(split["val"], "validation")
    validate_unique(split["test"], "test")

    train = set(split["train"])
    val = set(split["val"])
    test = set(split["test"])

    if not train.isdisjoint(val):
        raise ValueError("Training/validation patient overlap detected.")
    if not train.isdisjoint(test):
        raise ValueError("Training/test patient overlap detected.")
    if not val.isdisjoint(test):
        raise ValueError("Validation/test patient overlap detected.")

    actual_sizes = (len(train), len(val), len(test))
    expected_sizes = (338, 73, 73)

    if actual_sizes != expected_sizes:
        raise ValueError(
            f"Unexpected split sizes {actual_sizes}; "
            f"expected {expected_sizes}."
        )

    if len(train | val | test) != 484:
        raise ValueError(
            "The split does not contain exactly 484 unique cases."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(split, indent=2),
        encoding="utf-8",
    )

    return split, sha256_file(source)


def build_batch(batch, patch_size):
    """
    Convert data.py patches into:
        image: [B, 4, H, W]
        mask:  [B, 1, H, W]
    """
    x_np = np.stack(
        [np.asarray(item[0], dtype=np.float32) for item in batch]
    )
    y_np = np.stack(
        [np.asarray(item[1], dtype=np.float32) for item in batch]
    )

    if x_np.ndim != 4:
        raise ValueError(f"Unexpected image batch shape: {x_np.shape}")

    # data.py normally returns H x W x 4, producing B x H x W x 4.
    if x_np.shape[-1] == 4 and x_np.shape[1] != 4:
        x_np = x_np.transpose(0, 3, 1, 2)
    elif x_np.shape[1] != 4:
        raise ValueError(
            f"Cannot identify the MRI channel dimension: {x_np.shape}"
        )

    # data.py normally returns H x W, producing B x H x W.
    if y_np.ndim == 3:
        y_np = y_np[:, None, :, :]
    elif y_np.ndim == 4:
        if y_np.shape[1] != 1 and y_np.shape[-1] == 1:
            y_np = y_np.transpose(0, 3, 1, 2)
        elif y_np.shape[1] != 1:
            raise ValueError(
                f"Cannot identify the mask channel dimension: {y_np.shape}"
            )
    else:
        raise ValueError(f"Unexpected mask batch shape: {y_np.shape}")

    x_np = np.ascontiguousarray(x_np, dtype=np.float32)
    y_np = np.ascontiguousarray(y_np, dtype=np.float32)

    expected_x = (
        len(batch),
        4,
        patch_size,
        patch_size,
    )
    expected_y = (
        len(batch),
        1,
        patch_size,
        patch_size,
    )

    if x_np.shape != expected_x:
        raise ValueError(
            f"Image batch shape {x_np.shape}; expected {expected_x}."
        )
    if y_np.shape != expected_y:
        raise ValueError(
            f"Mask batch shape {y_np.shape}; expected {expected_y}."
        )

    if not np.isfinite(x_np).all():
        raise ValueError("The image batch contains non-finite values.")

    return (
        torch.from_numpy(x_np),
        torch.from_numpy(y_np),
    )


@torch.inference_mode()
def run_validation(
    model,
    cases,
    device,
    limit,
    threshold,
):
    model.eval()

    if limit == 0:
        selected = cases
    else:
        selected = cases[:min(limit, len(cases))]

    if not selected:
        raise ValueError("No validation cases were supplied.")

    rows = []

    for index, case in enumerate(selected, start=1):
        image, target, _, _ = load_volume(case)

        prediction = predict_volume(
            model=model,
            image=image,
            device=device,
            threshold=threshold,
            batch_size=8,
        )

        rows.append(
            segmentation_scores(prediction, target)
        )

        if index % 8 == 0 or index == len(selected):
            print(
                f"  Validation: {index}/{len(selected)}",
                flush=True,
            )

    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def create_checkpoint(
    model,
    optimizer,
    scheduler,
    scaler,
    config,
    epoch,
    best_dice,
    stale_epochs,
    history,
    rng,
    current_dice,
):
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": config,
        "epoch": epoch,
        "validation_dice": float(current_dice),
        "best_dice": float(best_dice),
        "stale_epochs": stale_epochs,
        "history": history,
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "sample_rng_state": rng.bit_generator.state,
        "cuda_random_states": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    rng,
    device,
):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state"])

    if "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    if "scheduler_state" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state"])

    if "scaler_state" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state"])

    if "python_random_state" in checkpoint:
        random.setstate(checkpoint["python_random_state"])

    if "numpy_random_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_random_state"])

    if "torch_random_state" in checkpoint:
        torch.set_rng_state(
            checkpoint["torch_random_state"].cpu()
        )

    if (
        checkpoint.get("cuda_random_states") is not None
        and torch.cuda.is_available()
    ):
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_random_states"]
        )

    if "sample_rng_state" in checkpoint:
        rng.bit_generator.state = checkpoint["sample_rng_state"]

    start_epoch = int(checkpoint["epoch"]) + 1
    best_dice = float(
        checkpoint.get(
            "best_dice",
            checkpoint.get("validation_dice", -1.0),
        )
    )
    stale_epochs = int(checkpoint.get("stale_epochs", 0))
    history = list(checkpoint.get("history", []))

    print(f"Resumed checkpoint: {path}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Best validation Dice so far: {best_dice:.4f}")

    return (
        start_epoch,
        best_dice,
        stale_epochs,
        history,
    )


def main():
    args = parse_args()

    if args.smoke_test:
        args.epochs = 1
        args.volumes_per_epoch = 2
        args.slices_per_volume = 4
        args.val_volumes = 1
        args.batch_size = 2
        args.patience = 1

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.volumes_per_epoch < 1:
        raise ValueError("--volumes-per-epoch must be at least 1.")
    if args.slices_per_volume < 1:
        raise ValueError("--slices-per-volume must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    set_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3,
                2,
            ),
            "GB",
        )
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
        f"Cases: train={len(cases['train'])}, "
        f"validation={len(cases['val'])}, "
        f"test={len(cases['test'])} (not loaded)"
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
    config["device"] = str(device)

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

    try:
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=use_amp,
        )
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(
            enabled=use_amp
        )

    writer = SummaryWriter(
        log_dir=str(args.run_dir / "tensorboard")
    )

    rng = np.random.default_rng(args.seed)

    start_epoch = 1
    best_dice = -1.0
    stale_epochs = 0
    history = []

    if args.resume is not None:
        (
            start_epoch,
            best_dice,
            stale_epochs,
            history,
        ) = restore_checkpoint(
            path=args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            rng=rng,
            device=device,
        )

    if start_epoch > args.epochs:
        print(
            "The checkpoint has already reached or exceeded "
            "--epochs. Increase --epochs to continue."
        )
        writer.close()
        return

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_started = time.time()
        epoch_losses = []

        volume_count = min(
            args.volumes_per_epoch,
            len(cases["train"]),
        )

        order = rng.permutation(
            len(cases["train"])
        )[:volume_count]

        for volume_number, case_index in enumerate(
            order,
            start=1,
        ):
            training_case = cases["train"][int(case_index)]
            image, target, _, _ = load_volume(training_case)

            patches = make_training_patches(
                image=image,
                target=target,
                patch_size=args.patch_size,
                count=args.slices_per_volume,
                rng=rng,
            )

            for start in range(
                0,
                len(patches),
                args.batch_size,
            ):
                batch = patches[
                    start:start + args.batch_size
                ]

                x, y = build_batch(
                    batch,
                    args.patch_size,
                )

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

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

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss at epoch {epoch}, "
                        f"batch {start}: {loss.item()}"
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                scaler.step(optimizer)
                scaler.update()

                epoch_losses.append(
                    float(loss.detach().cpu())
                )

            if (
                volume_number % 8 == 0
                or volume_number == volume_count
            ):
                print(
                    f"Epoch {epoch:02d} | "
                    f"volume {volume_number}/{volume_count} | "
                    f"loss={np.mean(epoch_losses):.4f}",
                    flush=True,
                )

        if not epoch_losses:
            raise RuntimeError(
                f"No optimisation steps were run in epoch {epoch}."
            )

        train_loss = float(np.mean(epoch_losses))

        validation = run_validation(
            model=model,
            cases=cases["val"],
            device=device,
            limit=args.val_volumes,
            threshold=args.threshold,
        )

        scheduler.step(validation["dice"])

        writer.add_scalar(
            "loss/train",
            train_loss,
            epoch,
        )
        writer.add_scalar(
            "dice/validation",
            validation["dice"],
            epoch,
        )
        writer.add_scalar(
            "iou/validation",
            validation["iou"],
            epoch,
        )
        writer.add_scalar(
            "learning_rate",
            optimizer.param_groups[0]["lr"],
            epoch,
        )

        elapsed = time.time() - epoch_started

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
            f"time={elapsed / 60:.1f} min"
        )

        improved = (
            validation["dice"] > best_dice + 1e-4
        )

        if improved:
            best_dice = validation["dice"]
            stale_epochs = 0
            print(f"New best validation Dice: {best_dice:.4f}")
        else:
            stale_epochs += 1

        checkpoint = create_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            config=config,
            epoch=epoch,
            best_dice=best_dice,
            stale_epochs=stale_epochs,
            history=history,
            rng=rng,
            current_dice=validation["dice"],
        )

        if improved:
            best_path = args.run_dir / "best.pt"
            torch.save(checkpoint, best_path)
            print(f"Saved best checkpoint: {best_path}")

        last_path = args.run_dir / "last.pt"
        torch.save(checkpoint, last_path)
        print(f"Saved resumable checkpoint: {last_path}")

        if stale_epochs >= args.patience:
            print("Early stopping triggered.")
            break

    writer.close()

    print("\nTraining finished.")
    print(f"Best validation Dice: {best_dice:.4f}")
    print(f"Run directory: {args.run_dir}")
    print("No test images or test labels were loaded.")


if __name__ == "__main__":
    main()