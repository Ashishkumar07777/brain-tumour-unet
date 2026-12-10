import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import UNet


def build_model(base_channels=16):
    channels = tuple(
        base_channels * multiplier for multiplier in (1, 2, 4, 8, 16)
    )

    return UNet(
        spatial_dims=2,
        in_channels=4,
        out_channels=1,
        channels=channels,
        strides=(2, 2, 2, 2),
        num_res_units=2,
        dropout=0.0,
    )


def segmentation_loss(logits, target, kind="dice_bce"):
    """Dice loss with optional binary cross-entropy."""
    probabilities = torch.sigmoid(logits)
    dimensions = (1, 2, 3)

    intersection = (probabilities * target).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + target.sum(dim=dimensions)

    soft_dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
    dice_loss = 1.0 - soft_dice.mean()

    if kind == "dice":
        total_loss = dice_loss
    elif kind == "dice_bce":
        bce = F.binary_cross_entropy_with_logits(logits, target)
        total_loss = bce + dice_loss
    else:
        raise ValueError(f"Unknown loss: {kind}")

    return total_loss, soft_dice.mean().detach()


@torch.inference_mode()
def predict_volume(model, image, device, threshold=0.5, batch_size=16):
    """Predict a complete H x W x D volume using 2D slice inference."""
    height, width, depth, _ = image.shape

    # Four downsampling operations require dimensions divisible by 16.
    pad_h = (-height) % 16
    pad_w = (-width) % 16

    padded = np.pad(
        image,
        ((0, pad_h), (0, pad_w), (0, 0), (0, 0)),
        mode="constant",
    )

    # D x 4 x H x W, allowing depth to act as the batch dimension.
    volume = padded.transpose(2, 3, 0, 1)
    prediction = np.empty(
        (depth, height + pad_h, width + pad_w),
        dtype=bool,
    )

    use_amp = device.type == "cuda"

    for start in range(0, depth, batch_size):
        end = min(start + batch_size, depth)
        batch = torch.from_numpy(
            np.ascontiguousarray(volume[start:end])
        ).to(device)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch)
            probabilities = torch.sigmoid(logits[:, 0])

        prediction[start:end] = (
            probabilities >= threshold
        ).cpu().numpy()

    prediction = prediction[:, :height, :width]
    return prediction.transpose(1, 2, 0)


def segmentation_scores(prediction, target):
    """Calculate metrics for one complete binary volume."""
    pred = prediction.astype(bool)
    true = target.astype(bool)

    tp = np.count_nonzero(pred & true)
    fp = np.count_nonzero(pred & ~true)
    fn = np.count_nonzero(~pred & true)

    if tp + fp + fn == 0:
        dice = 1.0
        iou = 1.0
    else:
        dice = 2.0 * tp / (2.0 * tp + fp + fn)
        iou = tp / (tp + fp + fn)

    sensitivity = tp / (tp + fn) if tp + fn else 1.0

    return {
        "dice": float(dice),
        "iou": float(iou),
        "sensitivity": float(sensitivity),
    }