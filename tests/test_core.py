import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from model import build_model, segmentation_loss, segmentation_scores


def test_model_shape_and_loss():
    model = build_model(base_channels=4)
    images = torch.randn(2, 4, 64, 64)
    targets = (torch.rand(2, 1, 64, 64) > 0.8).float()

    logits = model(images)
    assert logits.shape == targets.shape

    loss, dice = segmentation_loss(logits, targets, "dice_bce")
    assert torch.isfinite(loss)
    assert 0.0 <= float(dice) <= 1.0


def test_identical_masks_have_perfect_scores():
    mask = np.zeros((32, 32, 16), dtype=np.uint8)
    mask[8:20, 10:22, 4:12] = 1

    scores = segmentation_scores(mask, mask)
    assert scores["dice"] == 1.0
    assert scores["iou"] == 1.0
    assert scores["sensitivity"] == 1.0