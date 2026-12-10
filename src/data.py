from pathlib import Path
import json

import nibabel as nib
import numpy as np


def find_labelled_cases(root):
    """Return (case_id, image_path, label_path) for labelled MSD cases."""
    root = Path(root)
    image_dir = root / "imagesTr"
    label_dir = root / "labelsTr"

    cases = []
    for image_path in sorted(image_dir.glob("*.nii.gz")):
        label_path = label_dir / image_path.name
        if label_path.exists():
            case_id = image_path.name.replace(".nii.gz", "")
            cases.append((case_id, image_path, label_path))

    if not cases:
        raise FileNotFoundError(
            f"No image/label pairs found under {root}. "
            "Expected imagesTr/ and labelsTr/."
        )

    return cases


def get_cases(root, split_file, seed=42):
    """
    Create or load a patient-level 70/15/15 split.
    A split file is saved so evaluation always uses exactly the same patients.
    """
    root = Path(root)
    split_file = Path(split_file)
    cases = find_labelled_cases(root)
    cases_by_id = {case[0]: case for case in cases}

    if split_file.exists():
        split = json.loads(split_file.read_text(encoding="utf-8"))
    else:
        if len(cases) < 10:
            raise ValueError("At least 10 labelled cases are required.")

        rng = np.random.default_rng(seed)
        order = rng.permutation(len(cases))

        n_test = max(1, round(len(cases) * 0.15))
        n_val = max(1, round(len(cases) * 0.15))

        split_indices = {
            "test": order[:n_test],
            "val": order[n_test:n_test + n_val],
            "train": order[n_test + n_val:],
        }

        split = {"seed": seed}
        for name, indices in split_indices.items():
            split[name] = [cases[int(i)][0] for i in indices]

        split_file.parent.mkdir(parents=True, exist_ok=True)
        split_file.write_text(json.dumps(split, indent=2), encoding="utf-8")

    result = {}
    for name in ("train", "val", "test"):
        missing = [case_id for case_id in split[name] if case_id not in cases_by_id]
        if missing:
            raise FileNotFoundError(f"Cases missing from dataset: {missing[:5]}")
        result[name] = [cases_by_id[case_id] for case_id in split[name]]

    return result


def normalise_image(image):
    """Channel-wise z-score normalisation using nonzero brain voxels."""
    if image.ndim != 4 or image.shape[-1] != 4:
        raise ValueError(
            f"Expected an H x W x D x 4 MRI volume, received {image.shape}."
        )

    image = image.astype(np.float32, copy=True)
    brain = np.any(image != 0, axis=-1)

    if not brain.any():
        raise ValueError("The MRI volume appears to be empty.")

    for channel in range(image.shape[-1]):
        values = image[..., channel][brain]
        mean = float(values.mean())
        std = float(values.std())
        image[..., channel] = (image[..., channel] - mean) / max(std, 1e-8)

    image[~brain] = 0.0
    return image


def load_volume(case):
    """
    Load and normalise one case.

    Returns:
        image: float32 array H x W x D x 4
        target: uint8 binary array H x W x D
        spacing: voxel spacing in millimetres
        reference: NIfTI object used when saving predictions
    """
    _, image_path, label_path = case

    image_nii = nib.as_closest_canonical(nib.load(str(image_path)))
    label_nii = nib.as_closest_canonical(nib.load(str(label_path)))

    image = image_nii.get_fdata(dtype=np.float32)
    label = np.asanyarray(label_nii.dataobj)

    if label.ndim == 4 and label.shape[-1] == 1:
        label = label[..., 0]

    if image.shape[:3] != label.shape:
        raise ValueError(
            f"Image/label shape mismatch for {image_path.name}: "
            f"{image.shape[:3]} versus {label.shape}"
        )

    image = normalise_image(image)
    target = (label > 0).astype(np.uint8)
    spacing = tuple(float(x) for x in image_nii.header.get_zooms()[:3])

    return image, target, spacing, image_nii


def _random_patch(image, target, patch_size, rng):
    height, width = target.shape

    if height < patch_size or width < patch_size:
        pad_h = max(0, patch_size - height)
        pad_w = max(0, patch_size - width)

        image = np.pad(
            image,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="constant",
        )
        target = np.pad(
            target,
            ((0, pad_h), (0, pad_w)),
            mode="constant",
        )
        height, width = target.shape

    # Usually centre the crop on a tumour voxel for positive slices.
    if rng.random() < 0.7 and target.any():
        coordinates = np.argwhere(target > 0)
        y, x = coordinates[int(rng.integers(len(coordinates)))]
        top = int(np.clip(y - patch_size // 2, 0, height - patch_size))
        left = int(np.clip(x - patch_size // 2, 0, width - patch_size))
    else:
        top = int(rng.integers(height - patch_size + 1)) if height > patch_size else 0
        left = int(rng.integers(width - patch_size + 1)) if width > patch_size else 0

    return (
        image[top:top + patch_size, left:left + patch_size],
        target[top:top + patch_size, left:left + patch_size],
    )


def make_training_patches(image, target, patch_size, count, rng):
    """Sample tumour-containing and random slices from one training volume."""
    depth = target.shape[2]
    positive_slices = np.flatnonzero(target.any(axis=(0, 1)))

    n_positive = count // 2
    if positive_slices.size:
        positive = rng.choice(
            positive_slices,
            size=n_positive,
            replace=positive_slices.size < n_positive,
        )
    else:
        positive = np.array([], dtype=int)

    n_random = count - len(positive)
    random_slices = rng.choice(
        depth,
        size=n_random,
        replace=depth < n_random,
    )

    indices = np.concatenate([positive, random_slices]).astype(int)
    rng.shuffle(indices)

    patches = []
    for z in indices:
        x = image[:, :, z, :]
        y = target[:, :, z]
        x, y = _random_patch(x, y, patch_size, rng)

        # Training-only augmentation.
        if rng.random() < 0.5:
            x, y = x[:, ::-1, :], y[:, ::-1]
        if rng.random() < 0.5:
            x, y = x[::-1, :, :], y[::-1, :]

        rotations = int(rng.integers(0, 4))
        if rotations:
            x = np.rot90(x, rotations, axes=(0, 1))
            y = np.rot90(y, rotations, axes=(0, 1))

        patches.append(
            (np.ascontiguousarray(x), np.ascontiguousarray(y))
        )

    return patches
