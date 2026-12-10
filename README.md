# Brain Tumour Segmentation from Multi-Parametric MRI Using U-Net

A reproducible deep-learning project for **whole-tumour segmentation** from
multi-parametric brain MRI using a 2D residual U-Net.

The model was developed and evaluated using Medical Segmentation Decathlon
Task01_BrainTumour. It uses four MRI modalities and produces a binary
whole-tumour segmentation.

> **Research disclaimer:** This project is research and educational software.
> It is not a clinically validated diagnostic tool and must not be used for
> patient care or clinical decision-making.

---

## Project overview

Brain tumour segmentation is challenging because tumours vary in size, shape,
location, and appearance. Manual delineation is also time-consuming and can
vary between observers.

This project investigates whether a U-Net can learn to delineate the complete
tumour region from four complementary MRI modalities:

- FLAIR
- T1-weighted MRI
- T1-contrast-enhanced MRI
- T2-weighted MRI

The three annotated tumour regions in the dataset are combined into one binary
target:

- **0:** Background
- **1:** Whole tumour
  - Original label 1: oedema
  - Original label 2: non-enhancing tumour
  - Original label 3: enhancing tumour

The project includes:

- NIfTI medical-image loading
- Four-channel MRI preprocessing
- Patient-level train/validation/test separation
- 2D residual U-Net implementation
- Dice + binary cross-entropy training
- Checkpointing and resumable training
- Volume-level inference
- Dice, IoU, sensitivity, and HD95 evaluation
- Quantitative and qualitative error analysis
- Automated tests
- A single-case demonstration workflow

---

## Final results

The model was evaluated once on **73 held-out test cases**. The best
checkpoint was selected using validation performance and was saved at
**epoch 17**. The segmentation threshold was fixed at **0.5**.

| Metric | Mean ± standard deviation |
|---|---:|
| Dice similarity coefficient | **0.8024 ± 0.1261** |
| Intersection over Union | **0.6870 ± 0.1631** |
| Sensitivity | **0.8031 ± 0.1486** |
| 95th-percentile Hausdorff distance | **33.72 ± 23.46 mm** |

A Dice score is a measure of spatial overlap, **not classification accuracy**.
Performance varied between patients, and high Dice scores did not always imply
accurate tumour boundaries.

A separate validation-case demonstration, BRATS_442, produced:

| Demonstration case | Dice | IoU |
|---|---:|---:|
| BRATS_442 | 0.9542 | 0.9124 |

This single-case result is not a replacement for the 73-case test evaluation.

---

## Dataset

### Source

**Medical Segmentation Decathlon — Task01_BrainTumour**

- Website: https://medicaldecathlon.com/
- Description: Glioma segmentation in multi-parametric brain MRI
- Dataset release: 2.0, 04/05/2018
- Dataset metadata licence: CC-BY-SA 4.0

Users must review and comply with the dataset’s current licence, access terms,
and citation requirements. The dataset is not redistributed through this
repository.

### Valid supervised dataset

The archive contains hidden macOS metadata files beginning with `._`. These
files are not MRI scans and are excluded from processing.

After excluding these files and matching image/label pairs:

- Valid labelled cases: **484**
- Valid case identifiers: **BRATS_001 to BRATS_484**
- Modalities per case: **4**
- Example image shape: **240 × 240 × 155 × 4**
- Example mask shape: **240 × 240 × 155**
- Voxel spacing for the inspected case: **1 × 1 × 1 mm**

### Expected local dataset structure

```text
Task01_BrainTumour/
├── dataset.json
├── imagesTr/
│   ├── BRATS_001.nii.gz
│   ├── BRATS_002.nii.gz
│   └── ...
└── labelsTr/
    ├── BRATS_001.nii.gz
    ├── BRATS_002.nii.gz
    └── ...
```

The training code expects every image to have four channels in this order:

```text
Channel 0: FLAIR
Channel 1: T1w
Channel 2: T1-contrast-enhanced
Channel 3: T2w
```

---

## Data separation

A fixed patient-level split was created before model development:

| Partition | Cases | Purpose |
|---|---:|---|
| Training | 338 | Model optimisation |
| Validation | 73 | Checkpoint selection and early stopping |
| Test | 73 | Final held-out evaluation |

Each BRATS case is treated as one patient. Cases were never divided randomly
by slice, because adjacent slices from one patient could otherwise appear in
both training and evaluation partitions and cause data leakage.

Split fingerprint:

```text
SHA-256:
56a210cb275463912a8565d012e71e2edbb350177646659233ed3995435a14c5
```

The training program verifies that:

- Each partition contains the expected number of cases.
- Training, validation, and test case identifiers are disjoint.
- The saved split contains 484 unique cases.
- Test images and test labels are not loaded during training.

---

## Methodology

### 1. Preprocessing

- Load NIfTI volumes using NiBabel.
- Check image/label spatial dimensions and affine alignment.
- Exclude archive metadata files beginning with `._`.
- Convert labels greater than zero into the whole-tumour target.
- Apply channel-wise z-score normalisation.
- Calculate intensity statistics using nonzero brain voxels only.
- Keep voxels outside the brain at zero after normalisation.
- Load volumes individually rather than loading the entire dataset into RAM.

### 2. Training patches

- Patch size: **128 × 128**
- Sample tumour-centred and random training patches.
- Use training data only for patch extraction.
- Apply training-only augmentation:
  - Horizontal and vertical flips
  - Random 90-degree rotations

### 3. Architecture

The model is a configurable MONAI residual U-Net:

| Setting | Value |
|---|---|
| Architecture | 2D residual U-Net |
| Input channels | 4 |
| Output channels | 1 |
| Encoder channels | 16, 32, 64, 128, 256 |
| Residual units per block | 2 |
| Training output | Raw logits |
| Inference threshold | 0.5 |

### 4. Optimisation

| Setting | Value |
|---|---:|
| Loss | Dice + BCE-with-logits |
| Optimiser | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.00001 |
| Epochs | 20 |
| Volumes per epoch | 48 |
| Slices per volume | 16 |
| Batch size | 8 |
| Early-stopping patience | 6 epochs |

Mixed-precision training was used on an NVIDIA Tesla T4 GPU. Model selection
used validation Dice, and the best checkpoint was saved at epoch 17.

---

## Repository structure

```text
brain-tumour-unet/
├── configs/
├── reports/
├── src/
│   ├── data.py          # Dataset indexing, loading, and patches
│   ├── model.py         # U-Net, loss, inference, and basic metrics
│   ├── train.py         # Reproducible training and checkpointing
│   ├── evaluate.py      # Held-out test evaluation
│   └── predict.py       # Inference entry point, if supplied
├── tests/
│   └── test_core.py     # Automated tests
├── .gitignore
├── requirements.txt
└── README.md
```

Some filenames may differ slightly between project versions; use the files
provided in this repository as the source of truth.

---

## Installation

### Option A: Visual Studio Code on Windows

These steps are intended for development and lightweight testing. Full model
training was performed in Google Colab.

Open **Command Prompt** in VS Code:

```bat
cd /d C:\Users\user\brain-tumour-unet
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Or in PowerShell:

```powershell
cd C:\Users\user\brain-tumour-unet
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the PyTorch build appropriate for the machine from the official
PyTorch instructions:

https://pytorch.org/get-started/locally/

### Option B: Google Colab with GPU

1. Select **Runtime → Change runtime type → GPU**.
2. Clone the repository:

```bash
git clone https://github.com/Ashishkumar07777/brain-tumour-unet.git
cd brain-tumour-unet
```

3. Install dependencies:

```python
import sys
import subprocess

subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-r",
        "requirements.txt",
    ],
    check=True,
)
```

4. Verify CUDA:

```python
import torch

assert torch.cuda.is_available(), "A GPU is required for full training."
print(torch.cuda.get_device_name(0))
```

---

## Running the tests

From the repository root:

```bash
python -m pytest -q
```

The tests are designed to check core functionality without requiring the full
medical dataset. They cover areas such as:

- Model input/output shapes
- Loss calculations
- Segmentation metrics
- Data preparation
- Patient-level split safety

---

## Preparing the dataset in Google Colab

Google Drive is used for persistent storage. The dataset is copied and
extracted to Colab’s temporary local disk for faster access during training.

### 1. Mount Google Drive

```python
from google.colab import drive

drive.mount("/content/drive")
```

### 2. Set the actual archive path

Replace this example with the real location of your dataset ZIP:

```python
from pathlib import Path

archive = Path(
    "/content/drive/MyDrive/datasets/Task01_BrainTumour.zip"
)

print("Archive exists:", archive.exists())
assert archive.is_file(), f"Dataset archive not found: {archive}"
```

Do not use a placeholder path. If the archive is stored elsewhere, use its
actual path.

### 3. Copy and extract the dataset

```python
import shutil

work = Path("/content/dataset_work")
work.mkdir(parents=True, exist_ok=True)

local_archive = work / archive.name

if not local_archive.exists():
    shutil.copy2(archive, local_archive)

shutil.unpack_archive(str(local_archive), str(work))

data_root = work / "Task01_BrainTumour"

print("Dataset root:", data_root)
print("Images:", len(list((data_root / "imagesTr").glob("*.nii.gz"))))
print("Labels:", len(list((data_root / "labelsTr").glob("*.nii.gz"))))
```

If the archive creates a different parent-folder structure, set `data_root`
to the folder that directly contains `imagesTr` and `labelsTr`.

### 4. Restore or verify the split

The original experimental split is stored separately in Google Drive:

```text
/content/drive/MyDrive/brain-tumour-unet/split.json
```

The training script loads this file and creates a compatible run-specific
copy. It does not regenerate or overwrite the original split.

---

## Training

### Smoke test

Run this before full training:

```bash
python src/train.py \
  --data-root /content/dataset_work/Task01_BrainTumour \
  --split-file /content/drive/MyDrive/brain-tumour-unet/split.json \
  --run-dir /content/drive/MyDrive/brain-tumour-unet/runs/smoke \
  --smoke-test
```

The smoke test uses only:

- 2 training cases
- 1 validation case
- 0 test cases
- A very small number of optimisation steps

A low smoke-test Dice score is expected and is not an experimental result.

### Full baseline training

```bash
python src/train.py \
  --data-root /content/dataset_work/Task01_BrainTumour \
  --split-file /content/drive/MyDrive/brain-tumour-unet/split.json \
  --run-dir /content/drive/MyDrive/brain-tumour-unet/runs/baseline \
  --epochs 20 \
  --volumes-per-epoch 48 \
  --slices-per-volume 16 \
  --val-volumes 24 \
  --batch-size 8
```

Training saves:

```text
runs/baseline/
├── best.pt           # Best validation checkpoint
├── last.pt           # Resumable checkpoint
├── config.json       # Experiment configuration
├── history.json      # Training and validation history
├── split.json        # Run-compatible split
└── tensorboard/      # Training curves
```

### Resume after a Colab disconnection

```bash
python src/train.py \
  --data-root /content/dataset_work/Task01_BrainTumour \
  --split-file /content/drive/MyDrive/brain-tumour-unet/split.json \
  --run-dir /content/drive/MyDrive/brain-tumour-unet/runs/baseline \
  --epochs 20 \
  --volumes-per-epoch 48 \
  --slices-per-volume 16 \
  --val-volumes 24 \
  --batch-size 8 \
  --resume /content/drive/MyDrive/brain-tumour-unet/runs/baseline/last.pt
```

Colab local storage is temporary. Checkpoints, logs, results, and important
figures should be stored in Google Drive.

---

## Evaluation

Final evaluation should be run only after the model and threshold 
