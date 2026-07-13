# Ethmoidal Artery Segmentation from CT Scans

Deep-learning pipeline for automatic 3D segmentation of the **anterior ethmoidal artery** in head CT scans, built with [MONAI](https://monai.io/) and PyTorch. The ethmoidal artery is a small, thin vessel that is clinically important to locate before endoscopic sinus surgery, since accidental injury can cause serious bleeding or orbital complications — this makes it a challenging target for segmentation due to its size and low contrast relative to the noisy label volume.

Main notebook: [`Segmentarea_arterei_etmoidale_v3 (2).ipynb`](<Segmentarea_arterei_etmoidale_v3 (2).ipynb>)

## Approach

Because the artery occupies only a tiny fraction of a full head CT volume, the notebook uses a **two-stage coarse-to-fine cascaded segmentation** strategy (a common pattern for small-structure 3D segmentation):

1. **Stage 1 — Coarse model**: A [`DynUNet`](https://docs.monai.io/en/stable/networks.html#dynunet) is trained on the full (downsampled/cropped) volume to roughly localize the artery. Ground-truth labels are morphologically **dilated** (`dilate_label`) before training so the coarse model has an easier, larger target to learn.
2. **Automatic ROI cropping**: The trained coarse model's prediction is post-processed (thresholding + connected-component analysis to keep only the largest/most plausible region) and used to crop a small bounding box, with padding, around the predicted artery location (`CoarsePredictionToCrop` transform).
3. **Stage 2 — Fine model**: A second `DynUNet`, initialized via transfer learning from the coarse model's weights, is trained only on the cropped ROI to produce a precise segmentation of the thin vessel.
4. **Iterative refinement**: The fine model is fine-tuned across several successive training runs (resuming from checkpoints, progressively lowering the learning rate and increasing sliding-window inference overlap) to keep pushing the Dice score up.
5. **Post-processing & threshold search**: Additional steps sweep the decision threshold, apply `KeepLargestConnectedComponent` cleanup, and try erosion-based refinement to squeeze out further gains on the thin, elongated structure.

## Data

- Source data is downloaded from Google Drive as a zip archive and converted from **DICOM to NIfTI** (`dicom2nifti`).
- Processed volumes are organized in an nnU-Net-style layout under `Date_Procesate_Final/`:
  - `imagesTr/`, `labelsTr/` — training images and masks
  - `imagesTs/`, `labelsTs/` — held-out test/validation images and masks
- Final predicted segmentations are exported as NIfTI files (using the original image header) to `Rezultate_Segmentare_Final/`.

## Notebook structure

| Section | Purpose |
|---|---|
| Setup | Install MONAI, SimpleITK, pydicom, nibabel, dicom2nifti, gdown |
| Data preparation | Download archive, convert DICOM → NIfTI, build `imagesTr/Ts`, `labelsTr/Ts` folders |
| Coarse transforms & training | MONAI `Compose` transform pipeline, label dilation, `DynUNet` coarse model training loop with deep supervision loss |
| Coarse model visualization | Overlay original CT / ground truth / coarse prediction / crop bounding box across anatomical planes |
| ROI cropping | `CoarsePredictionToCrop` transform that uses the coarse model to auto-crop the fine-stage input |
| Fine model training | `DynUNet` fine model, `DiceCELoss`, transfer learning from the coarse model, multiple resumed/refined training runs |
| Inference & export | High-overlap sliding-window inference, save predicted masks as NIfTI |
| Evaluation | Per-patient Dice score on the test set, mean/std/max summary statistics |
| Threshold search | Sweep the probability threshold to find the one maximizing Dice |
| Visualization & refinement | Side-by-side CT / ground truth / prediction plots, erosion-based prediction refinement |

## Model & training details

- Architecture: `monai.networks.nets.DynUNet` for both coarse and fine stages
- Loss: Dice + Cross-Entropy with deep supervision (auxiliary losses at intermediate decoder outputs)
- Sampling: `RandCropByPosNegLabeld` with a 3:1 positive:negative ratio to combat class imbalance from the tiny artery volume
- Inference: `sliding_window_inference`, with overlap progressively increased (up to 0.85) in later refinement stages for more stable predictions at patch borders
- Post-processing: `KeepLargestConnectedComponent` to remove spurious noise islands

### Training progression (fine model)

Training was resumed and refined across multiple runs as the validation Dice score improved:

| Run | Epochs | Best Dice at start |
|---|---|---|
| Initial fine-tuning | 0 → 200 | — |
| Resume 1 | 200 → 400 | 0.1773 |
| Resume 2 (refinement) | 400 → 500 | 0.2178 |
| Resume 3 (final refinement) | 500 → 600 | 0.2207 |

The low absolute Dice scores reflect the difficulty of segmenting a very thin, low-volume vascular structure — small localization or boundary errors have an outsized effect on Dice for this type of target.

## Requirements

Installed directly in the notebook via `%pip install`:

```
monai[all] SimpleITK pydicom nibabel huggingface-hub dcm2niix filelock dicom2nifti gdown
```

Plus a standard PyTorch + NumPy + SciPy + Matplotlib environment. A CUDA-capable GPU is strongly recommended (the notebook auto-detects `cuda`/`cpu`).
