# Quantifying the Impact of Segmentation and Metadata Fusion in Melanoma Classification — code, data splits and results

Code and outputs for manuscript SASC-D-26-00971 (Systems and Soft Computing), second revision.
Every number in the revised manuscript can be traced to a file in `results/`.

## Contents

| Path | Content |
|---|---|
| `code/SASC_R2_patient_cv_kaggle.ipynb` | Complete pipeline (Kaggle, one NVIDIA T4): cohort provenance, image resizing, U-Net training and evaluation (ISIC 2018 Task 1, PH2), lesion enhancement, patient-grouped folds, hyperparameter search, 31 training runs, statistics |
| `code/sasc_lib.py` | Library used by the notebook (data, models, LoRA, training, ABC and random search, U-Net, Grad-CAM, clustered bootstrap, operating points) |
| `code/extra_representative.py` | Patient-clustered bootstrap on the prevalence-representative test sets (run from `results/`) |
| `data/cohort_folds.csv` | The 5,941 ISIC 2020 cohort images: image name, patient ID, label and test fold (1–5) |
| `data/cohort_provenance.json` | Derivation of the cohort from the 33,126 ISIC 2020 training images; retained vs. excluded patients |
| `data/cohort_site_distribution.csv` | Anatomical-site distribution of retained vs. excluded images |
| `data/split_table.csv` | Patients, images, melanomas and melanoma patients of every training/validation/test partition |
| `results/hpo.json` | Search space, data and all 60 evaluations (30 ABC, 30 random search) with hyperparameters, losses and run times |
| `results/segmentation/` | U-Net metrics (ISIC 2018 test, PH2 per image), enhancement statistics, example figure, trained weights (`unet.pt`) |
| `results/cv/<model>/fold<k>/` | Per run: `run_info.json` (configuration, training history, best epoch, run time, parameters, metadata scaling, branch ablation), validation and test predictions, test predictions on the `unknown`-diagnosis images (`test_extra_predictions.csv`) |
| `results/stats/` | T1 discrimination, T2/T3 effects and interaction, T4 operating points, T5/T5b representative test, T6 run details, T7 determinism, T8 branch ablation, T9 metadata permutation importance, T10 Grad-CAM localisation, pooled predictions, ROC/PR figure |

Models: A image only, B + segmentation, C + metadata, D + both (hybrid ConvNeXt-Tiny + ViT-B/16); E ConvNeXt only; F ViT only; `C_meta_repeat` is the repeated run of C on fold 1.

## Data

The images are not redistributed. Required Kaggle inputs (public):
- ISIC 2020 training set (SIIM-ISIC Melanoma Classification competition data, including `train.csv`)
- ISIC 2018 Task 1 training images and ground-truth masks
- PH2 dataset

## Running

1. Create a Kaggle notebook with a T4 GPU and add the three datasets above as inputs.
2. Upload `code/SASC_R2_patient_cv_kaggle.ipynb` and run all cells (about 6.2 h). The notebook installs `albumentations==1.4.18` and `timm`; the reported runs used PyTorch 2.11.0+cu130.
3. Outputs are written to `/kaggle/working/` and zipped as `sasc_r2_results.zip`; finished runs are skipped when the notebook is restarted.

Random seed 42 is used throughout. One attention kernel of the ViT backward pass has no deterministic implementation on the GPU, so repeated runs are not bitwise identical (`results/stats/T7_determinism.json`).
