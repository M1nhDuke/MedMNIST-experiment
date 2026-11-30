# NoduleMNIST3D

The NoduleMNIST3D is based on the LIDC-IDRI, a large public lung nodule dataset, containing images from thoracic CT scans. The dataset is designed for both lung nodule segmentation and 5-level malignancy classification task. To perform binary classification, we categorize cases with malignancy level 1/2 into negative class and 4/5 into positive class, ignoring the cases with malignancy level 3. We split the source dataset with a ratio of 7:1:2 into training, validation and test set, and center-crop the spatially normalized images (with a spacing of 1mm×1mm×1mm) into 28×28×28.

| | |
|---|---|
| Modality | Chest CT |
| Task | binary-class (2 classes) |
| Input | 28×28×28, 1 channel |
| Train / val / test | 1,158 / 165 / 310 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | 0.879 | 0.842 | 33.14 M | 10.4 min | 46 |
| EfficientNet-B0 | 0.867 | 0.858 | 4.69 M | 15.6 min | 66 |
| ViT | 0.831 | 0.845 | 2.75 M | 2.5 min | 9 |
| U-Net (ours) | **0.900** | 0.823 | 7.07 M | 6.3 min | 15 |

## Run

From the repo root:

```bash
uv run python projects/nodulemnist3d/train.py                # all 4 models, seed 0
uv run python projects/nodulemnist3d/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
