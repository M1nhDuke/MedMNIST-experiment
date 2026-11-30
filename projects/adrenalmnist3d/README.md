# AdrenalMNIST3D

The AdrenalMNIST3D is a new 3D shape classification dataset, consisting of shape masks from 1,584 left and right adrenal glands (i.e., 792 patients). Collected from Zhongshan Hospital Affiliated to Fudan University, each 3D shape of adrenal gland is annotated by an expert endocrinologist using abdominal computed tomography (CT), together with a binary classification label of normal adrenal gland or adrenal mass. Considering patient privacy, we do not provide the source CT scans, but the real 3D shapes of adrenal glands and their classification labels. We calculate the center of adrenal and resize the center-cropped 64mm×64mm×64mm volume into 28×28×28. The dataset is randomly split into training/validation/test set of 1,188/98/298 on a patient level.

| | |
|---|---|
| Modality | Shape (abdominal CT) |
| Task | binary-class (2 classes) |
| Input | 28×28×28, 1 channel |
| Train / val / test | 1,188 / 98 / 298 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | 0.758 | 0.789 | 33.14 M | 10.7 min | 38 |
| EfficientNet-B0 | **0.848** | 0.795 | 4.69 M | 15.3 min | 57 |
| ViT | 0.773 | 0.721 | 2.75 M | 2.5 min | 7 |
| U-Net (ours) | 0.827 | 0.232 | 7.07 M | 6.4 min | 1 |

## Run

From the repo root:

```bash
uv run python projects/adrenalmnist3d/train.py                # all 4 models, seed 0
uv run python projects/adrenalmnist3d/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
