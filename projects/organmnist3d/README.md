# OrganMNIST3D

The source of the OrganMNIST3D is the same as that of the Organ{A,C,S}MNIST. Instead of 2D images, we directly use the 3D bounding boxes and process the images into 28×28×28 to perform multi-class classification of 11 body organs. The same 115 and 16 CT scans as the Organ{A,C,S}MNIST from the source training set are used as training and validation set, respectively, and the same 70 CT scans as the Organ{A,C,S}MNIST from the source test set are treated as the test set.

| | |
|---|---|
| Modality | Abdominal CT |
| Task | multi-class (11 classes) |
| Input | 28×28×28, 1 channel |
| Train / val / test | 971 / 161 / 610 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.994** | 0.903 | 33.15 M | 8.5 min | 35 |
| EfficientNet-B0 | 0.985 | 0.870 | 4.70 M | 12.4 min | 47 |
| ViT | 0.972 | 0.795 | 2.75 M | 2.2 min | 80 |
| U-Net (ours) | **0.994** | 0.892 | 7.07 M | 5.4 min | 23 |

## Run

From the repo root:

```bash
uv run python projects/organmnist3d/train.py                # all 4 models, seed 0
uv run python projects/organmnist3d/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
