# FractureMNIST3D

The FractureMNIST3D is based on the RibFrac Dataset, containing around 5,000 rib fractures from 660 computed tomography 153 (CT) scans. The dataset organizes detected rib fractures into 4 clinical categories (i.e., buckle, nondisplaced, displaced, and segmental rib fractures). As we use low-resolution images, we disregard segmental rib fractures and classify 3 types of rib fractures (i.e., buckle, nondisplaced, and displaced). For each annotated fracture area, we calculate its center and resize the center-cropped 64mm×64mm×64mm image into 28×28×28. The official split of training, validation and test set is used.

| | |
|---|---|
| Modality | Chest CT |
| Task | multi-class (3 classes) |
| Input | 28×28×28, 1 channel |
| Train / val / test | 1,027 / 103 / 240 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.714** | 0.483 | 33.14 M | 9.3 min | 15 |
| EfficientNet-B0 | 0.645 | 0.479 | 4.69 M | 15.1 min | 66 |
| ViT | 0.598 | 0.425 | 2.75 M | 2.6 min | 40 |
| U-Net (ours) | 0.633 | 0.312 | 7.07 M | 6.2 min | 6 |

## Run

From the repo root:

```bash
uv run python projects/fracturemnist3d/train.py                # all 4 models, seed 0
uv run python projects/fracturemnist3d/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
