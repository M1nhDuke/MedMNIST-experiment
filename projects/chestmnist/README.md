# ChestMNIST

The ChestMNIST is based on the NIH-ChestXray14 dataset, a dataset comprising 112,120 frontal-view X-Ray images of 30,805 unique patients with the text-mined 14 disease labels, which could be formulized as a multi-label binary-class classification task. We use the official data split, and resize the source images of 1×1024×1024 into 1×28×28.

| | |
|---|---|
| Modality | Chest X-ray |
| Task | multi-label, binary-class (14 classes) |
| Input | 28×28, 1 channel |
| Train / val / test | 78,468 / 11,219 / 22,433 |
| Epochs | 30 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.770** | 0.947 | 11.18 M | 8.3 min | 7 |
| EfficientNet-B0 | 0.689 | 0.947 | 4.02 M | 14.6 min | 30 |
| ViT | 0.676 | 0.947 | 2.68 M | 7.8 min | 26 |
| U-Net (ours) | 0.757 | 0.939 | 2.40 M | 6.0 min | 6 |

## Run

From the repo root:

```bash
uv run python projects/chestmnist/train.py                # all 4 models, seed 0
uv run python projects/chestmnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
