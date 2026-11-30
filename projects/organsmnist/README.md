# OrganSMNIST

The OrganSMNIST is based on 3D computed tomography (CT) images from Liver Tumor Segmentation Benchmark (LiTS). It is renamed from OrganMNIST_Sagittal (in MedMNIST v1) for simplicity. We use bounding-box annotations of 11 body organs from another study to obtain the organ labels. Hounsfield-Unit (HU) of the 3D images are transformed into gray-scale with an abdominal window. We crop 2D images from the center slices of the 3D bounding boxes in sagittal views (planes). The images are resized into 1×28×28 to perform multi-class classification of 11 body organs. 115 and 16 CT scans from the source training set are used as training and validation set, respectively. The 70 CT scans from the source test set are treated as the test set.

| | |
|---|---|
| Modality | Abdominal CT (sagittal) |
| Task | multi-class (11 classes) |
| Input | 28×28, 1 channel |
| Train / val / test | 13,932 / 2,452 / 8,827 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.972** | 0.776 | 11.17 M | 4.9 min | 20 |
| EfficientNet-B0 | 0.958 | 0.734 | 4.02 M | 7.3 min | 31 |
| ViT | 0.959 | 0.711 | 2.68 M | 3.0 min | 46 |
| U-Net (ours) | 0.968 | 0.742 | 2.40 M | 3.3 min | 10 |

## Run

From the repo root:

```bash
uv run python projects/organsmnist/train.py                # all 4 models, seed 0
uv run python projects/organsmnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
