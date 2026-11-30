# VesselMNIST3D

The VesselMNIST3D is based on an open-access 3D intracranial aneurysm dataset, IntrA, containing 103 3D models (meshes) of entire brain vessels collected by reconstructing MRA images. 1,694 healthy vessel segments and 215 aneurysm segments are generated automatically from the complete models. We fix the non-watertight mesh with PyMeshFix and voxelize the watertight mesh with trimesh into 28×28×28 voxels. We split the source dataset with a ratio of 7:1:2 into training, validation and test set.

| | |
|---|---|
| Modality | Shape (brain MRA) |
| Task | binary-class (2 classes) |
| Input | 28×28×28, 1 channel |
| Train / val / test | 1,335 / 191 / 382 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.851** | 0.887 | 33.14 M | 11.5 min | 22 |
| EfficientNet-B0 | 0.810 | 0.903 | 4.69 M | 16.9 min | 35 |
| ViT | 0.764 | 0.866 | 2.75 M | 2.9 min | 48 |
| U-Net (ours) | 0.784 | 0.885 | 7.07 M | 7.3 min | 2 |

## Run

From the repo root:

```bash
uv run python projects/vesselmnist3d/train.py                # all 4 models, seed 0
uv run python projects/vesselmnist3d/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
