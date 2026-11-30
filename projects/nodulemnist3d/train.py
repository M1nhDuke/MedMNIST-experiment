"""NoduleMNIST3D: train the 4 MONAI models on nodulemnist3d (seed 0).

    uv run python projects/nodulemnist3d/train.py                # everything
    uv run python projects/nodulemnist3d/train.py --models unet
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "nodulemnist3d"
EPOCHS = 100  # 1,158 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
