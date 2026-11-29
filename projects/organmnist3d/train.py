"""OrganMNIST3D: train the 5 MONAI models on organmnist3d with 3 seeds.

    uv run python projects/organmnist3d/train.py                # everything
    uv run python projects/organmnist3d/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "organmnist3d"
EPOCHS = 100  # 971 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
