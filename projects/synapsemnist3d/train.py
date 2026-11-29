"""SynapseMNIST3D: train the 5 MONAI models on synapsemnist3d with 3 seeds.

    uv run python projects/synapsemnist3d/train.py                # everything
    uv run python projects/synapsemnist3d/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "synapsemnist3d"
EPOCHS = 100  # 1,230 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
