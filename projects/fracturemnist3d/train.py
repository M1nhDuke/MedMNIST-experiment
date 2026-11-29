"""FractureMNIST3D: train the 4 MONAI models on fracturemnist3d with 3 seeds.

    uv run python projects/fracturemnist3d/train.py                # everything
    uv run python projects/fracturemnist3d/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "fracturemnist3d"
EPOCHS = 100  # 1,027 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
