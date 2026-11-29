"""BloodMNIST: train the 5 MONAI models on bloodmnist with 3 seeds.

    uv run python projects/bloodmnist/train.py                # everything
    uv run python projects/bloodmnist/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "bloodmnist"
EPOCHS = 100  # 11,959 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
