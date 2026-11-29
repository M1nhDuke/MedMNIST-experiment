"""OCTMNIST: train the 4 MONAI models on octmnist with 3 seeds.

    uv run python projects/octmnist/train.py                # everything
    uv run python projects/octmnist/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "octmnist"
EPOCHS = 30  # 97,477 training images (> 50k, so 30 epochs instead of 100)

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
