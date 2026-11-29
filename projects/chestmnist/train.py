"""ChestMNIST: train the 5 MONAI models on chestmnist with 3 seeds.

    uv run python projects/chestmnist/train.py                # everything
    uv run python projects/chestmnist/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "chestmnist"
EPOCHS = 30  # 78,468 training images (> 50k, so 30 epochs instead of 100)

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
