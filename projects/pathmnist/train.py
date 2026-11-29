"""PathMNIST: train the 5 MONAI models on pathmnist with 3 seeds.

    uv run python projects/pathmnist/train.py                # everything
    uv run python projects/pathmnist/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "pathmnist"
EPOCHS = 30  # 89,996 training images (> 50k, so 30 epochs instead of 100)

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
