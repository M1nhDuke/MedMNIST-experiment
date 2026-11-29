"""TissueMNIST: train the 4 MONAI models on tissuemnist with 3 seeds.

    uv run python projects/tissuemnist/train.py                # everything
    uv run python projects/tissuemnist/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "tissuemnist"
EPOCHS = 30  # 165,466 training images (> 50k, so 30 epochs instead of 100)

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
