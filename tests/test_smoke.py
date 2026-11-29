import pytest
import torch

from medmnist_core.models import MODELS, build


@pytest.mark.parametrize("spatial_dims", [2, 3])
@pytest.mark.parametrize("name", MODELS)
def test_one_train_step(name, spatial_dims):
    model = build(name, spatial_dims, in_channels=3, num_classes=5)
    x = torch.randn(2, 3, *([28] * spatial_dims))
    logits = model(x)
    assert logits.shape == (2, 5)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 4]))
    loss.backward()
    torch.optim.Adam(model.parameters()).step()
    assert torch.isfinite(loss)
