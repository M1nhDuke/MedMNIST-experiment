"""Data loading, training and evaluation shared by every project folder."""
import argparse
import json
import time
from pathlib import Path

import medmnist
import pandas as pd
import torch
from medmnist import INFO, Evaluator
from monai.data import DataLoader, set_track_meta
from monai.transforms import ScaleIntensityRange
from monai.utils import set_determinism
from torch import nn
from torch.utils.data import TensorDataset

from .models import MODELS, build

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
SIZE = 28
BATCH = {2: 128, 3: 32}  # by spatial dims, as in the MedMNIST v2 paper
set_track_meta(False)  # plain tensors out of MONAI transforms; we need no metadata


def load_split(flag, split):
    """Whole split as (images in [-1, 1] shaped N,C,*spatial ; labels N,k)."""
    DATA_ROOT.mkdir(exist_ok=True)
    ds = getattr(medmnist, INFO[flag]["python_class"])(split=split, size=SIZE, root=str(DATA_ROOT), download=True)
    x = torch.from_numpy(ds.imgs).float()
    x = x.permute(0, 3, 1, 2) if x.ndim == 4 and x.shape[-1] == 3 else x.unsqueeze(1)  # RGB 2D vs gray 2D / 3D
    return ScaleIntensityRange(a_min=0, a_max=255, b_min=-1, b_max=1)(x), torch.from_numpy(ds.labels)


@torch.no_grad()
def predict(model, x, device, multilabel):
    model.eval()
    out, b = [], BATCH[x.ndim - 2]
    for i in range(0, len(x), b):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(x[i:i + b].to(device)).float()
        out.append((logits.sigmoid() if multilabel else logits.softmax(1)).cpu())
    return torch.cat(out).numpy()


def train_one(flag, data, model_name, seed, epochs, out_dir, device):
    run_dir = out_dir / f"{model_name}_seed{seed}"
    if (run_dir / "metrics.json").exists():
        print(f"skip {flag} {run_dir.name}: already done")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    set_determinism(seed)
    info = INFO[flag]
    multilabel = info["task"] == "multi-label, binary-class"
    (xtr, ytr), (xva, _), (xte, _) = data["train"], data["val"], data["test"]
    model = build(model_name, xtr.ndim - 2, info["n_channels"], len(info["label"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [epochs // 2, epochs * 3 // 4], gamma=0.1)
    loss_fn = nn.BCEWithLogitsLoss() if multilabel else nn.CrossEntropyLoss()
    y = ytr.float() if multilabel else ytr[:, 0].long()
    b = BATCH[xtr.ndim - 2]
    # a lone last sample breaks BatchNorm on 1x1 maps; only OrganAMNIST hits this (34,561 = 270 x 128 + 1)
    loader = DataLoader(TensorDataset(xtr, y), batch_size=b, shuffle=True, drop_last=len(xtr) % b == 1,
                        pin_memory=device.type == "cuda")
    ev_val, ev_test = (Evaluator(flag, s, size=SIZE, root=str(DATA_ROOT)) for s in ("val", "test"))

    best_auc, best_epoch, curves, t0 = -1.0, 0, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = loss_fn(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(xb)
        val_auc, val_acc = ev_val.evaluate(predict(model, xva, device, multilabel))
        curves.append(dict(epoch=epoch, lr=sched.get_last_lr()[0], train_loss=total.item() / len(xtr),
                           val_auc=val_auc, val_acc=val_acc))
        sched.step()
        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"{flag} {model_name} s{seed} ep{epoch}/{epochs} loss {curves[-1]['train_loss']:.4f} "
              f"val auc {val_auc:.4f} acc {val_acc:.4f}", flush=True)
    train_time = time.time() - t0

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    test_auc, test_acc = ev_test.evaluate(predict(model, xte, device, multilabel))
    pd.DataFrame(curves).to_csv(run_dir / "curves.csv", index=False)
    metrics = dict(dataset=flag, model=model_name, seed=seed, epochs=epochs,
                   params=sum(p.numel() for p in model.parameters()), train_time_s=round(train_time, 1),
                   best_epoch=best_epoch, val_auc=best_auc, test_auc=test_auc, test_acc=test_acc)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))  # written last: marks the run done
    print(f"done {flag} {model_name} s{seed}: test auc {test_auc:.4f} acc {test_acc:.4f}", flush=True)


def main(flag, epochs, project_dir):
    p = argparse.ArgumentParser(description=f"Train MONAI models on {flag}")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=epochs)
    p.add_argument("--out", type=Path, default=Path(project_dir) / "results")
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {s: load_split(flag, s) for s in ("train", "val", "test")}
    for seed in a.seeds:
        for m in a.models:
            train_one(flag, data, m, seed, a.epochs, a.out, device)
