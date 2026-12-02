"""Collect every run into results.csv, then regenerate report tables, figures and all READMEs.

    uv run python report/make_report.py && cd report && latexmk -pdf report.tex
    uv run python report/make_report.py --seeds 0 1 && cd report/seeds01 && latexmk -pdf report.tex

Seed 0 alone builds report/ and the READMEs; any other seed set builds report/seeds<ids>/ only.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
import pandas as pd
import torch
from medmnist import INFO

from medmnist_core.models import MODELS, build

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
OUT = REPORT  # where tables/ and figures/ go; set in __main__
FLAGS = [f for f in INFO if (ROOT / "projects" / f).is_dir()]  # medmnist order: 12 2D, then 6 3D
NAME = {"resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0",
        "vit": "ViT", "unet": "U-Net (ours)"}
COLOR = {"resnet18": "#257de0", "efficientnet_b0": "#00b894", "vit": "#f2a600",
         "unet": "#ee7fac"}  # validated categorical slots 1, 3-5 (dataviz validate_palette.js, light)
MARKER = {"resnet18": "o", "efficientnet_b0": "D", "vit": "^", "unet": "v"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODALITY = {"pathmnist": "Colon pathology", "chestmnist": "Chest X-ray", "dermamnist": "Dermatoscope",
            "octmnist": "Retinal OCT", "pneumoniamnist": "Chest X-ray", "retinamnist": "Fundus camera",
            "breastmnist": "Breast ultrasound", "bloodmnist": "Blood cell microscope",
            "tissuemnist": "Kidney cortex microscope", "organamnist": "Abdominal CT (axial)",
            "organcmnist": "Abdominal CT (coronal)", "organsmnist": "Abdominal CT (sagittal)",
            "organmnist3d": "Abdominal CT", "nodulemnist3d": "Chest CT", "adrenalmnist3d": "Shape (abdominal CT)",
            "fracturemnist3d": "Chest CT", "vesselmnist3d": "Shape (brain MRA)", "synapsemnist3d": "Electron microscope"}
TASK = {"multi-class": "multi-class", "binary-class": "binary", "multi-label, binary-class": "multi-label",
        "ordinal-regression": "ordinal"}


def is3d(flag):
    return flag.endswith("3d")


def cls(flag):
    return INFO[flag]["python_class"]


def epochs(flag):
    return int(re.search(r"EPOCHS = (\d+)", (ROOT / "projects" / flag / "train.py").read_text()).group(1))


def pm(mean, sd, bold=False, tex=True):
    m = f"{mean:.3f}"
    if bold:
        m = rf"\textbf{{{m}}}" if tex else f"**{m}**"
    if pd.isna(sd):
        return m
    return rf"{m}\,{{\scriptsize$\pm${sd:.3f}}}" if tex else f"{m} ± {sd:.3f}"


def collect(seeds):
    runs = [json.loads(p.read_text()) for p in sorted(ROOT.glob("projects/*/results/*/metrics.json"))]
    df = pd.DataFrame(runs)
    df.to_csv(ROOT / "results.csv", index=False)  # every run, whatever the seed
    df = df[df.seed.isin(seeds)]
    agg = df.groupby(["dataset", "model"]).agg(
        auc=("test_auc", "mean"), auc_sd=("test_auc", "std"), acc=("test_acc", "mean"), acc_sd=("test_acc", "std"),
        seeds=("seed", "count"), params=("params", "first"), time=("train_time_s", "mean"),
        best_epoch=("best_epoch", "mean")).reset_index()
    agg["rank"] = agg.groupby("dataset")["auc"].rank(ascending=False, method="average")
    return df, agg


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- LaTeX tables
def metric_table(agg, metric):
    head = "Dataset & " + " & ".join(NAME[m] for m in MODELS) + r" \\"
    out = [r"\begin{tabular}{l" + "c" * len(MODELS) + "}", r"\toprule", head, r"\midrule"]
    for i, flag in enumerate(FLAGS):
        if i and is3d(flag) != is3d(FLAGS[i - 1]):
            out.append(r"\midrule")
        row = agg[agg.dataset == flag].set_index("model")
        best = row[metric].round(3).max() if len(row) else None
        cells = [pm(row.at[m, metric], row.at[m, metric + "_sd"], round(row.at[m, metric], 3) == best)
                 if m in row.index else "--" for m in MODELS]
        out.append(f"{cls(flag)} & " + " & ".join(cells) + r" \\")
    out.append(r"\midrule")
    for label, sel in (("Mean (2D)", ~agg.dataset.map(is3d)), ("Mean (3D)", agg.dataset.map(is3d)), ("Avg.\\ rank (AUC)", None)):
        sub = agg if sel is None else agg[sel]
        col = "rank" if sel is None else metric
        vals = sub.groupby("model")[col].mean()
        best = vals.round(3).min() if sel is None else vals.round(3).max()
        cells = [(rf"\textbf{{{vals[m]:.{2 if sel is None else 3}f}}}" if round(vals[m], 3) == best
                  else f"{vals[m]:.{2 if sel is None else 3}f}") if m in vals else "--" for m in MODELS]
        out.append(f"{label} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def dataset_table():
    out = [r"\begin{tabular}{llllrrrr}", r"\toprule",
           r"Dataset & Modality & Task & Classes & Train & Val & Test & Epochs \\", r"\midrule"]
    for i, flag in enumerate(FLAGS):
        if i and is3d(flag) != is3d(FLAGS[i - 1]):
            out.append(r"\midrule")
        inf, n = INFO[flag], INFO[flag]["n_samples"]
        out.append(f"{cls(flag)} & {MODALITY[flag]} & {TASK[inf['task']]} & {len(inf['label'])} & "
                   f"{n['train']:,} & {n['val']:,} & {n['test']:,} & {epochs(flag)}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out).replace(",", "{,}") + "\n"


def count(m):
    return sum(p.numel() for p in m.parameters())


def model_table():
    stem = {"resnet18": r"$3\times3$ stride-1 conv, no max-pool",
            "efficientnet_b0": "stride-1 stem conv", "vit": r"$4\times4$ patches (49 / 343 tokens)",
            "unet": "--"}
    out = [r"\begin{tabular}{llrr}", r"\toprule", r"Model & 28\,px adaptation & Params 2D & Params 3D \\", r"\midrule"]
    for m in MODELS:
        p2, p3 = (count(build(m, sd, 1, 2)) / 1e6 for sd in (2, 3))
        out.append(f"{NAME[m]} & {stem[m]} & {p2:.2f}\\,M & {p3:.2f}\\,M" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def unet_table():
    ops = ["ResidualUnit, stride 1", "ResidualUnit, stride 2", "ResidualUnit, stride 2",
           "ResidualUnit, stride 2 (bottleneck)"] + ["upsample, concat skip, ResidualUnit"] * 3
    rows = {}
    for sd in (2, 3):
        m = build("unet", sd, 1, 2).eval()
        blocks = list(m.enc) + list(m.dec)
        shapes = []
        hooks = [b.register_forward_hook(lambda mod, i, o: shapes.append(tuple(o.shape[1:]))) for b in blocks]
        with torch.no_grad():
            m(torch.zeros(1, 1, *[28] * sd))
        for h in hooks:
            h.remove()
        rows[sd] = [(s, count(b)) for s, b in zip(shapes, blocks)] + [((2,), count(m.head))]

    def size(s):
        return rf"${s[0]}\times{s[1]}^{{{len(s) - 1}}}$" if len(s) > 1 else f"{s[0]}"

    names = ["enc$_0$", "enc$_1$", "enc$_2$", "enc$_3$", "dec$_2$", "dec$_1$", "dec$_0$", "head"]
    out = [r"\begin{tabular}{llllrr}", r"\toprule",
           r"Block & Operation & Output 2D & Output 3D & Params 2D & Params 3D \\", r"\midrule"]
    for i, name in enumerate(names):
        op = ops[i] if i < len(ops) else "global average pool, linear"
        (s2, p2), (s3, p3) = rows[2][i], rows[3][i]
        out.append(f"{name} & {op} & {size(s2)} & {size(s3)} & {p2:,} & {p3:,}".replace(",", "{,}") + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def paper_table(agg):
    pb = pd.read_csv(REPORT / "paper_baselines.csv").set_index("dataset")
    ours = agg[agg.model == "resnet18"].set_index("dataset")
    out = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
           r" & \multicolumn{3}{c}{AUC} & \multicolumn{3}{c}{ACC} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
           r"Dataset & Paper & Ours & $\Delta$ & Paper & Ours & $\Delta$ \\", r"\midrule"]
    for i, flag in enumerate(FLAGS):
        if flag not in ours.index:
            continue
        if i and is3d(flag) != is3d(FLAGS[i - 1]):
            out.append(r"\midrule")
        p, o = pb.loc[flag], ours.loc[flag]
        # round, then + 0 turns -0.0 into 0.0 so a zero difference prints as +0.000
        out.append(f"{cls(flag)} & {p.auc:.3f} & {o.auc:.3f} & {round(o.auc - p.auc, 3) + 0:+.3f} & "
                   f"{p.acc:.3f} & {o.acc:.3f} & {round(o.acc - p.acc, 3) + 0:+.3f}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- figures
def style():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})


def legend(fig, models, y=1.0):
    handles = [plt.Line2D([], [], color=COLOR[m], marker=MARKER[m], lw=1.6, ms=5, label=NAME[m]) for m in models]
    fig.legend(handles=handles, loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, y))


def fig_rank(agg):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.2), sharex=True)
    for ax, dim in zip(axes, ("2D", "3D")):
        r = agg[agg.dataset.map(is3d) == (dim == "3D")].groupby("model")["rank"].mean().sort_values(ascending=False)
        ax.barh([NAME[m] for m in r.index], r.values, color="#257de0", height=0.55)
        for y, v in enumerate(r.values):
            ax.text(v + 0.05, y, f"{v:.2f}", va="center", color=INK)
        n = agg[agg.dataset.map(is3d) == (dim == "3D")].dataset.nunique()
        ax.set_title(f"{dim} datasets (n = {n})", loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, len(MODELS) + 0.5)
    axes[0].set_xlabel("average rank by test AUC (1 = best)")
    axes[1].set_xlabel("average rank by test AUC (1 = best)")
    fig.tight_layout()
    fig.savefig(OUT / "figures/rank.pdf")
    plt.close(fig)


def fig_params(agg):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    for ax, dim in zip(axes, ("2D", "3D")):
        sub = agg[agg.dataset.map(is3d) == (dim == "3D")].groupby("model").agg(auc=("auc", "mean"),
                                                                               params=("params", "median"))
        close = sub.auc.reindex(["efficientnet_b0", "unet"])  # these two sit close in 3D: label the upper one above
        for m, r in sub.iterrows():
            ax.scatter(r.params / 1e6, r.auc, s=40, color=COLOR[m], marker=MARKER[m], edgecolor="white",
                       linewidth=1.5, zorder=3)
            dy = (4 if r.auc == close.max() else -10) if m in close.index else -3
            ax.annotate(NAME[m], (r.params / 1e6, r.auc), xytext=(6, dy), textcoords="offset points", color=INK)
        ax.set_xscale("log")
        ax.set_xticks([2, 3, 5, 10, 20, 30])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"{dim}: mean test AUC vs. size", loc="left", fontsize=9)
        ax.set_xlabel("parameters (millions, log scale)")
        ax.margins(x=0.35, y=0.25)
    axes[0].set_ylabel("mean test AUC")
    legend(fig, [m for m in MODELS if m in set(agg.model)], y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "figures/params_auc.pdf")
    plt.close(fig)


def fig_curves(seeds):
    curves = []
    for p in ROOT.glob("projects/*/results/*/curves.csv"):
        model, seed = p.parent.name.rsplit("_seed", 1)
        if int(seed) in seeds:
            curves.append(pd.read_csv(p).assign(dataset=p.parents[2].name, model=model, seed=int(seed)))
    c = pd.concat(curves).groupby(["dataset", "model", "epoch"])["val_auc"].mean().reset_index()
    fig, axes = plt.subplots(6, 3, figsize=(6.8, 9.6))
    for ax, flag in zip(axes.flat, FLAGS):
        sub = c[c.dataset == flag]
        for m in MODELS:
            s = sub[sub.model == m]
            ax.plot(s.epoch, s.val_auc, color=COLOR[m], lw=1.1)
        lo = sub.val_auc.quantile(0.05) if len(sub) else 0.5
        ax.set_ylim(max(0.0, lo - 0.02), 1.0 if sub.val_auc.max() > 0.98 else sub.val_auc.max() + 0.02)
        ax.set_title(cls(flag), loc="left", fontsize=8)
        ax.tick_params(labelsize=6.5)
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("val AUC")
    legend(fig, MODELS, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT / "figures/curves.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- READMEs
def project_readme(flag, agg):
    inf, n = INFO[flag], INFO[flag]["n_samples"]
    shape = "28×28×28" if is3d(flag) else "28×28"
    row = agg[agg.dataset == flag].set_index("model")
    lines = [f"# {cls(flag)}", "", inf["description"], "",
             "| | |", "|---|---|",
             f"| Modality | {MODALITY[flag]} |",
             f"| Task | {inf['task']} ({len(inf['label'])} classes) |",
             f"| Input | {shape}, {inf['n_channels']} channel{'s' * (inf['n_channels'] > 1)} |",
             f"| Train / val / test | {n['train']:,} / {n['val']:,} / {n['test']:,} |",
             f"| Epochs | {epochs(flag)} |",
             f"| License | {inf['license']} |", ""]
    if len(row):
        best = row.auc.round(3).max()
        lines += ["## Results (test set, seed 0)", "",
                  "| Model | AUC | ACC | Params | Train time / run | Best epoch |", "|---|---|---|---|---|---|"]
        for m in MODELS:
            if m in row.index:
                r = row.loc[m]
                lines.append(f"| {NAME[m]} | {pm(r.auc, r.auc_sd, round(r.auc, 3) == best, tex=False)} | "
                             f"{pm(r.acc, r.acc_sd, tex=False)} | {r.params / 1e6:.2f} M | {r.time / 60:.1f} min | "
                             f"{r.best_epoch:.0f} |")
    else:
        lines += ["## Results", "", "Not run yet."]
    lines += ["", "## Run", "", "From the repo root:", "", "```bash",
              f"uv run python projects/{flag}/train.py                # all {len(MODELS)} models, seed 0",
              f"uv run python projects/{flag}/train.py --models vit", "```", "",
              "Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and "
              "validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in "
              "[`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the "
              "[report](../../report/report.pdf).", ""]
    write(ROOT / "projects" / flag / "README.md", "\n".join(lines))


def root_results(agg):
    lines = ["| Dataset | " + " | ".join(NAME[m] for m in MODELS) + " |", "|---" * (len(MODELS) + 1) + "|"]
    for flag in FLAGS:
        row = agg[agg.dataset == flag].set_index("model")
        best = row.auc.round(3).max() if len(row) else None
        cells = [(f"**{row.at[m, 'auc']:.3f}**" if round(row.at[m, "auc"], 3) == best else f"{row.at[m, 'auc']:.3f}")
                 if m in row.index else "–" for m in MODELS]
        lines.append(f"| [{cls(flag)}](projects/{flag}) | " + " | ".join(cells) + " |")
    text = ("Test AUC, seed 0 (best per dataset in bold; ACC in each project's README and the report).\n\n"
            + "\n".join(lines))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    new = re.sub(r"(<!-- results:start -->\n).*?(\n<!-- results:end -->)", lambda m: m.group(1) + text + m.group(2),
                 readme, flags=re.S)
    assert new != readme or text in readme, "README.md lacks the results markers"
    write(ROOT / "README.md", new)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    seeds = sorted(set(ap.parse_args().seeds))
    if seeds != [0]:
        OUT = REPORT / ("seeds" + "".join(map(str, seeds)))
    style()
    df, agg = collect(seeds)
    print(f"{len(df)} runs over {df.dataset.nunique()} datasets, seeds {seeds} -> {OUT.relative_to(ROOT)}")
    missing = (agg.seeds < len(seeds)).sum() + len(FLAGS) * len(MODELS) - len(agg)
    if missing:
        print(f"warning: {missing} of {len(FLAGS) * len(MODELS)} dataset/model pairs lack some of seeds {seeds}")
    write(OUT / "tables/datasets.tex", dataset_table())
    write(OUT / "tables/models.tex", model_table())
    write(OUT / "tables/unet.tex", unet_table())
    write(OUT / "tables/auc.tex", metric_table(agg, "auc"))
    write(OUT / "tables/acc.tex", metric_table(agg, "acc"))
    write(OUT / "tables/paper.tex", paper_table(agg))
    (OUT / "figures").mkdir(exist_ok=True)
    fig_rank(agg)
    fig_params(agg)
    fig_curves(seeds)
    if seeds == [0]:  # READMEs quote the seed-0 report
        for flag in FLAGS:
            project_readme(flag, agg)
        root_results(agg)
