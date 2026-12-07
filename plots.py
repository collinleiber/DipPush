import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from clustpy.utils import plot_dip, dip_test_extended
 
import argparse
import glob
import os
import sys
 
import matplotlib
matplotlib.use("Agg")
 
REP_KEYS = ["data", "noise_level", "classifier", "rep_data", "rep_alg"]
CELL_KEYS = ["data", "noise_level", "classifier"]
 
 
def load(results_dir, noise_type):
    paths = sorted(glob.glob(os.path.join(results_dir, f"{noise_type}_noise_*.csv")))
    if not paths:
        sys.exit(f"no {noise_type}_noise_*.csv under {results_dir!r}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    # a requeued Slurm task appends its rows a second time
    before = len(df)
    df = df.drop_duplicates(subset=REP_KEYS, keep="last")
    if len(df) < before:
        print(f"  dropped {before - len(df)} duplicate rows (requeued tasks)")
    print(f"  {len(paths)} files, {len(df)} rows, "
          f"{df.data.nunique()} datasets, {df.classifier.nunique()} classifiers")
    return df
 
 
def cell_means(df, metric):
    """One number per (dataset, classifier, noise level): the mean over reps."""
    g = df.groupby(CELL_KEYS)[metric].agg(["mean", "count"]).reset_index()
    counts = g["count"].value_counts().to_dict()
    print(f"  repetitions per cell: {counts}")
    return g.rename(columns={"mean": metric})[CELL_KEYS + [metric]]
 
 
def split_subset(cells, kind, patterns, highlight):
    """main = everything that is not an ablation; ablation = the ablations
    plus `highlight`, since an ablation plot without its reference is
    meaningless."""
    is_abl = cells.classifier.str.endswith(tuple(patterns))
    if kind == "main":
        sub = cells[~is_abl]
    elif kind == "ablation":
        is_abl = cells.classifier.str.contains("DipPush") & is_abl
        sub = cells[is_abl | (cells.classifier == highlight)]
    else:
        sub = cells
    names = sorted(sub.classifier.unique())
    print(f"  [{kind}] {len(names)} methods: {names}")
    if sub.empty:
        return None
    return sub.copy()
 
 
def rank_table(cells, metric):
    """Rank classifiers within each (dataset, noise level). 1 = best.
 
    Datasets missing a classifier at a given noise level are dropped for that
    noise level -- ranks computed over different method sets are not
    comparable, and silently averaging them is the usual way these plots lie.
    """
    full = set(cells.classifier.unique())
    keep, dropped = [], []
    for (data, eta), grp in cells.groupby(["data", "noise_level"]):
        if set(grp.classifier) == full:
            keep.append(grp)
        else:
            dropped.append((data, eta, sorted(full - set(grp.classifier))))
    if dropped:
        print(f"  WARNING: dropped {len(dropped)} incomplete (dataset, noise) cells")
        for data, eta, missing in dropped[:5]:
            print(f"    {data} eta={eta}: missing {missing[:4]}"
                  f"{' ...' if len(missing) > 4 else ''}")
    if not keep:
        sys.exit("no (dataset, noise level) cell has every classifier")
    cells = pd.concat(keep, ignore_index=True)
    cells["rank"] = cells.groupby(["data", "noise_level"])[metric] \
                         .rank(ascending=False, method="average")
    return cells
 
 
def nemenyi_cd(k, n_datasets, alpha=0.05):
    """Critical difference for the Nemenyi post-hoc test."""
    from scipy.stats import studentized_range
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6.0 * n_datasets))
 
 
def friedman_per_level(cells, metric):
    from scipy.stats import friedmanchisquare
    out = []
    for eta, grp in cells.groupby("noise_level"):
        wide = grp.pivot(index="data", columns="classifier", values=metric).dropna()
        k, n = wide.shape[1], wide.shape[0]
        row = dict(noise_level=eta, n_datasets=n, n_methods=k,
                   cd=nemenyi_cd(k, n) if n > 1 else np.nan)
        if n >= 2:
            try:
                row["friedman_p"] = friedmanchisquare(*wide.values.T).pvalue
            except ValueError:
                row["friedman_p"] = np.nan
        out.append(row)
    return pd.DataFrame(out)
 
 
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
 
 
def style_map(all_names, highlight):
    """Colour/marker per method, keyed by NAME and fixed across every figure.
 
    Assigning styles by plot order would give the same method a different
    colour in each panel -- fatal when several panels share one legend.
    Styles are derived from the sorted set of all methods in the run, so the
    main plot, the ablation plot and a separate symmetric/asymmetric run all
    agree as long as the method set is the same.
    """
    names = sorted(n for n in all_names if n != highlight)
    cmap = plt.get_cmap("tab20")
    style = {highlight: dict(color="black", marker="o", ls="-", lw=2.6, zorder=5)}
    for i, n in enumerate(names):
        style[n] = dict(color=cmap(i % 20), marker=MARKERS[i % len(MARKERS)],
                        ls="-" if i % 2 == 0 else "--", lw=1.1, zorder=2)
    return style
 
 
def legend_order(names, highlight):
    """Highlight first, then alphabetical -- identical in every panel."""
    rest = sorted(n for n in names if n != highlight)
    return ([highlight] if highlight in names else []) + rest
 
 
def plot(ranks, highlight, out_path, noise_type, metric, style, legend="inline"):
    wide = ranks.pivot_table(index="noise_level", columns="classifier",
                             values="rank", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(4.2, 3.2) if legend != "inline" else (7.2, 4.4))
    for clf in legend_order(wide.columns, highlight):
        st = style[clf]
        ax.plot(wide.index, wide[clf], ms=4, label=clf.replace("MLP_", ""), **st)
    ax.invert_yaxis()                                 # rank 1 at the top
    ax.set_xlabel(f"{noise_type} noise rate $\\eta$")
    ax.set_ylabel(f"average rank over datasets ({metric.split('_')[0].upper()})")
    ax.set_xticks(sorted(wide.index))
    ax.grid(alpha=0.3, lw=0.5)
    if legend == "inline":
        ax.set_ylabel(f"average rank over datasets ({metric.split('_')[0].upper()})")
        ax.legend(fontsize=7, ncol=1, loc="center left",
                  bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.replace(".pdf", ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    return wide
 
 
def save_legend(names, highlight, style, out_path, ncol=6):
    """A legend on its own, for one shared caption under a grid of panels."""
    from matplotlib.lines import Line2D
    order = legend_order(names, highlight)
    handles = [Line2D([], [], label=n.replace("MLP_", ""), markersize=4, **style[n]) for n in order]
    nrow = int(np.ceil(len(order) / ncol))
    fig = plt.figure(figsize=(1.9 * ncol, 0.32 * nrow + 0.1))
    fig.legend(handles=handles, loc="center", ncol=ncol, frameon=False,
               fontsize=8, handlelength=2.2, columnspacing=1.2)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.replace(".pdf", ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results")
    p.add_argument("--type", default="symmetric", choices=["symmetric", "asymmetric"])
    p.add_argument("--metric", default="acc_test")
    p.add_argument("--highlight", default="DipPush")
    p.add_argument("--mode", default="both",
                   choices=["main", "ablation", "both", "all"])
    p.add_argument("--ablation-suffixes", default="-KMeans,-non-balanced,-balanced",
                   help="comma-separated name suffixes that mark an ablation")
    p.add_argument("--out", default=None)
    p.add_argument("--legend", default="separate",
                   choices=["inline", "separate", "none"],
                   help="separate: panels carry no legend, one is written alongside")
    p.add_argument("--legend-ncol", type=int, default=6)
    a = p.parse_args()
    patterns = [s_.strip() for s_ in a.ablation_suffixes.split(",") if s_.strip()]

    out = a.out or f"ranks_{a.type}_{a.metric}"

    if os.path.isdir(out):
        out = os.path.join(out, f"ranks_{a.type}_{a.metric}")
 
    print(f"loading {a.type} results from {a.dir!r}")
    df = load(a.dir, a.type)
    if a.metric not in df.columns:
        sys.exit(f"metric {a.metric!r} not in columns: {list(df.columns)}")
    cells = cell_means(df, a.metric)
    # styles come from the FULL method set, so every panel agrees
    style = style_map(cells.classifier.unique(), a.highlight)
 
    kinds = ["main", "ablation"] if a.mode == "both" else [a.mode]
    for kind in kinds:
        sub = split_subset(cells, kind, patterns, a.highlight)
        if sub is None or sub.classifier.nunique() < 2:
            print(f"  [{kind}] fewer than two methods -- skipped")
            continue
        ranks = rank_table(sub, a.metric)          # ranks recomputed per subset
        out_full = f"{out}_{kind}.pdf" 
        wide = plot(ranks, a.highlight, out_full, a.type, a.metric, style, a.legend)
        if a.legend == "separate":
            leg = f"{out_full}_{kind}_legend.pdf"
            save_legend(sorted(sub.classifier.unique()), a.highlight, style,
                        leg, ncol=a.legend_ncol)
            print(f"wrote {leg} (shared legend for this method set)")
        print(f"\n[{kind}] average rank by noise level (1 = best)")
        print(wide.round(2).to_string())
        wide.to_csv(out_full.replace(".pdf", ".csv"))
 
        stats = friedman_per_level(ranks, a.metric)
        print(f"\n[{kind}] Friedman test and Nemenyi critical difference")
        print(stats.round(4).to_string(index=False))
        stats.to_csv(out_full.replace(".pdf", "_stats.csv"), index=False)
        print(f"wrote {out_full}, its .png, .csv and _stats.csv")


def plot_accuracy():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results")
    p.add_argument("--type", default="symmetric", choices=["symmetric", "asymmetric"])
    p.add_argument("--metric", default="acc_test")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="dataset names; default: every dataset found")
    p.add_argument("--highlight", default="DipPush")
    p.add_argument("--ablation-suffixes", default="-KMeans,-non-balanced,-balanced,-single")
    p.add_argument("--errorband", default="std", choices=["none", "std", "sem"])
    p.add_argument("--legend", default="separate",
                   choices=["inline", "separate", "none"])
    p.add_argument("--legend-ncol", type=int, default=6)
    p.add_argument("--outdir", default=".")
    a = p.parse_args()
 
    df = load(a.dir, a.type)
    if a.metric not in df.columns:
        sys.exit(f"metric {a.metric!r} not in columns: {list(df.columns)}")
 
    # styles from the FULL set, so they agree with the rank plots
    style = style_map(df.classifier.unique(), a.highlight)
 
    suffixes = tuple(s.strip() for s in a.ablation_suffixes.split(",") if s.strip())
    keep = ~df.classifier.str.endswith(suffixes)
    print(f"  excluded ablations: {sorted(df.loc[~keep, 'classifier'].unique())}")
    df = df[keep]
    methods = sorted(df.classifier.unique())
    print(f"  plotting {len(methods)} methods: {methods}")
 
    datasets = a.datasets or sorted(df.data.unique())
    missing = [d for d in datasets if d not in set(df.data)]
    if missing:
        sys.exit(f"no rows for {missing}; available: {sorted(df.data.unique())}")
 
    os.makedirs(a.outdir, exist_ok=True)
    for data in datasets:
        sub = df[df.data == data]
        g = sub.groupby(CELL_KEYS)[a.metric].agg(["mean", "std", "count"]).reset_index()
        n_reps = sorted(g["count"].unique())
        print(f"\n[{data}] repetitions per cell: {n_reps}")
 
        inline = a.legend == "inline"
        fig, ax = plt.subplots(figsize=(7.2, 4.4) if inline else (4.2, 3.2))
        for clf in legend_order(methods, a.highlight):
            d = g[g.classifier == clf].sort_values("noise_level")
            if d.empty:
                continue
            st = style[clf]
            ax.plot(d.noise_level, 100 * d["mean"], ms=4, label=clf, **st)
            if a.errorband != "none":
                err = d["std"] / np.sqrt(d["count"]) if a.errorband == "sem" else d["std"]
                ax.fill_between(d.noise_level, 100 * (d["mean"] - err),
                                100 * (d["mean"] + err),
                                color=st["color"], alpha=0.12, lw=0, zorder=1)
        ax.set_xlabel(f"{a.type} noise rate $\\eta$")
        ax.set_ylabel("test accuracy (%)")
        ax.set_xticks(sorted(g.noise_level.unique()))
        ax.grid(alpha=0.3, lw=0.5)
        ax.set_title(data, fontsize=10)
        if inline:
            ax.legend(fontsize=7, loc="center left",
                      bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.tight_layout()
        out = os.path.join(a.outdir, f"acc_{a.type}_{a.metric}_{data}.pdf")
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.replace(".pdf", ".png"), dpi=160, bbox_inches="tight")
        plt.close(fig)
 
        best = g.loc[g.groupby("noise_level")["mean"].idxmax()]
        print(f"  best per noise level: "
              + ", ".join(f"{r.noise_level:.1f}:{r.classifier}({100*r['mean']:.1f})"
                          for _, r in best.iterrows()))
        print(f"  wrote {out}")
 
    if a.legend == "separate":
        leg = os.path.join(a.outdir, f"acc_{a.type}_{a.metric}_legend.pdf")
        save_legend(methods, a.highlight, style, leg, ncol=a.legend_ncol)
        print(f"\nwrote {leg} (shared legend for all panels)")



def dip_plots():
    rng = np.random.RandomState(42)
    for side in ["left", "right"]:
        X1 = rng.normal(0, 1, size = 100)
        X2 = rng.normal(5, 1, size = 300 if side == "right" else 400)
        X3 = rng.normal(10, 1, size = 100)
        X4 = rng.normal(15, 1, size = 400 if side == "right" else 300)
        X5 = rng.normal(20, 1, size = 100)
        X = np.r_[X1, X2, X3, X4, X5]

        X = np.sort(X)

        dip_value, modal_interval, modal_triangle = dip_test_extended(X)

        plot_dip(X, True, modal_interval=modal_interval, modal_triangle=modal_triangle, show_plot=False, show_legend=False)
        plt.setp(plt.gcf().get_axes(), xticks=[], yticks=[])
        plt.savefig(f"dip_interval_{side}.pdf", bbox_inches='tight')
        plt.show()


def plot_wine_result():
    from clustpy.data import load_wine
    from sklearn.preprocessing import StandardScaler
    from dip_push import DipPush
    from experiments import _add_symmetric_noise

    X, L = load_wine(return_X_y=True)
    n_classes = len(np.unique(L))
    
    sk = StandardScaler()
    X = sk.fit_transform(X)

    random_state = np.random.RandomState(42)

    for noise_level in [0.0, 0.4]:
        L_noisy = _add_symmetric_noise(L, noise_level, n_classes, random_state)
        dp = DipPush(hidden_layer_size=100, batch_size=64, iterations=1000, balanced_classes=True, random_state=42)
        dp.fit(X, L_noisy)

        X_trans = dp.transform(X)

        fig, axes = plt.subplots(n_classes, 1)
        a = ["red", "blue", "green"]
        for dim in range(n_classes):
            X_1d = X_trans[:, dim]
            for i in range(n_classes):
                axes[dim].scatter(X_1d[L_noisy==i], np.zeros(X_1d[L_noisy==i].shape[0]) + 0.1 * L[L_noisy==i], c=a[i % len(a)], s=5)
            axes[dim].plot([dp.activity_threshold_, dp.activity_threshold_], [0, 0.1 * n_classes], c="black")
            axes[dim].set_yticks([])
            axes[dim].set_xticks([])
        plt.savefig(f"example_wine{noise_level}.pdf", bbox_inches='tight')
        plt.show()

if  __name__ == "__main__":
    plot_accuracy()