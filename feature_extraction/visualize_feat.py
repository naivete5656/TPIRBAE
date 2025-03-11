from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import anndata as ad
import scanpy as sc
import pandas as pd
import squidpy as sq

import torch

import pandas as pd
import io

import _init_paths
from preprocessing.utils import split_data, remove_sample

color_pallet = [
    [137, 223, 222],  # light blue
    [50, 203, 50],
    [242, 135, 56],  # orange
    [60, 75, 198],  # blue
    [230, 230, 20],  # yellow
    [220, 31, 46],  # red
]
color_pallet = np.array(color_pallet) / 255


def load_dataset(args, feat_path):
    adata_org = ad.read_h5ad(f"{args.proc_dir}/adata.h5ad")

    wsi_paths = sorted(Path(feat_path).glob("*.pt"))

    names = []
    for wsi_path in wsi_paths:
        names.append(wsi_path.stem)

    name2fold = split_data(names)

    adata_list = []
    for wsi_path, fold_id, name in zip(wsi_paths, name2fold, names):
        wsi = torch.load(wsi_path).cpu().numpy()
        adata_wsi = adata_org[adata_org.obs["wsi"] == name]

        adata = ad.AnnData(
            wsi,
            obsm={
                "omics_pos": adata_wsi.obsm["omics_pos"],
                "spatial": adata_wsi.obsm["spatial"],
            },
            obs={
                "fold": str(fold_id),
                "patient": name[0],
                "wsi": name,
                "annot_label": adata_wsi.obs["annot_label"].values,
            },
        )
        adata_list.append(adata)
    adata = ad.concat(adata_list, join="outer")
    return adata


def visualize_adata(adata, save_path, fold=""):
    sc.set_figure_params(figsize=(5, 5))

    sc.pp.neighbors(adata, n_pcs=0)
    sc.tl.umap(adata)
    axes = sc.pl.umap(adata, color="fold", show=False)
    axes.set_xticks([]), axes.set_yticks([]), axes.set_xlabel(""), axes.set_ylabel("")
    axes.get_legend().remove(), axes.title.set_visible(False)
    plt.savefig(f"{save_path}/fold_plot{fold}.png", bbox_inches="tight"), plt.close()

    hex_colors = [mcolors.rgb2hex(color) for color in color_pallet]
    axes = sc.pl.umap(
        adata, color="annot_label", size=30, palette=hex_colors, show=False
    )
    axes.set_xticks([]), axes.set_yticks([]), axes.set_xlabel(""), axes.set_ylabel("")
    axes.get_legend().remove(), axes.title.set_visible(False)
    plt.savefig(f"{save_path}/annot_plot{fold}.png", bbox_inches="tight"), plt.close()

    # annot = np.array(Image.open(f"{save_path}/annot_plot{fold}.png"))
    # fold = np.array(Image.open(f"{save_path}/fold_plot{fold}.png"))

    # baseline = np.vstack([annot, fold])
