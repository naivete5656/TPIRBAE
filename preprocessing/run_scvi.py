from pathlib import Path

import numpy as np
import scanpy as sc
import anndata as ad

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import scvi


def visualize_latent(adata, save_dir, split_flag=True):
    sc.pp.neighbors(adata, use_rep="X_scVI")
    sc.tl.leiden(adata)
    sc.tl.umap(adata)

    color_pallet = [
        [137, 223, 222],  # light blue
        [50, 203, 50],
        [242, 135, 56],  # orange
        [60, 75, 198],  # blue
        [230, 230, 20],  # yellow
        [220, 31, 46],  # red
    ]
    color_pallet = np.array(color_pallet) / 255

    axes = sc.pl.umap(adata, color="patient", size=30, show=False)
    axes.set_xticks([]), axes.set_yticks([]), axes.set_xlabel(""), axes.set_ylabel("")
    axes.get_legend().remove(), axes.title.set_visible(False)
    plt.savefig(f"{save_dir}/fold_plot.png", bbox_inches="tight"), plt.close()

    hex_colors = [mcolors.rgb2hex(color) for color in color_pallet]
    axes = sc.pl.umap(
        adata, color="annot_label", size=30, palette=hex_colors, show=False
    )
    axes.set_xticks([]), axes.set_yticks([]), axes.set_xlabel(""), axes.set_ylabel("")
    axes.get_legend().remove(), axes.title.set_visible(False)
    plt.savefig(f"{save_dir}/annot_plot.png", bbox_inches="tight"), plt.close()

    axes = sc.pl.umap(adata, color="leiden", size=30, show=False)
    axes.set_xticks([]), axes.set_yticks([]), axes.set_xlabel(""), axes.set_ylabel("")
    axes.get_legend().remove(), axes.title.set_visible(False)
    plt.savefig(f"{save_dir}/leiden.png", bbox_inches="tight"), plt.close()

    if split_flag:
        axes = sc.pl.umap(adata, color="split", size=30, show=False)
        axes.set_xticks([]), axes.set_yticks([]), axes.set_xlabel(""), axes.set_ylabel(
            ""
        )
        axes.get_legend().remove(), axes.title.set_visible(False)
        plt.savefig(f"{save_dir}/split.png", bbox_inches="tight"), plt.close()


def return_fold(patients, name):
    for idx, pat in enumerate(patients):
        if pat in name:
            return idx


if __name__ == "__main__":
    save_path = Path(f"data/processed/her2st/scvi")
    save_path.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(f"{save_path.parent}/adata.h5ad")

    names = adata.obs["patient"].values
    patients = ["B", "C", "D", "E", "F", "G", "H"]

    name2fold = np.array(
        [return_fold(patients, name) for name in adata.obs["patient"].values]
    )

    # sc.pp.normalize_total(adata)
    # sc.pp.log1p(adata)
    # Logarithmize the data
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=2048,
        subset=True,
        layer="counts",
        flavor="seurat_v3",
        batch_key="patient",
    )

    scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key="patient")

    model = scvi.model.SCVI(adata)
    model.train()
    model.save(f"{save_path}", overwrite=True)
    adata.obsm["X_scVI"] = model.get_latent_representation(adata)
    visualize_latent(adata, f"{save_path}", split_flag=False)
    adata.write(f"{save_path}/latent.h5ad")

    patients = ["B", "C", "D", "E", "F", "G", "H"]
    names = adata.obs["patient"].values
    name2fold = np.array(
        [return_fold(patients, name) for name in adata.obs["patient"].values]
    )

    for fold in range(max(name2fold) + 1):
        train_adata = adata[name2fold != fold]
        test_adata = adata[name2fold == fold]

        train_adata.X = train_adata.layers["counts"]
        train_adata = sc.pp.filter_cells(train_adata, min_counts=50, copy=True)

        scvi.model.SCVI.setup_anndata(train_adata, layer="counts", batch_key="patient")
        model = scvi.model.SCVI(train_adata)
        model.train()
        model.save(f"{save_path}/{fold}", overwrite=True)

        adata.obsm["X_scVI"] = model.get_latent_representation(adata)
        adata.obs["split"] = ["train" if nf != fold else "test" for nf in name2fold]

        visualize_latent(adata, f"{save_path}/{fold}")

        adata.write(f"{save_path}/{fold}/latent.h5ad")
