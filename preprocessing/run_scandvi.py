from pathlib import Path

import numpy as np
import scanpy as sc
import anndata as ad

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import scvi


def scvi_pred(
    adata_org, save_dir, th=50, kl_weight=1, add_label=False, batch_key="wsi"
):
    adata_org.X = adata_org.layers["counts"]
    adata = adata_org.copy()

    if add_label:
        adata.obs["annot_label_digit"] = adata.obs["annot_label"].cat.codes

        scvi.model.SCVI.setup_anndata(
            adata, layer="counts", batch_key=batch_key, labels_key="annot_label_digit"
        )

        scvi_model = scvi.model.SCVI(adata, n_latent=30, n_layers=2)
        scvi_model.train(100)
        model = scvi.model.SCANVI.from_scvi_model(
            scvi_model,
            adata=adata,
            labels_key="annot_label_digit",
            unlabeled_category=-1,
        )
        model.train(25)
    else:
        scvi.model.SCVI.setup_anndata(adata, layer="counts", batch_key=batch_key)

        model = scvi.model.SCVI(adata, n_latent=128)
        model.train(plan_kwargs={"kl_weight": kl_weight})
    model.save(f"{save_dir}", overwrite=True)

    adata.obsm["X_scVI"] = model.get_latent_representation()
    if add_label:
        adata.obs["C_scANVI"] = model.predict(adata)
        adata.obs["C_scANVI"] = adata.obs["C_scANVI"].astype("category")

    sc.pp.neighbors(adata, use_rep="X_scVI")
    sc.tl.leiden(adata)

    adata.layers["X_normalized_scVI"] = model.get_normalized_expression(adata)
    adata.layers["X_normalized_mu"] = model.get_normalized_expression(
        adata, library_size="latent"
    )

    if add_label:
        visualize_latent(adata, f"{save_dir}", split_flag=False, color="C_scANVI")
    else:
        visualize_latent(adata, f"{save_dir}", split_flag=False)


def visualize_latent(adata, save_dir, split_flag=True, color=None):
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

    if color is not None:
        axes = sc.pl.umap(adata, color=color, size=30, show=False)
        axes.set_xticks([]), axes.set_yticks([]), axes.set_xlabel(""), axes.set_ylabel(
            ""
        )
        axes.get_legend().remove(), axes.title.set_visible(False)
        plt.savefig(f"{save_dir}/color.png", bbox_inches="tight"), plt.close()


def return_fold(patients, name):
    for idx, pat in enumerate(patients):
        if pat in name:
            return idx


if __name__ == "__main__":
    save_path = Path(f"data/processed/her2st/scanvi")
    save_path.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(f"{save_path.parent}/adata.h5ad")

    names = adata.obs["patient"].values
    patients = ["B", "C", "D", "E", "F", "G", "H"]

    name2fold = np.array(
        [return_fold(patients, name) for name in adata.obs["patient"].values]
    )

    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=2048,
        subset=True,
        layer="counts",
        flavor="seurat_v3",
        batch_key="patient",
    )

    scvi_pred(adata, save_path, add_label=True, batch_key="patient")

    for fold in range(max(name2fold) + 1):
        adata = adata.copy()
        test_samples = list(np.array(names)[name2fold == fold])
        train_samples = list(np.array(names)[name2fold != fold])
        # np.save(
        #     f"{save_path.parent}/split/{fold}.npy",
        #     {"train": train_samples, "test": test_samples},
        # )

        adata.obs["annot_label_digit"] = adata.obs["annot_label"].cat.codes
        adata.obs["annot_label_digit"][name2fold == fold] = -1

        scvi.model.SCVI.setup_anndata(
            adata,
            layer="counts",
            batch_key="patient",
            labels_key="annot_label_digit",
        )

        scvi_model = scvi.model.SCVI(adata, n_latent=30, n_layers=2)
        scvi_model.train(100)
        model = scvi.model.SCANVI.from_scvi_model(
            scvi_model,
            adata=adata,
            labels_key="annot_label_digit",
            unlabeled_category=-1,
        )
        model.train(25)
        model.save(f"{save_path}/{fold}", overwrite=True)

        adata.obsm["X_scVI"] = model.get_latent_representation(adata)
        adata.obs["pred_label"] = model.predict()
        adata.obsm["scanvi_logits"] = model.predict(soft=True)
        adata.obsm["scanvi_logits"] = adata.obsm["scanvi_logits"][
            [0, 1, 2, 3, 4, 5]
        ].values
        adata.obs["split"] = ["train" if nf != fold else "test" for nf in name2fold]
        visualize_latent(
            adata,
            f"{save_path}/{fold}",
        )
        adata.write(f"{save_path}/{fold}/latent.h5ad")
