"""
# This function is adapted from https://github.com/NEXGEM/TRIPLEX
"""

from pathlib import Path

from PIL import Image
import pandas as pd
import numpy as np

import scprep as scp
import anndata as ad
import scanpy as sc
import squidpy as sq
from sklearn.model_selection import KFold

import matplotlib.pyplot as plt

plt.close()

Image.MAX_IMAGE_PIXELS = None


def smooth_exp(cnt: pd.DataFrame):
    """Apply smoothing to gene expression data in Pandas DataFrame.
    Take average gene expression of the nearest 9 spots.

    Args:
        cnt (pd.DataFrame): count data

    Returns:
        pd.DataFrame: smoothed expression in DataFrame.
    """

    ids = cnt.index
    delta = np.array(
        [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1], [0, 0]]
    )

    cnt_smooth = np.zeros_like(cnt).astype("float")

    for i in range(len(cnt)):
        spot = cnt.iloc[i, :]

        # print(f"Smoothing {spot.name}")
        center = np.array(spot.name.split("x")).astype("int")
        neighbors = center - delta
        neighbors = (
            pd.DataFrame(neighbors).astype("str").apply(lambda x: "x".join(x), 1)
        )

        cnt_smooth[i, :] = cnt[ids.isin(neighbors)].mean(0)

    cnt_smooth = pd.DataFrame(cnt_smooth)
    cnt_smooth.columns = cnt.columns
    cnt_smooth.index = cnt.index

    return cnt_smooth


def add_annot_label(data_dir, adata, wsi):
    adata.obs["annot_label"] = None
    if wsi in ["A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1"]:
        pos_id = []
        for p in adata.obsm["omics_pos"]:
            pos_id.append(f"{p[0]}x{p[1]}")

        annot_df = pd.read_csv(
            f"{data_dir}/lbl/{wsi}_labeled_coordinates.tsv",
            delimiter="\t",
        )
        annot_pos = annot_df[["y", "x"]].values
        annot_pos = np.round(annot_pos).astype(np.int16)
        # annot_pos = annot_pos - annot_pos.min(0)

        for pos, label in zip(annot_pos, annot_df.label.values):
            try:
                index = pos_id.index(f"{pos[0]}x{pos[1]}")
                adata.obs["annot_label"][index] = label
            except:
                print(f"skip {pos[0]}x{pos[1]}")

        adata.obs["annot_label"] = adata.obs["annot_label"]
        adata.obs["annot_label"][adata.obs["annot_label"] == "undetermined"] = None

    return adata


def load_dataset(data_dir, org=False):
    data_dir = Path(f"{data_dir}")

    img_paths = sorted(data_dir.glob("ST-imgs/**/*.jpg"))
    cnt_paths = sorted(data_dir.glob("ST-cnts/*.tsv"))
    pos_paths = sorted(data_dir.glob("ST-spotfiles/*.tsv"))

    adata_list = []
    names = []
    for img_path, cnt_path, pos_path in zip(img_paths, cnt_paths, pos_paths):
        if "A" in pos_path.name.split("_selection.tsv")[0]:
            continue
        # img = Image.open(img_path)
        if org:
            cnt = pd.read_csv(cnt_path, delimiter="\t", index_col=0)
        else:
            cnt = pd.read_parquet(cnt_path)

        pos = pd.read_csv(pos_path, sep="\t")

        names.append(pos_path.name.split("_selection.tsv")[0])

        x = pos["x"].values
        y = pos["y"].values
        x = np.around(x).astype(int)
        y = np.around(y).astype(int)
        id = []
        for i in range(len(x)):
            id.append(str(x[i]) + "x" + str(y[i]))
        pos["id"] = id

        meta = cnt.join(pos.set_index("id"), how="inner")

        meta = meta.sort_values(["y", "x"])

        img_pos = (meta[["pixel_x", "pixel_y"]].values).astype(int)
        omics_pos = meta[["y", "x"]].values

        exp = meta[cnt.columns]

        adata = ad.AnnData(exp, obsm={"spatial": img_pos, "omics_pos": omics_pos})
        adata.layers["counts"] = adata.X

        adata.X = scp.transform.log(adata.X)

        exp = smooth_exp(exp)
        adata.layers["smooth"] = exp.values

        wsi = pos_path.stem.split("_selection")[0]
        patient = img_path.parent.parent.stem

        adata.obs["wsi"] = wsi
        adata.obs["patient"] = patient

        add_annot_label(f"{data_dir}/ST-pat", adata, wsi)

        adata_list.append(adata)
    return adata_list, names


def split_data(names):

    patients = ["B", "C", "D", "E", "F", "G", "H"]
    name2fold = np.array([return_fold(patients, name) for name in names])
    return name2fold


def return_fold(patients, name):
    for idx, pat in enumerate(patients):
        if pat in name:
            return idx


# wsi, pos, cluster
def remove_sample(wsi, pos, impos, cluster):
    pos_cluster = cluster[["x", "y"]].values
    pos_cluster = pos_cluster - pos_cluster.min(0)
    pos_ind_list_cls = []
    for x, y in pos_cluster:
        pos_ind_list_cls.append(f"{x}x{y}")

    pos_ind_list = []
    for p in pos:
        pos_ind_list.append(f"{p[1]}x{p[0]}")

    new_pos, new_wsi, new_impos = [], [], []
    for pos_idx in pos_ind_list_cls:
        cor_idx = pos_ind_list.index(pos_idx)
        new_pos.append(pos[cor_idx])
        new_impos.append(impos[cor_idx])
        new_wsi.append(wsi[cor_idx])
    return np.stack(new_wsi), np.stack(new_pos), np.stack(new_impos)


def load_data(cnt, pos, gene_list, wsi, patient):

    x = pos["x"].values
    y = pos["y"].values
    x = np.around(x).astype(int)
    y = np.around(y).astype(int)
    id = []
    for i in range(len(x)):
        id.append(str(x[i]) + "x" + str(y[i]))
    pos["id"] = id

    meta = cnt.join(pos.set_index("id"), how="inner")

    meta = meta.sort_values(["y", "x"])

    img_pos = (meta[["pixel_x", "pixel_y"]].values).astype(int)
    omics_pos = meta[["y", "x"]].values

    exp = meta[gene_list]

    adata = ad.AnnData(exp, obsm={"spatial": img_pos, "omics_pos": omics_pos})
    adata.layers["counts"] = adata.X

    adata.X = scp.transform.log(adata.X)

    exp = smooth_exp(exp)
    adata.layers["smooth"] = exp.values

    adata.obs["wsi"] = wsi
    adata.obs["patient"] = patient

    return adata
