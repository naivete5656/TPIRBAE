from pathlib import Path
import argparse
import torch

from PIL import Image
import numpy as np
import scprep as scp
import anndata as ad

from utils import load_dataset


def save_pat_data(adata_list, names, save_path):
    for adata, name in zip(adata_list, names):
        omics_pos = adata.obsm["omics_pos"]
        img_pos = adata.obsm["spatial"]
        exps_counts = adata.layers["counts"]
        exps_scale = adata.layers["counts"] / (
            adata.layers["counts"].sum(1)[:, None] + 1e-10
        )

        exps_norm = scp.transform.log(
            scp.normalize.library_size_normalize(adata.layers["counts"])
        )
        annot_label = adata.obs["annot_label"]

        data_torch = {
            "img_pos": torch.tensor(img_pos),
            "omics_pos": torch.tensor(omics_pos),
            "exps": torch.tensor(exps_scale).float(),
            "exps_norm": torch.tensor(exps_norm).float(),
            "exps_counts": torch.tensor(exps_counts).float(),
            "annot_label": annot_label.values,
        }
        torch.save(data_torch, f"{save_path}/{name}.pt")


def make_patches(adata, data_dir):
    patch_list = []
    for wsi_name in adata.obs["wsi"].unique():
        pat = wsi_name[0]
        adata_wsi = adata[adata.obs["wsi"] == wsi_name]

        img_path = list(Path(f"{data_dir}/ST-imgs/{pat}/{wsi_name}").glob("*.jpg"))[0]
        img = Image.open(img_path)

        img_poses = adata_wsi.obsm["spatial"]
        # exps = scp.transform.log(
        #     scp.normalize.library_size_normalize(adata_wsi.layers["counts"])
        # )

        for img_x, img_y in img_poses:
            crop_width, crop_height = 224, 224  # クロップサイズ

            crop_rectangle = (
                int(img_x - crop_width // 2),
                int(img_y - crop_height // 2),
                int(img_x + crop_width // 2),
                int(img_y + crop_height // 2),
            )

            patch_list.append(img.crop(crop_rectangle))

    return np.array(patch_list)


def return_fold(patients, name):
    for idx, pat in enumerate(patients):
        if pat in name:
            return idx


def get_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="raw_dataset/data")
    parser.add_argument("--save_dir", type=str, default="data/processed/her2st")
    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = get_parse()

    save_path = Path(args.save_dir)
    save_path.joinpath("pat_info").mkdir(parents=True, exist_ok=True)
    save_path.joinpath("scvi").mkdir(parents=True, exist_ok=True)
    save_path.joinpath("split").mkdir(parents=True, exist_ok=True)

    # adata_list, names = load_dataset(args.data_dir, org=True)
    # save_pat_data(adata_list, names, f"{save_path}/pat_info")

    # adata = ad.concat(adata_list, join="inner")
    # adata.write(f"{save_path}/adata.h5ad")

    # patch_list = make_patches(adata, args.data_dir)
    # np.save(f"{save_path}/patches.npy", patch_list)

    adata = ad.read_h5ad(f"{save_path}/adata.h5ad")

    patients = ["B", "C", "D", "E", "F", "G", "H"]
    names = adata.obs["patient"].values
    name2fold = np.array(
        [return_fold(patients, name) for name in adata.obs["patient"].values]
    )

    for fold in range(max(name2fold) + 1):
        adata = adata.copy()
        test_samples = list(adata.obs["wsi"][name2fold == fold].unique())
        train_samples = list(adata.obs["wsi"][name2fold != fold].unique())

        np.save(
            f"{save_path}/split/{fold}.npy",
            {"train": train_samples, "test": test_samples},
        )

        adata.obs["split"] = ["train" if nf != fold else "test" for nf in name2fold]
