from pathlib import Path

import anndata as ad
import numpy as np
from PIL import Image
from torchvision import transforms

import matplotlib.pyplot as plt

import torch


class PatchGeneration(torch.utils.data.Dataset):
    def __init__(self, transform, args):
        super().__init__()
        adata = ad.read_h5ad(f"{args.proc_dir}/adata.h5ad")
        patches = np.load(f"{args.proc_dir}/patches.npy")

        self.wsi_list = []
        self.pos_list = []
        self.names = []
        for wsi_name in adata.obs["wsi"].unique():
            adata_wsi = adata[adata.obs["wsi"] == wsi_name]
            coords = adata_wsi.obsm["spatial"]
            patch_list = patches[adata.obs["wsi"] == wsi_name]

            self.pos_list.append(coords)
            self.wsi_list.append(patch_list)
            self.names.append(wsi_name)

        self.transform = transform

    def __len__(self):
        return len(self.wsi_list)

    def __getitem__(self, index):
        wsi = self.wsi_list[index]

        patch_tensor = []
        for patch in wsi:
            patch_tensor.append(self.transform(Image.fromarray(patch)))
        img_poses = self.pos_list[index]

        return img_poses, torch.stack(patch_tensor), self.names[index]


if __name__ == "__main__":
    plt.imshow(cropped_img), plt.savefig("test.png")
    print(pos_path, img_path)
    # pass

    # name = pos_path.stem
    # img_path = sorted(
    #     Path(f"/home/kazuya/img2gene/data/her2st/ST-imgs/{name[0}/{name}")
    # )
    # print(pos)
