from PIL import Image
import scprep as scp
import numpy as np
import anndata as ad
import scanpy as sc

import torch
from torchvision import transforms


Label2digit = {
    "invasive cancer": 0,
    "connective tissue": 1,
    "immune infiltrate": 2,
    "breast glands": 3,
    "cancer in situ": 4,
    "adipose tissue": 5,
    np.nan: 99,
}


class TransGuideDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        split: str,
        mode: str = "test",
        fold: int = 0,
        **kwargs,
    ):
        super().__init__()
        self.data = kwargs["type"]

        proc_dir = f"{kwargs['proc_dir']}/{self.data}"
        dataset = ad.read_h5ad(f"{proc_dir}/adata.h5ad")
        patches = np.load(f"{proc_dir}/patches.npy")

        split_dict = np.load(f"{proc_dir}/split/{fold}.npy", allow_pickle=True).item()
        split_wsi = split_dict[split]

        patches = patches[dataset.obs["wsi"].isin(split_wsi)]
        dataset = dataset[dataset.obs["wsi"].isin(split_wsi)]

        sc.pp.highly_variable_genes(
            dataset,
            n_top_genes=50,
            subset=True,
            layer="counts",
            flavor="seurat_v3",
            batch_key="wsi",
        )

        self.patches = patches
        self.img_labels = dataset.obs["annot_label"]
        self.img_poses = dataset.obsm["spatial"]
        self.genes = scp.transform.log(
            scp.normalize.library_size_normalize(dataset.layers["counts"])
        )
        self.names = dataset.obs["wsi"]

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    224, interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )
        self.mode = mode

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        wsi = self.patches[index]
        wsi = self.transform(Image.fromarray(wsi))

        pos = self.img_poses[index]

        img_label = self.img_labels[index]
        digit_label = Label2digit[img_label]

        exp = torch.Tensor(self.genes[index])
        name = self.names[index]
        name += f"+{self.data}"
        return wsi, exp, pos, digit_label, name
