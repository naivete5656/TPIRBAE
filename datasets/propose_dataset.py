from PIL import Image
import numpy as np
import anndata as ad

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


class SCVIGuidedDataset(torch.utils.data.Dataset):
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
        patches = np.load(f"{proc_dir}/patches.npy")

        split_dict = np.load(f"{proc_dir}/split/{fold}.npy", allow_pickle=True).item()
        split_wsi = split_dict[split]

        if "scanvi" in kwargs:
            dataset = ad.read_h5ad(f"{proc_dir}/scanvi/{fold}/latent.h5ad")
        else:
            dataset = ad.read_h5ad(f"{proc_dir}/scvi/{fold}/latent.h5ad")

        patches = patches[dataset.obs["wsi"].isin(split_wsi)]
        dataset = dataset[dataset.obs["wsi"].isin(split_wsi)]

        self.patches = patches
        self.img_labels = dataset.obs["annot_label"]
        self.img_poses = dataset.obsm["spatial"]
        if "scanvi" in kwargs:
            self.gene_labels = dataset.obsm["scanvi_logits"]
        else:
            self.gene_labels = dataset.obs["leiden"]

        self.genes = dataset.obsm["X_scVI"]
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

        try:
            gene_label = int(self.gene_labels[index])
        except:
            gene_label = torch.Tensor(self.gene_labels[index])

        exp = torch.Tensor(self.genes[index])
        name = self.names[index]
        name += f"+{self.data}"
        return wsi, exp, pos, digit_label, gene_label, name


if __name__ == "__main__":
    from torchvision import transforms

    dataset_dict = {
        "data_dir": "data",
        "type": "her2st",
        "proc_dir": "data/processed_v2",
        "radius": 224,
        "scanvi": True,
    }
    dataset = SCVIGuidedDataset("train", fold=0, **dataset_dict)
    # for data in dataset:
    # print(data)
    from torch.utils.data import DataLoader

    train_loader = DataLoader(
        dataset,
        batch_size=1024,
        collate_fn=TransGuidecollate_fn,
        num_workers=0,
        pin_memory=True,
        shuffle=True,
    )
    for wsi, exp, pos, digit_label, gene_label, name in train_loader:
        print(wsi.shape)
