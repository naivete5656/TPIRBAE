from pathlib import Path
import os

import numpy as np
import torch
from torchvision import transforms


Label2digit = {
    "invasive cancer": 0,
    "connective tissue": 1,
    "immune infiltrate": 2,
    "breast glands": 3,
    "cancer in situ": 4,
    "adipose tissue": 5,
    None: None,
}


class AnnotDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        split: str,
        mode: str = "test",
        fold: int = 0,
        run_name: str = "",
        **kwargs,
    ):
        super().__init__()
        self.data = kwargs["type"]

        data_dir = f"{kwargs['data_dir']}/{self.data}"
        proc_dir = f"{kwargs['proc_dir']}/{self.data}"

        sample_names = np.load(
            f"{proc_dir}/split/{fold}.npy", allow_pickle=True
        ).item()[split]

        annot_samples = ["A1", "B1", "C1", "D1", "E1", "F1", "G2", "H1"]

        sample_names = set(annot_samples) & set(sample_names)

        self.img_pos = []
        self.exps = []
        self.annot_labels = []
        self.wsis = []
        self.names = []

        model, backbone = run_name.split("-")[:2]

        if kwargs["exp_id"] is None:
            exp_id = ""
        else:
            exp_id = f"/{kwargs['exp_id']}"

        if "scratch" == model:
            feat_dir = f"{kwargs['feat_dir']}/{backbone}/scratch/feat"
        else:
            if "same_fold" in kwargs:
                if "epoch" in kwargs:
                    feat_dir = f"{kwargs['feat_dir']}/{backbone}/{model}{kwargs['epoch']:02d}{exp_id}/feat"
                else:
                    feat_dir = f"{kwargs['feat_dir']}/{backbone}/{model}04{exp_id}/feat"
            else:
                feat_dir = (
                    f"{kwargs['feat_dir']}/{backbone}/{model}{exp_id}/feat-{fold}"
                )
                if not Path(feat_dir).exists():
                    if "epoch" in kwargs:
                        feat_dir = f"{kwargs['feat_dir']}/{backbone}/{model}{kwargs['epoch']:02d}{exp_id}/feat-{fold}"
                    else:
                        feat_dir = f"{kwargs['feat_dir']}/{backbone}/{model}04{exp_id}/feat-{fold}"

        for sample_name in sample_names:
            self.names.append(sample_name)

            self.wsis.append(
                torch.load(f"{feat_dir}/{sample_name}.pt", map_location="cpu")
            )

            pat_info = torch.load(f"{proc_dir}/pat_info/{sample_name}.pt")
            self.img_pos.append(pat_info["img_pos"])
            self.annot_labels.append(pat_info["annot_label"])

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    256, interpolation=transforms.InterpolationMode.BICUBIC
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
        img_poses = self.img_pos[index]

        wsi = self.wsis[index]

        labels = self.annot_labels[index]
        digit_label = np.array([Label2digit[label] for label in labels])
        name = self.names[index]
        name += f"+{self.data}"
        return (
            wsi[labels != None],
            torch.Tensor(digit_label[labels != None].astype(np.int16)).long(),
            img_poses[labels != None],
            name,
        )


if __name__ == "__main__":
    from torchvision import transforms

    dataset_dict = {
        "data_dir": "data",
        "type": "her2st",
        "proc_dir": "data/processed_v2",
        "radius": 224,
        "run_name": "scanvi_full_clf_weight09-resnet50-tuning",
        "feat_dir": "./outputs/feat_ext",
    }
    dataset = AnnotDataset("train", fold=0, **dataset_dict)
    for data in dataset:
        print(data)

    # import numpy as np
    # import pandas as pd
    # import anndata as ad
    # import squidpy as sq
    # import scanpy as sc
    # import random
    # import matplotlib.pyplot as plt

    # gene_list = np.load(
    #     "/home/kazuya/img2gene/data/her2st/genes_her2st.npy", allow_pickle=True
    # )
    # selected_genes = ['CD24', 'FASN', 'TFF3', 'COX6C', 'CD63', 'HSP90AB1', 'CD74', 'ATP1A1']
    # df_exp = pd.DataFrame(exps.numpy(), columns=gene_list)
    # adata = ad.AnnData(df_exp, obsm={"spatial": pos})
    # adata.uns["spatial"] = {"tissue42": {}}
    # sq.pl.spatial_scatter(
    #     adata,
    #     ncols=8,
    #     color=selected_genes,
    #     img=False,
    #     size=0.5,
    # )
