import numpy as np
import pandas as pd

import torch


def collate_fn(batch: tuple):
    """Custom collate function of train dataloader for TRIPLEX.

    Args:
        batch (tuple): batch of returns from Dataset

    Returns:
        tuple: batch data
    """

    patch = [item[0] for item in batch]
    position = [item[1] for item in batch]
    exp = [item[2] for item in batch]
    mask = [item[3] for item in batch]

    return patch, position, exp, mask


def sup_collate_fn(batch: tuple):
    """Custom collate function of train dataloader for TRIPLEX.

    Args:
        batch (tuple): batch of returns from Dataset

    Returns:
        tuple: batch data
    """

    patchs = torch.cat([item[0] for item in batch])
    labels = torch.cat([item[1] for item in batch])
    position = [item[2] for item in batch]
    name = [item[3] for item in batch]

    return patchs, labels, position, name


def cont_collate_fn(batch: tuple):
    patches, labels, exps, pos, name = [], [], [], [], []
    for item in batch:
        patches.append(item[0])
        labels.append(item[1])
        exps.append(item[2])
        pos.append(item[3])
        name.append(item[4])

    return torch.stack(patches), torch.Tensor(labels), torch.stack(exps), pos, name


def clip_collate_fn(batch: tuple):
    patches, exps, pos, img_label, gene_label, name = [], [], [], [], [], []
    for item in batch:
        patches.append(item[0])
        exps.append(item[1])
        pos.append(item[2])
        img_label.append(item[3])
        name.append(item[4])

    return (
        torch.stack(patches),
        torch.stack(exps),
        pos,
        torch.Tensor(img_label),
        np.array(name),
    )


def scvi_collate_fn(batch: tuple):
    patches, exps, pos, img_label, gene_label, name = [], [], [], [], [], []
    for item in batch:
        patches.append(item[0])
        exps.append(item[1])
        pos.append(item[2])
        img_label.append(item[3])
        gene_label.append(item[4])
        name.append(item[5])
    try:
        gene_label = torch.Tensor(gene_label)
    except:
        gene_label = torch.stack(gene_label)

    return (
        torch.stack(patches),
        torch.stack(exps),
        pos,
        torch.Tensor(img_label),
        gene_label,
        np.array(name),
    )
