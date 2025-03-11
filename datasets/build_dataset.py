import torch
from torch.utils.data import DataLoader

from .dataset_utils import *
from .dataset import AnnotDataset
from .clip_dataset import TransGuideDataset
from .propose_dataset import SCVIGuidedDataset


def build_dataloader(mode, fold, cfg, batch_size):
    num_workers = 4

    trainset = eval(cfg.DATASET.dataset)(
        split="train",
        mode="train",
        fold=fold,
        run_name=cfg.GENERAL.run_name,
        **cfg.DATASET
    )
    custom_collate = eval(cfg.DATASET.collate_fn)

    drop_last_value = False if "tuning" in cfg.GENERAL.run_name else True

    train_loader = DataLoader(
        trainset,
        batch_size=batch_size,
        collate_fn=custom_collate,
        num_workers=num_workers,
        drop_last=drop_last_value,
        pin_memory=True,
        shuffle=True,
    )

    custom_collate_test = eval(cfg.DATASET.collate_fn_test)
    testset = eval(cfg.DATASET.testdataset)(
        split=cfg.DATASET.testmode,
        fold=fold,
        run_name=cfg.GENERAL.run_name,
        **cfg.DATASET
    )
    if (
        ("Cont" not in cfg.DATASET.testdataset)
        and ("Trans" not in cfg.DATASET.testdataset)
        and ("SCVI" not in cfg.DATASET.testdataset)
    ):
        batch_size = 1
    test_loader = DataLoader(
        testset,
        batch_size=batch_size,
        collate_fn=custom_collate_test,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=False,
    )

    return train_loader, test_loader


def build_train_test_loader(fold, cfg):
    trainset = eval(cfg.DATASET.testdataset)(
        split="train", fold=fold, run_name=cfg.GENERAL.run_name, **cfg.DATASET
    )
    custom_collate_test = eval(cfg.DATASET.collate_fn_test)

    test_loader = DataLoader(
        trainset,
        batch_size=1,
        collate_fn=custom_collate_test,
        num_workers=0,
        pin_memory=True,
        shuffle=False,
    )

    return test_loader
