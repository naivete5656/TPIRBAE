import os
import random
import argparse
from pathlib import Path
from datetime import datetime

import wandb
import numpy as np
import torch
import pytorch_lightning as pl

from datasets import build_dataloader, build_train_test_loader

from lightning_utils import (
    load_callbacks,
    load_config,
    load_loggers,
    get_parse,
    fix_seed,
)
import models

torch.backends.cudnn.enabled = False


def get_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_name",
        type=str,
        default="config/her2st/scviclip-resnet50",
        help="logger path.",
    )
    parser.add_argument("--save_day", action="store_true")
    parser.add_argument("--exp_id", type=int, default=0)
    parser.add_argument("--loss_type", type=str, default=None)
    parser.add_argument("--trainable", type=str, default=None)
    args = parser.parse_args()

    return args


def main(cfg, fold=None):
    name = cfg.MODEL.name
    run_name = cfg.GENERAL.run_name
    data = cfg.DATASET.type
    batch_size = cfg.TRAINING.batch_size
    if cfg.DATASET.debug:
        num_epochs = 3
    else:
        num_epochs = cfg.TRAINING.num_epochs
    mode = cfg.GENERAL.mode

    # Load dataset
    train_loader, test_loader = build_dataloader(mode, fold, cfg, batch_size)

    # Set log name
    if fold is not None:
        log_name = f"{fold}-{run_name}"
    else:
        log_name = f"{run_name}"

    cfg.GENERAL.log_name = log_name

    # Load loggers and callbacks for Trainer
    loggers = load_loggers(cfg)
    callbacks = load_callbacks(cfg, args)

    model_cfg = cfg.MODEL.copy()
    model_cfg["fold"] = fold
    model_cfg["dataset"] = data

    # Load model
    model = eval(f"models.{name}")(run_name=run_name, **model_cfg)

    # Train or test model
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=num_epochs,
        logger=loggers,
        check_val_every_n_epoch=1,
        log_every_n_steps=10,
        callbacks=callbacks,
        enable_model_summary=True,
        precision="16-mixed",
    )

    trainer.fit(model, train_loader, test_loader)

    if "CLIP" not in cfg.MODEL.name:
        method, backbone = run_name.split("-")[:2]
        if args.exp_id is not None:
            model.save_path = f"outputs/test_result/{backbone}/{method}/{args.exp_id}"
        else:
            model.save_path = f"outputs/test_result/{backbone}/{method}/sample"
        trainer.test(model, test_loader, ckpt_path="best")

    wandb.finish()


if __name__ == "__main__":
    args = get_parse()
    cfg = load_config(args.config_name)

    # fix_seed(cfg.GENERAL.seed)
    if args.trainable is not None:
        cfg.MODEL.trainable = True
        prj_names = Path(args.config_name).stem.split("-")
        method = prj_names[0] + "_full"
        cfg.GENERAL.run_name = "-".join([method] + prj_names[1:])
        args.config_name = cfg.GENERAL.run_name

    # cfg.GENERAL.run_name = Path(args.config_name).stem + args.option
    if args.loss_type is not None:
        prj_names = Path(args.config_name).stem.split("-")
        cfg.MODEL.gene_loss = args.loss_type
        method = prj_names[0] + "_" + args.loss_type
        cfg.GENERAL.run_name = "-".join([method] + prj_names[1:])
    else:
        cfg.GENERAL.run_name = Path(args.config_name).stem
    cfg.GENERAL.current_day = datetime.now().strftime("%Y-%m-%d")

    num_k = cfg.TRAINING.num_k

    cfg.DATASET.exp_id = args.exp_id

    for fold in range(num_k):
        main(cfg, fold=fold)
