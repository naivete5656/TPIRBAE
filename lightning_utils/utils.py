import os
import yaml
import random

from addict import Dict
import numpy as np

import torch

from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.callbacks import BasePredictionWriter


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# Load config
def load_config(config_name: str):
    """load config file in Dict

    Args:
        config_name (str): Name of config file.

    Returns:
        Dict: Dict instance containing configuration.
    """

    with open(f"{config_name}.yaml", "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    return Dict(config)


# Load loggers
def load_loggers(cfg: Dict):
    """Return Logger instance for Trainer in List.

    Args:
        cfg (Dict): Dict containing configuration.

    Returns:
        List: _description_
    """

    log_path = f"{cfg.GENERAL.log_path}/{cfg.GENERAL.current_day}/{cfg.GENERAL.run_name}"
    csv_logger = CSVLogger(log_path, name=cfg.GENERAL.log_name)

    if cfg.DATASET.debug:
        loggers = [csv_logger]
    elif cfg.GENERAL.wandb:
        wandb_logger = WandbLogger(project="omics_test", name=cfg.GENERAL.log_name, dir=log_path)
        loggers = [csv_logger, wandb_logger]
    else:
        loggers = [csv_logger]

    return loggers


# load Callback
def load_callbacks(cfg: Dict, args):
    """Return Early stopping and Checkpoint Callbacks.

    Args:
        cfg (Dict): Dict containing configuration.

    Returns:
        List: Return List containing the Callbacks.
    """
    # log_path = os.path.join(cfg.GENERAL.log_path, cfg.GENERAL.current_day)
    if args.save_day:
        log_path = f"{cfg.GENERAL.log_path}/{cfg.GENERAL.current_day}/{cfg.GENERAL.run_name}"
    else:
        log_path = f"{cfg.GENERAL.ckpt_path}/{cfg.GENERAL.run_name}"

    if args.exp_id is not None:
        log_path = f"{log_path}/{args.exp_id}"

    Mycallbacks = []

    if cfg.TRAINING.early_stopping != {}:
        target = cfg.TRAINING.early_stopping.monitor
        patience = cfg.TRAINING.early_stopping.patience
        mode = cfg.TRAINING.early_stopping.mode

        early_stop_callback = EarlyStopping(monitor=target, min_delta=0.00, patience=patience, verbose=True, mode=mode)
        Mycallbacks.append(early_stop_callback)
        save_top_k = 1

        fname = cfg.GENERAL.log_name

        checkpoint_callback = ModelCheckpoint(
            monitor=target,
            dirpath=f"{log_path}",
            filename=fname,
            verbose=True,
            save_last=False,
            save_top_k=save_top_k,
            mode=mode,
            save_weights_only=True,
            enable_version_counter=False,
        )
    else:
        fname = cfg.GENERAL.log_name + "-{epoch:02d}"

        checkpoint_callback = ModelCheckpoint(
            dirpath=f"{log_path}",
            filename=fname,
            every_n_epochs=5,
            save_top_k=-1,
            save_weights_only=True,
            enable_version_counter=False,
        )

    Mycallbacks.append(checkpoint_callback)

    return Mycallbacks


class CustomWriter(BasePredictionWriter):
    def __init__(self, pred_dir, write_interval, emb_dir=None, names=None):
        super().__init__(write_interval)
        self.pred_dir = pred_dir
        self.emb_dir = emb_dir
        self.names = names

    def write_on_epoch_end(self, trainer, pl_module, predictions, batch_indices):
        for i, batch in enumerate(batch_indices[0]):
            torch.save(predictions[0][i][0], os.path.join(self.pred_dir, f"{self.names[i]}.pt"))
            torch.save(predictions[0][i][1], os.path.join(self.emb_dir, f"{self.names[i]}.pt"))
