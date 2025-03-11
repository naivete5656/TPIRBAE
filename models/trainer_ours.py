import numpy as np

import torch
import pytorch_lightning as pl

from .modules import CLIPModel
from .trainer_clip import TraingCLIPModel
from .loss_functions import (
    contrastive_inpat_trans,
)


class TraingTransCLIPModel(TraingCLIPModel):
    def __init__(
        self,
        run_name,
        **kwargs,
    ):
        super().__init__(run_name, **kwargs)

        self.loss_mode = kwargs["gene_loss"]
        self.criterion = contrastive_inpat_trans

    def training_step(self, batch, batch_idx):
        """Train the model. Transfer knowledge from fusion to each module."""
        wsis, exps, img_poses, img_labels, gene_labels, names = batch

        img_emb, spt_emb = self(wsis, exps)
        loss = self.criterion(img_emb, spt_emb, self.loss_mode)

        self.log("train_loss", loss, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        wsis, exps, img_poses, img_labels, gene_labels, names = batch

        img_emb, spt_emb = self(wsis, exps)
        loss = self.criterion(img_emb, spt_emb, self.loss_mode)

        self.log(
            "valid_loss",
            loss,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
