import numpy as np

import torch
import pytorch_lightning as pl

from .modules import CLIPModel
from .loss_functions import (
    clip,
    contrastive,
    contrastive_inpat_trans,
    multitask_loss,
)

ClassLabelList = [
    "invasive cancer",
    "connective tissue",
    "immune infiltrate",
    "breast glands",
    "cancer in situ",
    "adipose tissue",
]
Label2digit = {
    "invasive cancer": 0,
    "connective tissue": 1,
    "immune infiltrate": 2,
    "breast glands": 3,
    "cancer in situ": 4,
    "adipose tissue": 5,
    None: None,
}
Digit2Label = {
    0: "invasive cancer",
    1: "connective tissue",
    2: "immune infiltrate",
    3: "breast glands",
    4: "cancer in situ",
    5: "adipose tissue",
    None: None,
}
BasicColors = [
    "red",
    "blue",
    "green",
    "yellow",
    "purple",
    "orange",
    "pink",
    "brown",
    "gray",
    "cyan",
]


class TraingCLIPModel(pl.LightningModule):
    """Model class for TRIPLEX"""

    def __init__(
        self,
        run_name,
        **kwargs,
    ):
        super().__init__()

        self.run_name = run_name
        self.save_hyperparameters()
        self.learning_rate = kwargs["learning_rate"]

        # Initialize best metrics
        self.best_loss = np.inf
        self.best_f1 = 0

        if "bleep" in run_name:
            self.criterion = contrastive
        else:
            self.criterion = clip

        backbone = run_name.split("-")[1]
        # Global Encoder
        if "proj_dim" in kwargs:
            proj_dim = kwargs["proj_dim"]
        else:
            proj_dim = 256

        self.model = CLIPModel(
            backbone,
            kwargs["emb_dim"],
            kwargs["num_genes"],
            proj_dim,
            kwargs["trainable"],
        )

        self.validation_step_outputs = []

    def forward(self, wsi, exps):
        # Global tokens
        output = self.model(wsi, exps)
        return output

    def training_step(self, batch, batch_idx):
        """Train the model. Transfer knowledge from fusion to each module."""
        wsis, exps, img_poses, img_labels, names = batch

        img_emb, spt_emb = self(wsis, exps)
        if "inpat" in self.run_name:
            loss = self.criterion(img_emb, spt_emb, names)
        else:
            loss = self.criterion(img_emb, spt_emb)

        self.log("train_loss", loss, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        wsis, exps, img_poses, img_labels, names = batch

        img_emb, spt_emb = self(wsis, exps)
        if "inpat" in self.run_name:
            loss = self.criterion(img_emb, spt_emb, names)
        else:
            loss = self.criterion(img_emb, spt_emb)

        self.log(
            "valid_loss",
            loss,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )

    def configure_optimizers(self):
        optim = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        StepLR = torch.optim.lr_scheduler.StepLR(optim, step_size=50, gamma=0.9)
        optim_dict = {"optimizer": optim, "lr_scheduler": StepLR}
        return optim_dict

    def encode_image(self, wsi):
        output = self.model.encode_image(wsi)
        return output


class TraingTransCLIPModel(TraingCLIPModel):
    def __init__(
        self,
        run_name,
        **kwargs,
    ):
        super().__init__(run_name, **kwargs)

        self.loss_mode = kwargs["gene_loss"]
        if "multi_task" in self.loss_mode:
            self.model.add_multi_task_branch(self.loss_mode)
            self.criterion = multitask_loss
        else:
            self.criterion = contrastive_inpat_trans

    def training_step(self, batch, batch_idx):
        """Train the model. Transfer knowledge from fusion to each module."""
        wsis, exps, img_poses, img_labels, gene_labels, names = batch

        if "multi_task" not in self.loss_mode:
            img_emb, spt_emb = self(wsis, exps)
            loss, cont_loss, gene_loss = self.criterion(
                img_emb, spt_emb, img_labels, gene_labels, names, exps, self.loss_mode
            )

        else:
            img_emb, spt_emb, rec, y = self(wsis, exps)

            loss, cont_loss, gene_loss = self.criterion(
                img_emb,
                spt_emb,
                img_labels,
                gene_labels,
                names,
                exps,
                self.loss_mode,
                rec,
                y,
            )

        self.log("train_loss", loss, sync_dist=True)
        self.log("train_cont_loss", cont_loss, sync_dist=True)
        self.log("train_gene_loss", gene_loss, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        wsis, exps, img_poses, img_labels, gene_labels, names = batch

        if "multi_task" not in self.loss_mode:
            img_emb, spt_emb = self(wsis, exps)
            loss, cont_loss, gene_loss = self.criterion(
                img_emb, spt_emb, img_labels, gene_labels, names, exps, self.loss_mode
            )

        else:
            img_emb, spt_emb, rec, y = self(wsis, exps)

            loss, cont_loss, gene_loss = self.criterion(
                img_emb,
                spt_emb,
                img_labels,
                gene_labels,
                names,
                exps,
                self.loss_mode,
                rec,
                y,
            )

        self.log(
            "valid_loss",
            loss,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        self.log("valid_cont_loss", cont_loss, sync_dist=True)
        self.log("valid_gene_loss", gene_loss, sync_dist=True)
