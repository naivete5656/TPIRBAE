import os
from pathlib import Path
import inspect
import importlib

# import wget
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import anndata as ad
import squidpy as sq

from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score, balanced_accuracy_score

import torch
import torch.nn as nn
import torchvision
import torch.nn.functional as F
import pytorch_lightning as pl
from einops import rearrange

from .simple_model import Classifier
from .trainer_utils import (
    make_dirs,
    save_results,
    remap_checkpoint_keys,
    calculate_corr,
)
from .loss_functions import pearsonrloss, peasonmse
from .trainer_clip import TraingCLIPModel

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


class TraingSupModel(pl.LightningModule):
    """Model class for TRIPLEX"""

    def __init__(
        self,
        run_name,
        **kwargs,
    ):
        super().__init__()

        self.run_name = run_name
        self.fold = kwargs["fold"]
        self.save_hyperparameters()
        self.learning_rate = kwargs["learning_rate"]

        # Initialize best metrics
        self.best_loss = np.inf
        self.best_f1 = 0

        self.criterion = nn.CrossEntropyLoss(ignore_index=99)

        # Global Encoder
        self.model = Classifier(
            kwargs["emb_dim"],
            kwargs["num_classes"],
        )
        self.validation_step_outputs = []

    def forward(self, wsi):
        # Global tokens
        output = self.model(wsi)
        return output

    def training_step(self, batch, batch_idx):
        """Train the model. Transfer knowledge from fusion to each module."""
        wsis, labels, img_poses, names = batch

        preds = self(wsis)

        loss = self.criterion(preds, labels)

        self.log("train_loss", loss, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        wsis, labels, img_poses, names = batch
        logits = self(wsis)

        loss = self.criterion(logits, labels)

        preds = logits.argmax(dim=1)
        correct = (preds == labels).sum().item()
        accs = correct / preds.shape[0]

        mac_f1 = f1_score(preds.cpu(), labels.cpu(), average="macro")
        bac = balanced_accuracy_score(preds.cpu(), labels.cpu())

        self.log(
            "valid_loss",
            loss,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            "acc",
            accs,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            "bac",
            bac,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            "mac_f1",
            mac_f1,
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

    def get_meta(self, name):
        if "10x_breast" in name[0]:
            self.patient = name[0]
            self.data = "test"
        else:
            name = name[0]
            self.data = name.split("+")[1]
            self.patient = name.split("+")[0]

            if self.data == "her2st":
                self.patient = self.patient[0]
            elif self.data == "stnet":
                self.data = "stnet"
                patient = self.patient.split("_")[0]
                if patient in ["BC23277", "BC23287", "BC23508"]:
                    self.patient = "BC1"
                elif patient in ["BC24105", "BC24220", "BC24223"]:
                    self.patient = "BC2"
                elif patient in ["BC23803", "BC23377", "BC23895"]:
                    self.patient = "BC3"
                elif patient in ["BC23272", "BC23288", "BC23903"]:
                    self.patient = "BC4"
                elif patient in ["BC23270", "BC23268", "BC23567"]:
                    self.patient = "BC5"
                elif patient in ["BC23269", "BC23810", "BC23901"]:
                    self.patient = "BC6"
                elif patient in ["BC23209", "BC23450", "BC23506"]:
                    self.patient = "BC7"
                elif patient in ["BC23944", "BC24044"]:
                    self.patient = "BC8"
            elif self.data == "skin":
                self.patient = self.patient.split("_")[0]

    def test_step(self, batch, batch_idx):
        """Testing the model in a sample.
        Calucate MSE, MAE and PCC for all spots in the sample.

        Returns:
            dict:
                MSE: MSE loss between pred and label
                MAE: MAE loss between pred and label
                corr: PCC between pred and label (across genes)
        """
        wsis, labels, img_poses, names = batch
        logits = self(wsis)

        # make directory
        save_path = f"{self.save_path}/{names[0][:2]}"
        Path(save_path).mkdir(parents=True, exist_ok=True)

        # import pdb

        # pdb.set_trace()
        # calc metrics
        loss, accs, f1 = self.calc_metrics(logits, labels, wsis, img_poses, save_path)

        self.log("loss", loss)
        self.log("acc", accs)
        self.log("f1", f1)

    def predict_step(self, batch, batch_idx):
        """Testing the model in a sample.
        Calucate MSE, MAE and PCC for all spots in the sample.

        Returns:
            dict:
                MSE: MSE loss between pred and label
                MAE: MAE loss between pred and label
                corr: PCC between pred and label (across genes)
        """
        wsis, labels, img_poses, names = batch
        logits = self(wsis)

        # make directory
        save_path = f"{self.save_path}/{names[0][:2]}"
        Path(save_path).mkdir(parents=True, exist_ok=True)

        loss, accs, f1 = self.calc_metrics(logits, labels, wsis, img_poses, save_path)

    def calc_metrics(self, logits, labels, wsis, img_poses, save_path):
        # calc metrics
        loss = self.criterion(logits, labels)

        preds = logits.argmax(dim=1)
        correct = (preds == labels).sum().item()
        accs = correct / preds.shape[0]

        bac = balanced_accuracy_score(preds.cpu(), labels.cpu())
        mac_f1 = f1_score(preds.cpu(), labels.cpu(), average="macro")

        f1_each = f1_score(preds.cpu(), labels.cpu(), average=None, labels=range(6))
        no_sample_flag = set(range(labels.cpu().numpy().max())) - set(
            labels.cpu().unique().numpy()
        )
        try:
            f1_each[list(no_sample_flag)] = np.nan
        except:
            import pdb

            pdb.set_trace()

        cm = confusion_matrix(preds.cpu(), labels.cpu(), labels=range(6))
        plt.close()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=plt.cm.Blues,
            xticklabels=ClassLabelList,
            yticklabels=ClassLabelList,
            ax=ax,
        )
        plt.savefig(f"{save_path}/cm.png"),

        cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        cm_normalized[np.isnan(cm_normalized)] = 0
        plt.close()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt=".02f",
            cmap=plt.cm.Blues,
            xticklabels=ClassLabelList,
            yticklabels=ClassLabelList,
            ax=ax,
        )
        plt.savefig(f"{save_path}/cm_norm.png"),

        plt.close()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        for (label_name, label_id), color in zip(Label2digit.items(), BasicColors):
            pred_plot = img_poses[0][preds == label_id].cpu().numpy()
            ax1.scatter(pred_plot[:, 0], pred_plot[:, 1], c=color, label=label_name)
            ax1.set_title("Prediction")

            label_plot = img_poses[0][labels == label_id].cpu().numpy()
            ax2.scatter(label_plot[:, 0], label_plot[:, 1], c=color, label=label_name)
            ax2.set_title("Ground truth")
        fig.legend(
            labels=Label2digit.keys(),
            loc="lower center",
            bbox_to_anchor=(0.5, 0),
            ncol=10,
        )
        ax1.set_xticks([]), ax1.set_yticks([]), ax2.set_xticks([]), ax2.set_yticks([])
        plt.savefig(f"{save_path}/spatial_vis.png")

        torch.save(loss.cpu(), f"{save_path}/loss")
        torch.save(accs, f"{save_path}/accs")
        torch.save(bac, f"{save_path}/bac")
        torch.save(mac_f1, f"{save_path}/mac_f1")
        torch.save(f1_each, f"{save_path}/f1_each")

        return loss.cpu(), accs, mac_f1


class TraingSupCLIPModel(TraingSupModel):
    def __init__(
        self,
        run_name,
        fold=None,
        **kwargs,
    ):
        super().__init__()

        self.run_name = run_name
        self.save_hyperparameters()
        self.learning_rate = kwargs["learning_rate"]

        # Initialize best metrics
        self.best_loss = np.inf
        self.best_f1 = 0

        self.criterion = nn.CrossEntropyLoss()

        # define model
        if "clip" in run_name:
            ckpt_path = f"ckpts/exps/{run_name}/{fold}-{run_name}.ckpt"
            model = TraingCLIPModel.load_from_checkpoint(ckpt_path)
            self.feature_extractor = model.model.image_encoder
            self.projector = model.model.image_projection
        # else:
        # self.feature_extractor =
        # self.projector = nn.Identity()

        # Global Encoder
        self.clf = Classifier(
            kwargs["emb_dim"],
            kwargs["num_classes"],
        )

        self.validation_step_outputs = []

    def forward(self, wsi):
        output = self.feature_extractor(wsi)
        return output


class TraingMulModel(TraingSupModel):

    def __init__(
        self,
        run_name,
        **kwargs,
    ):
        super().__init__(run_name, **kwargs)

        # Global Encoder
        self.model = MulModel(
            kwargs["emb_dim"],
            num_classes=kwargs["num_classes"],
            num_genes=kwargs["num_genes"],
        )

        self.loss_mode = kwargs["loss"]

    def forward(self, wsi, train=False):
        # Global tokens
        output = self.model(wsi, train)
        return output

    def training_step(self, batch, batch_idx):
        """Train the model. Transfer knowledge from fusion to each module."""
        wsis, labels, exps, latents, img_poses, names = batch

        preds, pred_exps = self(wsis, train=True)

        # loss = self.criterion(preds[labels != 99], labels[labels != 99])
        loss = self.criterion(preds, labels)

        if self.loss_mode == "latent":
            rec_loss = F.mse_loss(pred_exps, latents)
        elif self.loss_mode == "exps":
            rec_loss = F.mse_loss(pred_exps, exps)
        elif self.loss_mode == "pat":
            rec_loss = self.criterion(pred_exps, names)
        elif self.loss_mode == "img_rec":
            rec_loss = F.mse_loss(pred_exps, wsis)
        elif self.loss_mode == "only":
            total_loss = loss
        self.log("train_loss", total_loss, sync_dist=True)
        return total_loss
