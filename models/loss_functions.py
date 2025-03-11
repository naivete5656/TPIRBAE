import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


def cross_entropy(preds, targets, reduction="none"):
    log_softmax = nn.LogSoftmax(dim=-1)
    loss = (-targets * log_softmax(preds)).sum(1)
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.mean()


def clip(spot_embs, img_embs, temp=1):
    spot_embs = F.normalize(spot_embs, dim=-1)
    img_embs = F.normalize(img_embs, dim=-1)
    logits = (spot_embs @ img_embs.T) / temp

    labels = torch.arange(logits.shape[0]).to(logits)
    spots_loss = F.cross_entropy(logits, labels.long())
    images_loss = F.cross_entropy(logits, labels.long())

    loss = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
    return loss.mean()


def contrastive(spot_embeddings, image_embeddings, temperature=1.0):
    # Calculating similarity (BLEEP loss)
    spot_embeddings = F.normalize(spot_embeddings, dim=-1)
    image_embeddings = F.normalize(image_embeddings, dim=-1)

    logits = (spot_embeddings @ image_embeddings.T) / temperature
    images_similarity = image_embeddings @ image_embeddings.T
    spots_similarity = spot_embeddings @ spot_embeddings.T
    targets = F.softmax(
        ((images_similarity + spots_similarity) / 2) / temperature, dim=-1
    )
    #
    spots_loss = cross_entropy(logits, targets, reduction="none")
    images_loss = cross_entropy(logits.T, targets.T, reduction="none")
    loss = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
    return loss.mean()


def contrastive_inpat_trans(img_embs, spot_embs, loss_mode, temperature=1.0):
    if loss_mode == "bleep":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        loss = contrastive(spot_embs, img_embs, temperature=1.0)
        return loss
    elif loss_mode == "clip":
        temp = 1
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        logits = (spot_embs @ img_embs.T) / temp

        labels = torch.arange(logits.shape[0]).to(logits)
        spots_loss = F.cross_entropy(logits, labels.long())
        images_loss = F.cross_entropy(logits.T, labels.long())
        loss = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
        return loss.mean()
    else:
        # separated weighted symmetric infoCE
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        logits = (img_embs @ img_embs.T) / temperature
        images_similarity = img_embs @ img_embs.T
        spots_similarity = spot_embs @ spot_embs.T

        target_spot = F.softmax(((spots_similarity) / 2) / temperature, dim=-1)
        spots_loss = cross_entropy(logits, target_spot, reduction="none")

        target_img = F.softmax(((images_similarity) / 2) / temperature, dim=-1)
        images_loss = cross_entropy(logits.T, target_img.T, reduction="none")

        exps_loss_per_sample = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
        exps_loss = exps_loss_per_sample.mean()
        return exps_loss
