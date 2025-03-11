import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


def rescale_mse(x, y):
    return F.mse_loss(x, y * 10000)


def transpose(x):
    return x.transpose(-2, -1)


def normalize(*xs):
    return [None if x is None else F.normalize(x, dim=-1) for x in xs]


def info_nce(
    query,
    positive_key,
    negative_keys=None,
    temperature=0.1,
    reduction="mean",
    negative_mode="unpaired",
):
    # Check input dimensionality.
    if query.dim() != 2:
        raise ValueError("<query> must have 2 dimensions.")
    if positive_key.dim() != 2:
        raise ValueError("<positive_key> must have 2 dimensions.")
    if negative_keys is not None:
        if negative_mode == "unpaired" and negative_keys.dim() != 2:
            raise ValueError(
                "<negative_keys> must have 2 dimensions if <negative_mode> == 'unpaired'."
            )
        if negative_mode == "paired" and negative_keys.dim() != 3:
            raise ValueError(
                "<negative_keys> must have 3 dimensions if <negative_mode> == 'paired'."
            )

    # Check matching number of samples.
    if len(query) != len(positive_key):
        raise ValueError(
            "<query> and <positive_key> must must have the same number of samples."
        )
    if negative_keys is not None:
        if negative_mode == "paired" and len(query) != len(negative_keys):
            raise ValueError(
                "If negative_mode == 'paired', then <negative_keys> must have the same number of samples as <query>."
            )

    # Embedding vectors should have same number of components.
    if query.shape[-1] != positive_key.shape[-1]:
        raise ValueError(
            "Vectors of <query> and <positive_key> should have the same number of components."
        )
    if negative_keys is not None:
        if query.shape[-1] != negative_keys.shape[-1]:
            raise ValueError(
                "Vectors of <query> and <negative_keys> should have the same number of components."
            )

    # Normalize to unit vectors
    query, positive_key, negative_keys = normalize(query, positive_key, negative_keys)
    if negative_keys is not None:
        # Explicit negative keys

        # Cosine between positive pairs
        positive_logit = torch.sum(query * positive_key, dim=1, keepdim=True)

        if negative_mode == "unpaired":
            # Cosine between all query-negative combinations
            negative_logits = query @ transpose(negative_keys)

        elif negative_mode == "paired":
            query = query.unsqueeze(1)
            negative_logits = query @ transpose(negative_keys)
            negative_logits = negative_logits.squeeze(1)

        # First index in last dimension are the positive samples
        logits = torch.cat([positive_logit, negative_logits], dim=1)
        labels = torch.zeros(len(logits), dtype=torch.long, device=query.device)
    else:
        # Negative keys are implicitly off-diagonal positive keys.

        # Cosine between all combinations
        logits = query @ transpose(positive_key)

        # Positive keys are the entries on the diagonal
        labels = torch.arange(len(query), device=query.device)

    return F.cross_entropy(logits / temperature, labels, reduction=reduction)


def concordancerloss(x, y):
    x_mean = torch.mean(x)
    y_mean = torch.mean(y)
    x_var = torch.var(x)
    y_var = torch.var(y)
    x_std = torch.std(x)
    y_std = torch.std(y)
    vx = x - x_mean
    vy = y - y_mean
    pcc = torch.sum(vx * vy) / (
        torch.sqrt(torch.sum(vx**2)) * torch.sqrt(torch.sum(vy**2))
    )
    ccc = (2 * pcc * x_std * y_std) / (x_var + y_var + (x_mean - y_mean) ** 2)
    return 1 - ccc


class Weight_Net(nn.Module):
    def __init__(self, hid):
        super(Weight_Net, self).__init__()
        self.linear = nn.Linear(hid, hid)

    def forward(self, x):
        out = self.linear(x)
        return torch.sigmoid(out)


def peasonmse(x, y):
    pcc = pearsonrloss(x, y)
    mse = F.mse_loss(x, y)

    return pcc + mse


def pearsonrloss(x, y):
    x_mean = torch.mean(x, dim=0)
    y_mean = torch.mean(y, dim=0)
    vx = x - x_mean
    vy = y - y_mean
    pcc = torch.sum(vx * vy, dim=0) / (
        torch.sqrt(torch.sum(vx**2, dim=0)) * torch.sqrt(torch.sum(vy**2, dim=0))
    )
    return (1 - pcc).mean()


def cross_entropy(preds, targets, reduction="none"):
    log_softmax = nn.LogSoftmax(dim=-1)
    loss = (-targets * log_softmax(preds)).sum(1)
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.mean()


def weighted_cross_entropy(preds, targets, weight, reduction="none"):
    maxes = torch.max(preds, 1, keepdim=True)[0]
    x_exp = torch.exp(preds - maxes) * weight
    x_weighted_sum = torch.sum(x_exp, 1, keepdim=True)
    preds_soft = x_exp / x_weighted_sum

    loss = (-targets * torch.log(preds_soft)).sum(1)
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.mean()


def clip(spot_embs, img_embs, temp=1):
    # spot_embs = F.normalize(spot_embs, dim=-1)
    # img_embs = F.normalize(img_embs, dim=-1)
    spot_embs = spot_embs / spot_embs.norm(dim=1, keepdim=True)
    img_embs = img_embs / img_embs.norm(dim=1, keepdim=True)
    logits = (spot_embs @ img_embs.T) / temp

    labels = torch.arange(logits.shape[0]).to(logits)
    spots_loss = F.cross_entropy(logits, labels.long())
    images_loss = F.cross_entropy(logits, labels.long())

    loss = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
    return loss.mean()


def contrastive(spot_embeddings, image_embeddings, temperature=1.0):
    # Calculating similarity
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


def contrastive_inpat(spot_embs, img_embs, names, temperature=1.0):

    logits = (spot_embs @ img_embs.T) / temperature
    images_similarity = img_embs @ img_embs.T
    spots_similarity = spot_embs @ spot_embs.T

    targets_v = torch.zeros_like(images_similarity)
    targets_g = torch.zeros_like(images_similarity)
    for wsi_name in np.unique(names):
        wsi_idxs = names == wsi_name
        img_sim_wsi = images_similarity[np.ix_(wsi_idxs, wsi_idxs)]
        spot_sim_wsi = spots_similarity[np.ix_(wsi_idxs, wsi_idxs)]
        target_wsi = F.softmax((img_sim_wsi) / temperature, dim=-1)
        spot_sim_wsi = F.softmax((spot_sim_wsi) / temperature, dim=-1)
        targets_v[np.ix_(wsi_idxs, wsi_idxs)] = target_wsi.to(spots_similarity)
        targets_g[np.ix_(wsi_idxs, wsi_idxs)] = spot_sim_wsi.to(spots_similarity)
        # logits_wsi = logits[np.ix_(wsi_idxs, wsi_idxs)]
        # spots_loss = cross_entropy(logits_wsi, target_wsi, reduction="none")
        # images_loss = cross_entropy(logits_wsi.T, target_wsi.T, reduction="none")
        # contrastive_loss_per_sample = (
        # images_loss + spots_loss
        # ) / 2.0  # shape: (batch_size)
        # contrastive_loss += contrastive_loss_per_sample.mean()
    spots_loss = cross_entropy(logits, targets_v, reduction="none")
    images_loss = cross_entropy(logits.T, targets_g.T, reduction="none")
    contrastive_loss = (
        images_loss.mean() + spots_loss.mean()
    ) / 2.0  # shape: (batch_size)
    return contrastive_loss


# import torchsort


def spearmanrloss(pred_, target_, regularization_strength=1.0):
    pred = torchsort.soft_rank(
        pred_.unsqueeze(dim=0), regularization_strength=regularization_strength
    )
    target = torchsort.soft_rank(
        target_.unsqueeze(dim=0), regularization_strength=regularization_strength
    )
    pred = pred - pred.mean()
    pred = pred / pred.norm()
    target = target - target.mean()
    target = target / target.norm()
    return 1 - (pred * target).sum()


def transguide_loss(spot_embs, img_embs, img_label, gene_label, names, temperature=1.0):
    spot_embs = F.normalize(spot_embs, dim=-1)
    img_embs = F.normalize(img_embs, dim=-1)

    logits = (spot_embs @ img_embs.T) / temperature
    images_similarity = img_embs @ img_embs.T
    spots_similarity = spot_embs @ spot_embs.T

    # targets = torch.zeros_like(images_similarity)
    contrastive_loss = 0
    for wsi_name in np.unique(names):
        wsi_idxs = names == wsi_name
        img_sim_wsi = images_similarity[np.ix_(wsi_idxs, wsi_idxs)]
        spot_sim_wsi = spots_similarity[np.ix_(wsi_idxs, wsi_idxs)]
        target_wsi = F.softmax(((img_sim_wsi + spot_sim_wsi) / 2) / temperature, dim=-1)
        logits_wsi = logits[np.ix_(wsi_idxs, wsi_idxs)]
        spots_loss = cross_entropy(logits_wsi, target_wsi, reduction="none")
        images_loss = cross_entropy(logits_wsi.T, target_wsi.T, reduction="none")
        contrastive_loss_per_sample = (
            images_loss + spots_loss
        ) / 2.0  # shape: (batch_size)
        contrastive_loss += contrastive_loss_per_sample.mean()
    contrastive_loss /= len(np.unique(names))
    # # targets[np.ix_(wsi_idxs, wsi_idxs)] = target_wsi.to(targets)
    # spots_loss = cross_entropy(logits, targets, reduction="none")
    # images_loss = cross_entropy(logits.T, targets.T, reduction="none")
    # contrastive_loss_per_sample = (
    #     images_loss + spots_loss
    # ) / 2.0  # shape: (batch_size)
    # contrastive_loss = contrastive_loss_per_sample.mean()

    # supervised
    gene_label = gene_label.contiguous().view(-1, 1)

    # generate mask which have high value on the same class
    mask = torch.eq(gene_label, gene_label.T).to(spot_embs)
    mask_anchor_out = 1 - torch.eye(mask.shape[0]).to(spot_embs)
    mask_combined = mask * mask_anchor_out.to(spot_embs)

    # calcurate exp
    exp_logits = torch.exp(logits) + 1e-5

    cardinality_per_samples = torch.sum(mask_combined, dim=1).to(spot_embs) + 1e-8

    log_prob = -torch.log(
        exp_logits / (torch.sum(exp_logits * mask_anchor_out, dim=1, keepdim=True))
    )
    gene_loss_per_sample = (
        torch.sum(log_prob * mask_combined, dim=1) / cardinality_per_samples
    )
    gene_loss = gene_loss_per_sample.mean()

    return contrastive_loss + gene_loss, contrastive_loss, gene_loss


def normalize(*xs):
    return [None if x is None else F.normalize(x, dim=-1) for x in xs]


def contrastive_inpat_trans(
    img_embs, spot_embs, img_label, gene_label, names, exps, loss_mode, temperature=1.0
):
    if loss_mode == "regression":
        exps = F.normalize(exps, dim=-1)
        return F.mse_loss(img_embs, exps), 0, 0
    elif loss_mode == "supervised":
        con_loss = 0
        pred_label = gene_label.argmax(1)
        for cls_label in pred_label.unique():
            query = img_embs[pred_label == cls_label]
            indices = torch.randperm(query.shape[0])
            pos_sample = query[indices]
            neg_sample = img_embs[pred_label != 1]
            con_loss += info_nce(query, pos_sample, neg_sample)
        con_loss /= len(pred_label.unique())
        return con_loss, 0, 0
    elif loss_mode == "pseudo_label":
        con_loss = 0

        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        # images_similarity = img_embs @ img_embs.T
        # spots_similarity = spot_embs @ spot_embs.T
        pred_label = gene_label.argmax(1)
        for cls_label in pred_label.unique():
            query = img_embs[pred_label == cls_label]
            pos_sample = img_embs[pred_label == cls_label]
            pos_logits = torch.sum(query * pos_sample, dim=1, keepdim=True)

            neg_sample = img_embs[pred_label != cls_label]
            neg_logits = query @ neg_sample.T
            logits = torch.cat([pos_logits, neg_logits], dim=1)
            labels = torch.zeros(len(logits), dtype=torch.long, device=query.device)
            con_loss += F.cross_entropy(logits / temperature, labels)
        con_loss /= len(pred_label.unique())
        return con_loss, 0, 0
    elif loss_mode == "clf_weight":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        logits = (img_embs @ img_embs.T) / temperature

        pred_label = gene_label.argmax(1)
        sim = gene_label[:, pred_label]
        # diag_elements = torch.diag(sim)
        weight = (1 - sim).to(sim)
        weight.fill_diagonal_(1)
        labels = torch.arange(logits.shape[0]).to(logits)
        spots_loss = weighted_cross_entropy(logits, labels.long(), weight)
        images_loss = weighted_cross_entropy(logits.T, labels.long(), weight)
        loss = (images_loss + spots_loss) / 2.0  # shape: (batch_size)

        # spots_loss = cross_entropy(logits, target, reduction="none")
        # images_loss = cross_entropy(logits.T, target, reduction="none")

        # exps_loss_per_sample = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
        return loss.mean(), 0, 0
    elif loss_mode == "clf_weight_modals":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        logits = (img_embs @ spot_embs.T) / temperature

        pred_label = gene_label.argmax(1)
        sim = gene_label[:, pred_label]
        # diag_elements = torch.diag(sim)
        weight = (1 - sim).to(sim)
        weight.fill_diagonal_(1)
        labels = torch.arange(logits.shape[0]).to(logits)
        spots_loss = weighted_cross_entropy(logits, labels.long(), weight)
        images_loss = weighted_cross_entropy(logits.T, labels.long(), weight)
        loss = (images_loss + spots_loss) / 2.0  # shape: (batch_size)

        # spots_loss = cross_entropy(logits, target, reduction="none")
        # images_loss = cross_entropy(logits.T, target, reduction="none")

        # exps_loss_per_sample = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
        return loss.mean(), 0, 0
    elif loss_mode == "scvi_sim":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        contrastive_loss = 0
        logits = (spot_embs @ img_embs.T) / temperature
        images_similarity = img_embs @ img_embs.T

        for wsi_name in np.unique(names):
            wsi_idxs = names == wsi_name
            img_sim_wsi = images_similarity[np.ix_(wsi_idxs, wsi_idxs)]
            target_wsi = F.softmax(((img_sim_wsi) / 2) / temperature, dim=-1)
            logits_wsi = logits[np.ix_(wsi_idxs, wsi_idxs)]
            spots_loss = cross_entropy(logits_wsi, target_wsi, reduction="none")
            images_loss = cross_entropy(logits_wsi.T, target_wsi.T, reduction="none")
            contrastive_loss_per_sample = (
                images_loss + spots_loss
            ) / 2.0  # shape: (batch_size)
            contrastive_loss += contrastive_loss_per_sample.mean()
        contrastive_loss /= len(np.unique(names))
        spots_similarity = spot_embs @ spot_embs.T
        target = F.softmax(((spots_similarity) / 2) / temperature, dim=-1)
        spots_loss = cross_entropy(logits, target, reduction="none")
        images_loss = cross_entropy(logits.T, target.T, reduction="none")
        exps_loss_per_sample = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
        exps_loss = exps_loss_per_sample.mean()
        return contrastive_loss + exps_loss, contrastive_loss, exps_loss
    elif loss_mode == "anvi":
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
        return exps_loss, 0, exps_loss
    elif loss_mode == "anvi01":
        temperature = 0.1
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
        return exps_loss, 0, exps_loss
    elif loss_mode == "anvi_stop":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        images_similarity = img_embs @ img_embs.T
        spots_similarity = spot_embs @ spot_embs.T

        logits = (img_embs @ spot_embs.T.detach()) / temperature
        target_spot = F.softmax(((spots_similarity) / 2) / temperature, dim=-1)
        spots_loss = cross_entropy(logits, target_spot, reduction="none")

        logits = (img_embs.detach() @ spot_embs.T) / temperature
        target_img = F.softmax(((images_similarity) / 2) / temperature, dim=-1)
        images_loss = cross_entropy(logits.T, target_img.T, reduction="none")

        exps_loss_per_sample = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
        exps_loss = exps_loss_per_sample.mean()
        return exps_loss, 0, exps_loss
    # elif loss_mode == "sigmoid":

    elif loss_mode == "bleep":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        loss = contrastive(spot_embs, img_embs, temperature=1.0)
        return loss, 0, 0
    elif loss_mode == "bleep_01":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        loss = contrastive(spot_embs, img_embs, temperature=0.1)
        return loss, 0, 0
    elif loss_mode == "clip":
        temp = 1
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        logits = (spot_embs @ img_embs.T) / temp

        labels = torch.arange(logits.shape[0]).to(logits)
        spots_loss = F.cross_entropy(logits, labels.long())
        images_loss = F.cross_entropy(logits.T, labels.long())
        loss = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
        return loss.mean(), 0, 0
    elif loss_mode == "gene_only":
        temperature = 0.1

        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)

        logits = (img_embs @ img_embs.T) / temperature
        spots_similarity = spot_embs @ spot_embs.T

        target_spot = F.softmax(((spots_similarity) / 2) / temperature, dim=-1)
        spots_loss = cross_entropy(logits, target_spot, reduction="none")

        exps_loss = spots_loss.mean()
        return exps_loss, 0, 0
    elif loss_mode == "gene_cont":
        temperature = 0.1
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)

        logits = (img_embs @ spot_embs.T) / temperature
        spots_similarity = spot_embs @ spot_embs.T

        target_spot = F.softmax(((spots_similarity) / 2) / temperature, dim=-1)
        spots_loss = cross_entropy(logits, target_spot, reduction="none")

        exps_loss = spots_loss.mean()
        return exps_loss, 0, 0
    elif loss_mode == "bleep_inpat":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        loss = contrastive_inpat(spot_embs, img_embs, names, temperature=1.0)
        return loss, 0, 0


def multitask_loss(
    img_embs,
    spot_embs,
    img_label,
    gene_label,
    names,
    exps,
    loss_mode,
    rec,
    y,
    temperature=1.0,
):
    if loss_mode == "multi_task_sig":

        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        logits = (img_embs @ spot_embs.T) / temperature

        spots_similarity = spot_embs @ y.T
        target_spot = F.softmax(((spots_similarity) / 2) / temperature, dim=-1)

        # spots_loss = F.cross_entropy(logits, spots_similarity.long())
        # images_loss = F.cross_entropy(logits.T, spots_similarity.long())
        spots_loss = cross_entropy(logits, target_spot, reduction="none")
        spots_loss2 = cross_entropy(logits.T, target_spot.T, reduction="none")
        loss = (spots_loss + spots_loss2) / 2.0  # shape: (batch_size)

        return loss.mean(), 0, 0
    if loss_mode == "multi_task_sig_detach":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        images_similarity = img_embs @ img_embs.T
        spots_similarity = spot_embs @ y.T

        logits = (img_embs @ spot_embs.T.detach()) / temperature
        target_spot = F.softmax(((spots_similarity) / 2) / temperature, dim=-1)
        spots_loss = cross_entropy(logits, target_spot, reduction="none")

        logits = (img_embs.detach() @ spot_embs.T) / temperature
        target_img = F.softmax(((images_similarity) / 2) / temperature, dim=-1)
        images_loss = cross_entropy(logits.T, target_img.T, reduction="none")

        exps_loss_per_sample = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
        exps_loss = exps_loss_per_sample.mean()
        return exps_loss, 0, exps_loss
    if loss_mode == "multi_task_sig_rec":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        logits = (img_embs @ spot_embs.T) / temperature

        spots_similarity = spot_embs @ y.T
        target_spot = F.softmax(((spots_similarity) / 2) / temperature, dim=-1)

        # spots_loss = F.cross_entropy(logits, spots_similarity.long())
        # images_loss = F.cross_entropy(logits.T, spots_similarity.long())
        spots_loss = cross_entropy(logits, target_spot, reduction="none")
        spots_loss2 = cross_entropy(logits.T, target_spot.T, reduction="none")
        loss = (spots_loss + spots_loss2) / 2.0  # shape: (batch_size)

        rec_loss = F.mse_loss(exps, rec)

        return loss.mean() + rec_loss, 0, 0
    if loss_mode == "multi_task_trial":
        rec_loss = F.mse_loss(exps, rec)
        cls_loss = F.cross_entropy(y, gene_label)
        return rec_loss + cls_loss, 0, 0

    if loss_mode != "multi_task_rec_class":
        spot_embs = F.normalize(spot_embs, dim=-1)
        img_embs = F.normalize(img_embs, dim=-1)
        logits = (img_embs @ img_embs.T) / temperature

        pred_label = gene_label.argmax(1)
        sim = gene_label[:, pred_label]
        diag_elements = torch.diag(sim)
        weight = (1 - sim) * (1 - torch.eye(sim.size(0))).to(sim)
        logits = logits * weight
        labels = torch.arange(logits.shape[0]).to(logits)
        spots_loss = F.cross_entropy(logits, labels.long())
        images_loss = F.cross_entropy(logits.T, labels.long())
        loss = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
    else:
        loss = 0

    if loss_mode != "multi_task_class":
        rec_loss = F.mse_loss(exps, rec)
    else:
        rec_loss = 0

    if loss_mode != "multi_task_rec":
        cls_loss = F.cross_entropy(y, gene_label)
    else:
        cls_loss = 0

    return loss + cls_loss + rec_loss, cls_loss, rec_loss
