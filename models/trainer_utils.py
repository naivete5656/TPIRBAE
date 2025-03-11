from pathlib import Path
from collections import OrderedDict
import math

import numpy as np
from scipy.stats import pearsonr, spearmanr

import torch


def make_dirs(save_path, key_names, patients):
    for pat in patients:
        for key_name in key_names:
            if key_name != "patients":
                Path(f"{save_path}/{pat}/{key_name}").mkdir(parents=True, exist_ok=True)


def save_results(save_path, outputs, key_names):
    for idx, output in enumerate(outputs):
        pat = output["patients"]
        for key_name in key_names:
            preds = output[key_name]
            if key_name == "position":
                np.save(
                    f"{save_path}/{pat}/{key_name}/{idx}.npy", preds.cpu()[0].numpy()
                )
            elif key_name == "mask":
                np.save(
                    f"{save_path}/{pat}/{key_name}/{idx}_omics.npy",
                    preds["omics"].cpu()[0].numpy(),
                )
                np.save(
                    f"{save_path}/{pat}/{key_name}/{idx}_img.npy",
                    preds["img"].cpu()[0].numpy(),
                )
            elif key_name != "patients":
                np.save(
                    f"{save_path}/{pat}/{key_name}/{idx}.npy", preds.transpose(1, 0)
                )

        avg_mse = torch.stack([x["MSE"] for x in outputs]).nanmean()
        avg_mae = torch.stack([x["MAE"] for x in outputs]).nanmean()
        avg_corr = torch.stack([x["corr"] for x in outputs]).nanmean(0)
        avg_spcorr = torch.stack([x["spcorr"] for x in outputs]).nanmean(0)

        torch.save(avg_mse.cpu(), f"{save_path}/{pat}/MSE")
        torch.save(avg_mae.cpu(), f"{save_path}/{pat}/MSE")
        torch.save(avg_corr.cpu(), f"{save_path}/{pat}/R")
        torch.save(avg_spcorr.cpu(), f"{save_path}/{pat}/SR")

    return avg_mse, avg_corr


def remap_checkpoint_keys(ckpt):
    new_ckpt = OrderedDict()
    for k, v in ckpt.items():
        if "decoder" in k:
            # print(f"Removing key {k} from pretrained checkpoint")
            continue
        if k.startswith("encoder"):
            k = ".".join(k.split(".")[1:])  # remove encoder in the name
        if k.endswith("kernel"):
            k = ".".join(k.split(".")[:-1])  # remove kernel in the name
            new_k = k + ".weight"
            if len(v.shape) == 3:  # resahpe standard convolution
                kv, in_dim, out_dim = v.shape
                ks = int(math.sqrt(kv))
                new_ckpt[new_k] = (
                    v.permute(2, 1, 0).reshape(out_dim, in_dim, ks, ks).transpose(3, 2)
                )
            elif len(v.shape) == 2:  # reshape depthwise convolution
                kv, dim = v.shape
                ks = int(math.sqrt(kv))
                new_ckpt[new_k] = (
                    v.permute(1, 0).reshape(dim, 1, ks, ks).transpose(3, 2)
                )
            continue
        elif "ln" in k or "linear" in k:
            k = k.split(".")
            k.pop(-2)  # remove ln and linear in the name
            new_k = ".".join(k)
        else:
            new_k = k
        new_ckpt[new_k] = v

    # reshape grn affine parameters and biases
    for k, v in new_ckpt.items():
        if k.endswith("bias") and len(v.shape) != 1:
            new_ckpt[k] = v.reshape(-1)
        elif "grn" in k:
            new_ckpt[k] = v.unsqueeze(0).unsqueeze(1)
    return new_ckpt


def calculate_corr(pred, exp):
    r = []
    for g in range(pred.shape[0]):
        r.append(pearsonr(pred[g], exp[g])[0])
    rr = torch.Tensor(r)

    sr = []
    for g in range(pred.shape[0]):
        sr.append(spearmanr(pred[g], exp[g])[0])
    sr = torch.Tensor(sr)

    return rr, sr

