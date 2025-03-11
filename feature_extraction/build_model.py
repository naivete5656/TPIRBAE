from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights, resnet18, ResNet18_Weights

# import timm
# from timm.data import resolve_data_config
# from timm.data.transforms_factory import create_transform

# from conch.open_clip_custom import create_model_from_pretrained

import _init_paths

from models import TraingCLIPModel, TraingTransCLIPModel
from models.modules import load_model_weights
from lightning_utils import load_config


def default_transform():
    transform = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return transform


def build_model(args):

    if args.method == "resnet50":
        resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
        resnet.fc = nn.Identity()
    elif args.method == "resnet18":
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        resnet.fc = nn.Identity()
    elif args.method == "resnet_wsi":
        resnet = load_model_weights("weights/tenpercent_resnet18.ckpt")
        resnet.fc = nn.Identity()
    elif args.method == "resnet18_scratch":
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
    model = resnet
    transform = default_transform()

    return model, transform


def build_clip_model(args, fold, exp_id):
    if args.option is not None:
        method, model = Path(args.run_name).stem.split("-")
        method = method + "_" + args.option
        args.run_name = "-".join([method, model])

    if fold is None:
        ckpt_path = f"ckpts/exps/{args.run_name}{exp_id}/{args.run_name}.ckpt"
    else:
        ckpt_path = f"ckpts/exps/{args.run_name}{exp_id}/{fold}-{args.run_name}.ckpt"

    if not Path(ckpt_path).exists():
        if args.epoch == "":
            if fold is None:
                ckpt_path = (
                    f"ckpts/exps/{args.run_name}{exp_id}/{args.run_name}-epoch=04.ckpt"
                )
            else:
                ckpt_path = f"ckpts/exps/{args.run_name}{exp_id}/{fold}-{args.run_name}-epoch=04.ckpt"
        else:
            if fold is None:
                ckpt_path = f"ckpts/exps/{args.run_name}{exp_id}/{args.run_name}-epoch={args.epoch}.ckpt"
            else:
                ckpt_path = f"ckpts/exps/{args.run_name}{exp_id}/{fold}-{args.run_name}-epoch={args.epoch}.ckpt"

    model = eval(args.trainer).load_from_checkpoint(ckpt_path)
    # model.forward = model.encode_img
    # model.forward = model.encode_img.__get__(model, model.__class__)

    transform = default_transform()
    return model, transform
