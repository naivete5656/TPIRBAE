import argparse
from pathlib import Path

from tqdm import tqdm
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

import torch
from torch.utils.data import DataLoader

from dataset import PatchGeneration
from build_model import build_clip_model
from visualize_feat import load_dataset, visualize_adata


def feat_ext(args, fold):
    if args.exp_id is not None:
        exp_id = f"/{args.exp_id}"
    else:
        exp_id = ""

    model, transform = build_clip_model(args, fold, exp_id)

    method_name, model_name = args.run_name.split("-")
    if fold is not None:
        save_path = f"outputs/feat_ext/{model_name}/{method_name}{args.epoch}{exp_id}/feat-{fold}"
    else:
        save_path = (
            f"outputs/feat_ext/{model_name}/{method_name}{args.epoch}{exp_id}/feat"
        )
    Path(save_path).mkdir(parents=True, exist_ok=True)

    model = model.to("cuda")
    model.eval()

    dataset = PatchGeneration(transform, args)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    with torch.no_grad():
        for img_pos, patches, name in tqdm(dataloader):
            patches = patches[0].to("cuda")
            patch_emb = model.encode_image(patches)
            patch_emb = patch_emb.detach().cpu()
            torch.save(patch_emb, f"{save_path}/{name[0]}.pt")
    return save_path


def get_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="her2st")
    parser.add_argument("--proc_dir", type=str, default="data/processed/her2st")
    parser.add_argument("--run_name", type=str, default="clip-resnet50")
    parser.add_argument("--trainer", type=str, default="TraingCLIPModel")
    parser.add_argument("--wo_fold", action="store_false")
    parser.add_argument("--exp_id", type=int, default=0)
    parser.add_argument("--epoch", type=int, default=4)
    parser.add_argument("--option", type=str, default=None)

    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = get_parse()

    if args.epoch == -1:
        args.epoch = ""
    else:
        args.epoch = f"{args.epoch:02d}"

    if args.wo_fold:
        save_path = feat_ext(args, None)
        adata = load_dataset(args.dataset, save_path)
        visualize_adata(adata, Path(save_path).parent, f"")
    else:
        run_name = args.run_name
        for fold in range(7):
            args.run_name = run_name
            save_path = feat_ext(args, fold)
            adata = load_dataset(args, save_path)
            visualize_adata(adata, Path(save_path).parent, f"-{fold}")
