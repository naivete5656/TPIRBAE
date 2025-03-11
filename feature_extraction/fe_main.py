import argparse
from pathlib import Path

import anndata as ad
from tqdm import tqdm
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

import torch
from torch.utils.data import DataLoader

from dataset import PatchGeneration
from build_model import build_model
from visualize_feat import load_dataset, visualize_adata


def feat_ext(args):
    save_path = f"{args.save_dir}/{args.method}/{run_name}/feat"
    Path(save_path).mkdir(parents=True, exist_ok=True)

    model, transform = build_model(args)

    model = model.to("cuda")
    model.eval()

    dataset = PatchGeneration(transform, args)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    with torch.no_grad():
        for img_pos, patches, name in tqdm(dataloader):
            patches = patches[0].to("cuda")
            if args.method == "conch":
                patch_emb = model.encode_image(
                    patches, proj_contrast=False, normalize=False
                )
            else:
                patch_emb = model(patches)

            torch.save(patch_emb, f"{save_path}/{name[0]}.pt")

    return save_path


def get_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proc_dir", type=str, default="data/processed/her2st")
    parser.add_argument("--save_dir", type=str, default="outputs/feat_ext")
    parser.add_argument("--method", type=str, default="resnet50")
    parser.add_argument("--vis_result", action="store_false")
    parser.add_argument("--wo_fold", action="store_false")
    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = get_parse()

    run_name = "scratch"
    save_path = f"{args.save_dir}/{args.method}/{run_name}/feat"

    # save_path = feat_ext(args)

    if args.vis_result:
        adata = load_dataset(args, save_path)
        visualize_adata(adata, Path(save_path).parent)
