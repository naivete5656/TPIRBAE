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
    model, transform = build_clip_model(args, fold)

    save_path = f"outputs/feat_ext/test/feat-{fold}"
    Path(save_path).mkdir(parents=True, exist_ok=True)

    model = model.to("cuda")
    model.eval()

    dataset = PatchGeneration(transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    with torch.no_grad():
        for img_pos, patches, name in tqdm(dataloader):
            patches = torch.stack(patches)[:, 0].to("cuda")
            patch_emb = model.encode_image(patches)
            patch_emb = patch_emb.detach().cpu()
            torch.save(patch_emb, f"{save_path}/{name[0]}.pt")
    return save_path


def get_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="her2st")
    parser.add_argument("--trainer", type=str, default="TraingTransCLIPModel")
    parser.add_argument("--wo_fold", action="store_false")
    parser.add_argument(
        "--run_name", type=str, default="scanvi_full_clf_weight-resnet50"
    )
    parser.add_argument("--option", type=str, default=None)
    parser.add_argument("--epoch", type=int, default=9)

    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = get_parse()

    if args.epoch == -1:
        args.epoch = ""
    else:
        args.epoch = f"{args.epoch:02d}"

    save_path = feat_ext(args, 1)
    adata = load_dataset(args.dataset, save_path)
    visualize_adata(adata, Path(save_path).parent, f"-0")
