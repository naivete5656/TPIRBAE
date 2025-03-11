import os

import wget

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights, resnet18, ResNet18_Weights


class ProjectionHead(nn.Module):
    def __init__(
        self,
        emb_dim,
        proj_dim=256,
        dropout=0.1,
    ):
        super().__init__()
        self.projection = nn.Linear(emb_dim, proj_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(proj_dim, proj_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(proj_dim)

    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        x = self.layer_norm(x)
        return x


def load_model_weights(path: str):
    """Load pretrained ResNet18 model without final fc layer.

    Args:
        path (str): path_for_pretrained_weight

    Returns:
        torchvision.models.resnet.ResNet: ResNet model with pretrained weight
    """

    resnet = resnet18(weights=None)

    ckpt_dir = "./weights"
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = f"{ckpt_dir}/tenpercent_resnet18.ckpt"

    # prepare the checkpoint
    if not os.path.exists(ckpt_path):
        ckpt_url = "https://github.com/ozanciga/self-supervised-histopathology/releases/download/tenpercent/tenpercent_resnet18.ckpt"
        wget.download(ckpt_url, out=ckpt_dir)

    state = torch.load(path)
    state_dict = state["state_dict"]
    for key in list(state_dict.keys()):
        state_dict[key.replace("model.", "").replace("resnet.", "")] = state_dict.pop(
            key
        )

    model_dict = resnet.state_dict()
    state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
    if state_dict == {}:
        print("No weight could be loaded..")
    model_dict.update(state_dict)
    resnet.load_state_dict(model_dict)
    resnet.fc = nn.Identity()

    return resnet


class Adapter(nn.Module):
    def __init__(self, c_in, reduction=4):
        super(Adapter, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(c_in, c_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_in // reduction, c_in, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.fc(x)
        return x


class ImageEncoder(nn.Module):
    """
    Encode images to a fixed size vector
    """

    def __init__(self, model_name="resnet18", trainable=True):
        super().__init__()

        if model_name == "resnet50":
            resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
            resnet.fc = nn.Identity()
            self.img_encoder = resnet
        elif model_name == "resnet18":
            resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
            resnet.fc = nn.Identity()
            self.img_encoder = resnet
        elif model_name == "resnet_wsi":
            resnet = load_model_weights("weights/tenpercent_resnet18.ckpt")
            resnet.fc = nn.Identity()
            self.img_encoder = resnet
        elif model_name == "gigapath":
            import timm

            self.img_encoder = timm.create_model(
                "hf_hub:prov-gigapath/prov-gigapath", pretrained=True
            )

        for p in self.img_encoder.parameters():
            p.requires_grad = trainable

    def forward(self, x):
        return self.img_encoder(x)


class MulModel(nn.Module):
    def __init__(self, emb_dim=1536, inter_dim=512):
        super().__init__()
        self.adapter = nn.Linear(emb_dim, inter_dim)
        self.layer_norm = nn.LayerNorm(inter_dim)

    def forward(self, x, train=False):
        x = F.relu(self.adapter(x))
        x = self.layer_norm(x)
        return x


FeatureDim = {"resnet50": 2048, "gigapath": 1536}


class CLIPModel(nn.Module):
    def __init__(
        self,
        backbone="resnet18",
        image_embedding=2048,
        spot_embedding=2048,
        proj_dim=256,
        trainable=True,
    ):
        super().__init__()
        self.trainable = trainable
        self.image_encoder = ImageEncoder(backbone, trainable=trainable)
        # self.feature = MulModel(FeatureDim[backbone], image_embedding)
        self.img_adapter = Adapter(FeatureDim[backbone], 4)
        self.image_projection = ProjectionHead(
            emb_dim=image_embedding, proj_dim=proj_dim
        )  # aka the input dim, 2048 for resnet50

        # self.spot_encoder = nn.Sequential(
        #     nn.Linear(spot_embedding, 512, bias=False),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(512, 512),
        #     nn.ReLU(inplace=True),
        # )
        # # self.spot_adapter = Adapter(512, 4)
        # self.spot_projection = ProjectionHead(emb_dim=512)  # 3467 shared hvgs
        self.spot_projection = ProjectionHead(
            emb_dim=spot_embedding
        )  # 3467 shared hvgs

        self.multi_task = False
        self.backbone = backbone

        self.ratio = 0.6

    def forward(self, wsis, spots):
        # Getting Image and spot Features
        image_embeddings = self.encode_image(wsis)

        # Getting Image and Spot Embeddings (with same dimension)
        spot_embeddings = self.encode_spot(spots)

        if self.multi_task:
            rec = self.gene_reconstruction(image_embeddings)
            if "multi_task_sig" in self.loss_mode:
                spot_embeddings = F.normalize(spot_embeddings, dim=-1)
                y = self.classifier(spot_embeddings)
            else:
                y = self.classifier(image_embeddings)
            return image_embeddings, spot_embeddings, rec, y
        return image_embeddings, spot_embeddings

    def encode_image(self, wsis):
        image_features = self.image_encoder(wsis)

        # image_embeddings = self.feature(image_features)
        if self.trainable:
            image_embeddings = image_features
            image_embeddings = self.image_projection(image_embeddings)

        else:
            x = self.img_adapter(image_features)
            image_embeddings = self.ratio * x + (1 - self.ratio) * image_features
            image_embeddings = self.image_projection(image_embeddings)

        return image_embeddings

    def encode_spot(self, spots):
        # spot_features = self.spot_encoder(spots)
        # x = self.spot_adapter(spot_features)
        # spot_features = self.ratio * x + (1 - self.ratio) * spot_features
        # spot_embeddings = self.spot_projection(spot_features)
        spot_embeddings = self.spot_projection(spots)

        return spot_embeddings

    def add_multi_task_branch(self, loss_mode):
        self.multi_task = True
        self.loss_mode = loss_mode

        # if "multi_task_sig" in loss_mode:
        #     self.classifier = nn.Sequential(
        #         nn.Linear(512, 256), nn.Sigmoid()
        #     )  # 線形層  # シグモイド関数
        # else:
        #     self.classifier = nn.Linear(FeatureDim[self.backbone], 6)
        # self.gene_reconstruction = nn.Linear(FeatureDim[self.backbone], 30)
        if "multi_task_sig" in loss_mode:
            self.classifier = nn.Sequential(
                nn.Linear(256, 256), nn.Sigmoid()
            )  # 線形層  # シグモイド関数
        else:
            self.classifier = nn.Linear(256, 6)
        self.gene_reconstruction = nn.Linear(256, 30)


if __name__ == "__main__":
    model = CLIPModel("gigapath", 2048, 250, 256, trainable=False)

    y = model(torch.randn(2, 3, 128, 128), torch.randn(2, 250))
