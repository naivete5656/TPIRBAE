import torch.nn as nn


class Classifier(nn.Module):
    def __init__(self, emb_dim=1536, inter_dim=512, num_classes=6):
        super().__init__()
        self.fc = nn.Linear(emb_dim, num_classes)

    def forward(self, x):
        x = self.fc(x)
        return x
