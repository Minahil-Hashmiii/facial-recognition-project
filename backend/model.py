import torch
import torch.nn as nn
import torch.nn.functional as F

class EmbeddingNet(nn.Module):
    """A small CNN trained from scratch to produce L2-normalized face embeddings."""
    def __init__(self, embedding_dim=128, input_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1),
            nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(192, embedding_dim)

    def forward(self, x):
        x = self.features(x).flatten(1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)

def triplet_loss(anchor, positive, negative, margin=0.3):
    """Own triplet loss: max(d(a,p) - d(a,n) + margin, 0)."""
    d_ap = torch.linalg.vector_norm(anchor - positive, ord=2, dim=1)
    d_an = torch.linalg.vector_norm(anchor - negative, ord=2, dim=1)
    return torch.relu(d_ap - d_an + margin).mean()
