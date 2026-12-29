"""
Python version of random_forest_batch_cricket.cu.

5 trees of depth 3, 10 features, seed 42, batch sizes 32 to 512. Forward pass and MSE loss, no
training; 50 timed iterations plus one warm-up. Prediction = mean of the trees.

    python random_forest_batch_shim.py --host SERVER_IP         through the shim, all batch sizes
    python random_forest_batch_shim.py --host SERVER_IP 32      one batch size
    python random_forest_batch_shim.py                          directly on this machine's GPU
"""
import torch
import torch.nn as nn
from tree_common import Tree, run

TREES = 5


class RandomForest(nn.Module):
    def __init__(self):
        super().__init__()
        self.trees = nn.ModuleList([Tree(1.0) for _ in range(TREES)])

    def forward(self, x):
        return torch.stack([tree(x) for tree in self.trees]).mean(dim=0)


run("Random Forest", RandomForest)
