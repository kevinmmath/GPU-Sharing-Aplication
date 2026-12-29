"""
Python version of xgboost_batch_cricket.cu.

10 trees of depth 3, 10 features, learning rate 0.3, base score 0, seed 42, batch sizes 32 to 512.
Forward pass and MSE loss, no training; 50 timed iterations plus one warm-up.
Prediction = base score + learning rate * sum of the trees.

    python xgboost_batch_shim.py --host SERVER_IP         through the shim, all batch sizes
    python xgboost_batch_shim.py --host SERVER_IP 32      one batch size
    python xgboost_batch_shim.py                          directly on this machine's GPU
"""
import torch
import torch.nn as nn
from tree_common import Tree, run

TREES, TREE_LR = 10, 0.3


class XGBoost(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("base", torch.zeros(1))
        self.trees = nn.ModuleList([Tree(0.1) for _ in range(TREES)])

    def forward(self, x):
        pred = self.base.expand(x.size(0), 1)
        for tree in self.trees:
            pred = pred + TREE_LR * tree(x)
        return pred


run("XGBoost", XGBoost)
