"""Locked-layer MLP used for each seed of the B4 ensemble."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def locked_layer_mlp(input_dim: int) -> nn.Sequential:
    hidden = 1024 if input_dim <= 3600 else 960
    return nn.Sequential(
        nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.35),
        nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.25), nn.Linear(256, 1),
    )


def mlp_parameter_count(input_dim: int) -> int:
    # Build only the parameter shapes so that counting cannot consume a training RNG draw.
    with torch.device("meta"):
        model = locked_layer_mlp(input_dim)
    return sum(parameter.numel() for parameter in model.parameters())


def train_locked_layer_mlp(features, labels, seed=42, epochs=18):
    """Train one B4 head with the shared formal and development fit budget."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = locked_layer_mlp(features.shape[1]).to(features.device)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-2)
    xf, yf = features.float(), labels.float()
    batch_size = 256
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xf), device=features.device)
        for start in range(0, len(xf), batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(xf[idx]).squeeze(-1), yf[idx])
            loss.backward()
            opt.step()
    return net.eval()
