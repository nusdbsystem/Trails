"""WeightNorm: the norm of the weights at initialization. A baseline without a paper of its own; it needs
no data and no forward pass.

Steps:
    1. for every convolution and linear layer, the L2 norm of its weights;
    2. the score is the sum of these norms.
"""
import torch
from torch import nn

from src.filtering.metrics.base import Metric
from src.filtering.metrics.layer_utils import get_layer_metric_array


class WeightNorm(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        weight_norms = get_layer_metric_array(arch, lambda l: l.weight.norm(), mode="param")

        score = 0.
        for i in range(len(weight_norms)):
            score += weight_norms[i].detach().cpu().numpy().sum()
        return score
