"""Plain: the sum of weight times gradient at initialization.

Reference implementation: "Zero-Cost Proxies for Lightweight NAS" (Abdelfattah et al., ICLR 2021),
       https://github.com/SamsungLabs/zero-cost-nas (foresight/pruners/measures/plain.py).

Steps:
    1. one forward and backward pass of the cross-entropy loss on the mini-batch: grad_w = d loss / d w;
    2. for every convolution and linear layer, grad_w * w, element by element;
    3. the score is the sum of all elements.
"""
import torch
import torch.nn.functional as F
from torch import nn

from src.filtering.metrics.base import Metric
from src.filtering.metrics.layer_utils import get_layer_metric_array


class GradPlain(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        # 1. gradients of the loss
        outputs = arch(batch_data)
        loss = F.cross_entropy(outputs, batch_labels)
        loss.backward()

        # 2. gradient times weight, per layer
        def plain(layer):
            if layer.weight.grad is not None:
                return layer.weight.grad * layer.weight
            else:
                return torch.zeros_like(layer.weight)

        per_layer = get_layer_metric_array(arch, plain, "param")

        # 3. summed over all weights
        score = 0.
        for i in range(len(per_layer)):
            score += per_layer[i].detach().cpu().numpy().sum()
        return score
