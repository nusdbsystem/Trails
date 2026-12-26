"""GradNorm: the norm of the gradients at initialization.

Paper: "Keep the Gradients Flowing: Using Gradient Flow to Study Sparse Network Optimization"
       (Tessera, Hooker and Rosman, 2021).
Reference implementation: "Zero-Cost Proxies for Lightweight NAS" (Abdelfattah et al., ICLR 2021),
       https://github.com/SamsungLabs/zero-cost-nas (foresight/pruners/measures/grad_norm.py).

Steps:
    1. one forward and backward pass of the cross-entropy loss on the mini-batch: grad_w = d loss / d w;
    2. for every convolution and linear layer, the L2 norm of grad_w;
    3. the score is the sum of these norms.
"""
import torch
import torch.nn.functional as F
from torch import nn

from src.filtering.metrics.base import Metric
from src.filtering.metrics.layer_utils import get_layer_metric_array


class GradNorm(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        # 1. gradients of the loss
        outputs = arch(batch_data)
        loss = F.cross_entropy(outputs, batch_labels)
        loss.backward()

        # 2. the norm of the gradient of each layer
        grad_norms = get_layer_metric_array(
            arch,
            lambda l: l.weight.grad.norm() if l.weight.grad is not None else torch.zeros_like(l.weight),
            mode='param')

        # 3. summed over the layers
        score = 0.
        for i in range(len(grad_norms)):
            score += grad_norms[i].detach().cpu().numpy().sum()
        return score
