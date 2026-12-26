"""SNIP: connection sensitivity.

Paper: "SNIP: Single-shot Network Pruning based on Connection Sensitivity" (Lee, Ajanthan and Torr, ICLR 2019).
Reference implementation: "Zero-Cost Proxies for Lightweight NAS" (Abdelfattah et al., ICLR 2021),
       https://github.com/SamsungLabs/zero-cost-nas (foresight/pruners/measures/snip.py).

Steps:
    1. give every convolution and linear layer a mask of ones, c, and compute with w * c instead of w;
    2. one forward and backward pass of the cross-entropy loss on the mini-batch: d loss / d c;
    3. the sensitivity of a connection is |d loss / d c|; the score is the sum over all connections.
"""
import types

import torch
import torch.nn.functional as F
from torch import nn

from src.filtering.metrics.base import Metric
from src.filtering.metrics.layer_utils import get_layer_metric_array


class SNIP(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        # 1. the layers compute with w * mask
        self._add_weight_masks(arch)

        # 2. gradients of the loss on the masks
        outputs = arch.forward(batch_data)
        loss = F.cross_entropy(outputs, batch_labels)
        loss.backward()

        # 3. |gradient| of every mask entry, summed
        def snip(layer):
            if layer.weight_mask.grad is not None:
                return torch.abs(layer.weight_mask.grad)
            else:
                return torch.zeros_like(layer.weight)

        sensitivities = get_layer_metric_array(arch, snip, "param")

        score = 0.
        for i in range(len(sensitivities)):
            score += sensitivities[i].detach().cpu().numpy().sum()
        return score

    @staticmethod
    def _add_weight_masks(arch: nn.Module) -> None:
        """Give each convolution and linear layer a trainable mask of ones and a forward pass that uses
        weight * mask; the weights themselves no longer take gradients."""

        def snip_forward_conv2d(self, x):
            return F.conv2d(x, self.weight * self.weight_mask, self.bias,
                            self.stride, self.padding, self.dilation, self.groups)

        def snip_forward_linear(self, x):
            return F.linear(x, self.weight * self.weight_mask, self.bias)

        for layer in arch.modules():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                layer.weight_mask = nn.Parameter(torch.ones_like(layer.weight))
                layer.weight.requires_grad = False

            if isinstance(layer, nn.Conv2d):
                layer.forward = types.MethodType(snip_forward_conv2d, layer)

            if isinstance(layer, nn.Linear):
                layer.forward = types.MethodType(snip_forward_linear, layer)
