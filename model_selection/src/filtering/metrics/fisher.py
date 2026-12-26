"""Fisher: the Fisher information of the channels.

Paper: "Faster gaze prediction with dense networks and Fisher pruning" (Theis, Korshunova, Tejani and
       Huszár, 2018).
Reference implementation: "Zero-Cost Proxies for Lightweight NAS" (Abdelfattah et al., ICLR 2021),
       https://github.com/SamsungLabs/zero-cost-nas (foresight/pruners/measures/fisher.py).

Steps:
    1. every convolution and linear layer keeps its output (activation) a, through an identity operation
       placed after it;
    2. one forward and backward pass of the cross-entropy loss on the mini-batch; the backward hook of the
       identity operation sees g = d loss / d a;
    3. per output channel: 0.5 * mean over the examples of ( sum over the positions of a * g )^2;
    4. the value of a channel is given to each of its weights, and the score is the sum over all weights.
"""
import types

import torch
import torch.nn.functional as F
from torch import nn

from src.filtering.metrics.base import Metric
from src.filtering.metrics.layer_utils import get_layer_metric_array, reshape_elements


class Fisher(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        mode = "channel"  # the Fisher information is defined per channel, not per weight

        # 1. the layers keep their activations and compute the Fisher information in the backward pass
        self._add_fisher_hooks(arch)

        # 2. forward and backward
        outputs = arch(batch_data)
        loss = F.cross_entropy(outputs, batch_labels)
        loss.backward()

        # 3. the Fisher information of each channel
        def fisher(layer):
            if layer.fisher is not None:
                return torch.abs(layer.fisher.detach())
            else:
                return torch.zeros(layer.weight.shape[0])  # one value per channel

        per_channel = get_layer_metric_array(arch, fisher, mode)

        # 4. given to every weight of the channel, and summed
        shapes = get_layer_metric_array(arch, lambda l: l.weight.shape[1:], mode)
        per_weight = reshape_elements(per_channel, shapes, device)

        score = 0.
        for i in range(len(per_weight)):
            score += per_weight[i].detach().cpu().numpy().sum()
        return score

    @staticmethod
    def _add_fisher_hooks(arch: nn.Module) -> None:
        """Replace the forward pass of each convolution and linear layer by one that keeps the output, and
        register the backward hook that accumulates the Fisher information in `layer.fisher`."""

        def fisher_forward_conv2d(self, x):
            x = F.conv2d(x, self.weight, self.bias, self.stride,
                         self.padding, self.dilation, self.groups)
            # the output passes through the hooked identity operation and is kept
            self.act = self.dummy(x)
            return self.act

        def fisher_forward_linear(self, x):
            x = F.linear(x, self.weight, self.bias)
            self.act = self.dummy(x)
            return self.act

        for layer in arch.modules():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                layer.fisher = None
                layer.act = 0.
                layer.dummy = nn.Identity()

                if isinstance(layer, nn.Conv2d):
                    layer.forward = types.MethodType(fisher_forward_conv2d, layer)
                if isinstance(layer, nn.Linear):
                    layer.forward = types.MethodType(fisher_forward_linear, layer)

                def hook_factory(layer):
                    def hook(module, grad_input, grad_output):
                        act = layer.act.detach()
                        grad = grad_output[0].detach()
                        if len(act.shape) > 2:
                            g_nk = torch.sum((act * grad), list(range(2, len(act.shape))))
                        else:
                            g_nk = act * grad
                        del_k = g_nk.pow(2).mean(0).mul(0.5)
                        if layer.fisher is None:
                            layer.fisher = del_k
                        else:
                            layer.fisher += del_k
                        # Without this, memory leaks: https://discuss.pytorch.org/t/
                        # memory-leak-when-using-forward-hook-and-backward-hook-simultaneously/27555
                        del layer.act

                    return hook

                layer.dummy.register_full_backward_hook(hook_factory(layer))
