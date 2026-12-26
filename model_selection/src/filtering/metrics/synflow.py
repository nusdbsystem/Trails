"""SynFlow: synaptic flow.

Paper: "Pruning neural networks without any data by iteratively conserving synaptic flow"
       (Tanaka, Kunin, Yamins and Ganguli, NeurIPS 2020).
Reference implementation: "Zero-Cost Proxies for Lightweight NAS" (Abdelfattah et al., ICLR 2021),
       https://github.com/SamsungLabs/zero-cost-nas (foresight/pruners/measures/synflow.py).

Steps:
    1. replace every parameter by its absolute value (and remember the signs);
    2. one forward pass on an input of all ones, in double precision; with only linear and convolution layers
       the output is the product of the |weights| along every path;
    3. R = sum(output), and one backward pass: d R / d w;
    4. for every convolution and linear layer, |w * d R / d w|;
    5. the score is the sum over all weights; then the signs and single precision are put back.

The metric uses no data and no labels: the caller passes the all-ones input as `batch_data`. The model must
have no batch normalization (the caller builds it without). For the MLP search space the all-ones input is an
embedding, and the model is entered after its embedding layer (`forward_wo_embedding`).
"""
import torch
from torch import nn

from src.common.constant import Config
from src.filtering.metrics.base import Metric
from src.filtering.metrics.layer_utils import get_layer_metric_array


class SynFlow(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:

        @torch.no_grad()
        def linearize(net):
            signs = {}
            for name, param in net.state_dict().items():
                signs[name] = torch.sign(param)
                param.abs_()
            return signs

        @torch.no_grad()
        def nonlinearize(net, signs):
            for name, param in net.state_dict().items():
                if 'weight_mask' not in name:
                    param.mul_(signs[name])

        # the part of the model that the metric is computed on: the MLP without its embedding layer
        is_mlp = space_name == Config.MLPSP
        net = arch.mlp if is_mlp else arch

        # 1. absolute values, double precision
        signs = linearize(net)
        net.double()

        # 2. forward on the all-ones input
        if is_mlp:
            output = arch.forward_wo_embedding(batch_data.double())
        else:
            output = arch.forward(batch_data.double())

        # 3. R = sum(output)
        torch.sum(output).backward()

        # 4. |w * dR/dw| per layer
        def synflow(layer):
            if layer.weight.grad is not None:
                return torch.abs(layer.weight * layer.weight.grad)
            else:
                return torch.zeros_like(layer.weight)

        per_layer = get_layer_metric_array(arch, synflow, "param")

        # 5. put the signs back, sum, and return to single precision
        nonlinearize(net, signs)
        score = sum([grad.sum() for grad in per_layer])
        if is_mlp:
            arch.mlp = arch.mlp.float()
        else:
            arch.float()
        return score
