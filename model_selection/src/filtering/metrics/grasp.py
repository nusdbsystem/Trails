"""GraSP: gradient signal preservation.

Paper: "Picking Winning Tickets Before Training by Preserving Gradient Flow" (Wang, Zhang and Grosse,
       ICLR 2020).
Reference implementation: "Zero-Cost Proxies for Lightweight NAS" (Abdelfattah et al., ICLR 2021),
       https://github.com/SamsungLabs/zero-cost-nas (foresight/pruners/measures/grasp.py).

Steps:
    1. a first forward pass of the cross-entropy loss: g = d loss / d w, taken as a constant;
    2. a second forward pass that keeps the graph: z = sum( g * d loss / d w ); its backward pass gives the
       Hessian-vector product H g = d z / d w, without building the Hessian;
    3. for every convolution and linear layer, -w * H g;
    4. the score is the sum over all weights.

Sign: the GraSP code keeps the weights with the lowest values, while a metric here must be higher for better
models; the reference implementation found accuracy to fall with w * H g and so keeps the minus sign.
"""
import torch
import torch.nn.functional as F
from torch import autograd, nn

from src.filtering.metrics.base import Metric
from src.filtering.metrics.layer_utils import get_layer_metric_array


class GraSP(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        T = 1  # temperature of the outputs
        num_iters = 1  # passes that accumulate g; with one mini-batch, one pass

        weights = []
        for layer in arch.modules():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                weights.append(layer.weight)
                layer.weight.requires_grad_(True)

        # 1. g = d loss / d w
        grad_w = None
        for _ in range(num_iters):
            outputs = arch.forward(batch_data) / T
            loss = F.cross_entropy(outputs, batch_labels)
            grad_w_p = autograd.grad(loss, weights, allow_unused=True)
            if grad_w is None:
                grad_w = list(grad_w_p)
            else:
                for idx in range(len(grad_w)):
                    grad_w[idx] += grad_w_p[idx]

        # 2. z = sum( g * d loss / d w ), then H g = d z / d w
        outputs = arch.forward(batch_data) / T
        loss = F.cross_entropy(outputs, batch_labels)
        grad_f = autograd.grad(loss, weights, create_graph=True, allow_unused=True)

        z, count = 0, 0
        for layer in arch.modules():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                if grad_w[count] is not None:
                    z += (grad_w[count].data * grad_f[count]).sum()
                count += 1
        z.backward()

        # 3. -w * H g per layer
        def grasp(layer):
            if layer.weight.grad is not None:
                return -layer.weight.data * layer.weight.grad
            else:
                return torch.zeros_like(layer.weight)

        per_layer = get_layer_metric_array(arch, grasp, "param")

        # 4. summed over all weights
        score = 0.
        for i in range(len(per_layer)):
            score += per_layer[i].detach().cpu().numpy().sum()
        return score
