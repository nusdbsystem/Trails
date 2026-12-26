"""NTKCondNum: the condition number of the neural tangent kernel (the trainability term of TE-NAS).

Paper: "Neural Architecture Search on ImageNet in Four GPU Hours: A Theoretically Inspired Perspective"
       (TE-NAS; Chen, Gong and Wang, ICLR 2021).
Reference implementation: https://github.com/VITA-Group/TENAS (lib/procedures/ntk.py).
Only the condition number of the paper is computed, not its number of linear regions.

Steps:
    1. one forward pass on the mini-batch;
    2. f = sum over the examples of the output of the example's label, and one backward pass;
    3. the gradient of f for every example separately (autograd_hacks): grads, [batch, parameters];
    4. NTK = grads * grads^T, [batch, batch];
    5. the score is lambda_max / lambda_min of the NTK (100000 if it is NaN).
"""
import numpy as np
import torch
from torch import nn

from src.common.constant import Config
from src.filtering.metrics.autograd_hacks import add_hooks, compute_grad1
from src.filtering.metrics.base import Metric


class NTKCondNum(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        if space_name == Config.MLPSP:
            batch_size = batch_data["value"].shape[0]
        else:
            batch_size = batch_data.shape[0]

        add_hooks(arch)

        # 1. forward
        outputs = arch.forward(batch_data)

        # 2. backward of the summed outputs of the labels
        sum(outputs[torch.arange(batch_size), batch_labels]).backward()

        # 3. per-example gradients, one tensor [batch, parameters of the layer] per layer
        compute_grad1(arch, loss_type='sum')
        per_example_grads = [param.grad1.flatten(start_dim=1) for param in arch.parameters()
                             if hasattr(param, 'grad1')]

        del arch
        torch.cuda.empty_cache()

        # 4. NTK = grads * grads^T
        ntk = torch.zeros(batch_size, batch_size).to(device)
        for layer_grads in per_example_grads:
            ntk += torch.matmul(layer_grads, layer_grads.t())
        ntk = ntk.detach()
        del per_example_grads
        torch.cuda.empty_cache()

        # 5. the eigenvalues come in ascending order
        eigenvalues, _ = torch.linalg.eigh(ntk)
        score = np.nan_to_num((eigenvalues[-1] / eigenvalues[0]).item(), copy=True, nan=100000.0).item()

        del eigenvalues
        del ntk
        torch.cuda.empty_cache()
        return score
