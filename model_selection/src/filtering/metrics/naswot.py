"""NASWOT: the log-determinant of the kernel of the ReLU activation patterns.

Paper: "Neural Architecture Search without Training" (Mellor, Turner, Storkey and Crowley, ICML 2021).
Reference implementation: https://github.com/BayesWatch/nas-without-training (score_networks.py).

Steps:
    1. one forward pass on the mini-batch; at every ReLU, each example gives a binary code:
       1 where the input of the ReLU is positive, 0 elsewhere;
    2. K[i, j] = number of positions where the codes of examples i and j agree, summed over the ReLUs
       (N_A minus their Hamming distance);
    3. the score is log|det K|.

The score grows with the size of the mini-batch, so scores are comparable only for the same size.
"""
import numpy as np
import torch
from torch import nn

from src.common.constant import Config
from src.filtering.metrics.base import Metric


class NASWOT(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:

        def counting_forward_hook(module, inp, out):
            """Add the agreements of the binary codes at this ReLU to arch.K."""
            if isinstance(inp, tuple):
                inp = inp[0]
            inp = inp.view(inp.size(0), -1)  # [batch, units]
            x = (inp > 0).float()  # the binary code of every example
            K = x @ x.t()  # positions where both codes are 1
            K2 = (1. - x) @ (1. - x.t())  # positions where both codes are 0
            arch.K = arch.K + K.cpu().numpy() + K2.cpu().numpy()

        if space_name == Config.MLPSP:
            arch.K = np.zeros((batch_data["id"].shape[0], batch_data["id"].shape[0]))
        else:
            arch.K = np.zeros((batch_data.shape[0], batch_data.shape[0]))
            batch_data = batch_data.to(device)

        # 1. and 2. the hooks fill arch.K during the forward pass
        for name, module in arch.named_modules():
            if 'ReLU' in str(type(module)):
                module.register_forward_hook(counting_forward_hook)
        arch(batch_data)

        # 3. log|det K|
        _, log_det = np.linalg.slogdet(arch.K)
        return log_det
