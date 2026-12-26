"""NTKTraceApprox: the trace norm of the neural tangent kernel, approximated with the gradient of the loss.

Paper: "NASI: Label- and Data-agnostic Neural Architecture Search at Initialization"
       (Shu, Cai, Dai, Ooi and Low, ICLR 2022), which approximates
           ||NTK(A)||_tr  by  the sum over the mini-batch of || d loss / d theta(A) ||^2.

Steps:
    1. one forward pass on the mini-batch and the cross-entropy loss;
    2. the gradient of the loss on the parameters (the embedding layer is left out);
    3. the score is the mean over the parameter tensors of their squared gradient norm. The regularization
       of the paper, - mu * relu(. - gap), is switched off (mu = 0, gap = 0).
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd import grad

from src.filtering.metrics.base import Metric


class NTKTraceApprox(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        mu = 0
        gap = 0

        model_params = [p for n, p in arch.named_parameters() if p is not None and "embedding" not in str(n)]

        # 1. forward and loss
        output_f = arch(batch_data)
        task_loss = F.cross_entropy(output_f, batch_labels)

        # 2. gradient of the loss
        grads = grad(task_loss, model_params, create_graph=False, allow_unused=True)

        # 3. the score
        score, _ = self._trace_loss(grads, gap, mu)
        return score

    @staticmethod
    def _trace_loss(grads, reg_weight: float, gap: float) -> (float, torch.Tensor):
        """
        :param grads: the gradient of the loss on every parameter tensor (None where there is none)
        :param reg_weight: mu of the paper
        :param gap: nu of the paper
        :return: the score, and the mean squared gradient norm before the regularization
        """
        grad_list = []
        for g in grads:
            if g is not None:
                grad_list.append((g ** 2).sum())

        avg_eigen = sum(grad_list) / len(grad_list)
        score = avg_eigen - reg_weight * F.relu(avg_eigen - gap)
        return score.item(), avg_eigen
