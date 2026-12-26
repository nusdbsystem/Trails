"""KNAS: the mean of the gradient kernel.

Paper: "KNAS: Green Neural Architecture Search" (Xu, Zhao, Xu, Zhang, Lin, Sun and Sun, ICML 2021).
Reference implementation: https://github.com/Jingjing-NLP/KNAS (the function `procedure`), which this file
follows line by line for tabular data.

Steps:
    1. cut the mini-batch into small batches of 4 rows; for each one, a forward and backward pass of the
       cross-entropy loss;
    2. after each pass, keep the first 100 gradient values of the first 11 parameter tensors that have a
       gradient and at least 50 values;
    3. when 50 small batches are collected: for each kept tensor and each of its first 50 gradient values,
       the dot product of that value's (centred) series over the batches 1-25 with its series over the
       batches 26-50, divided by 2500;
    4. the score is the sum of these dot products.

The mini-batch must therefore hold at least 200 rows (50 small batches of 4); with fewer rows no score is
computed and the call fails. Only the MLP search space is supported.
"""
import copy

import torch
from torch import nn

from src.common.constant import Config
from src.filtering.metrics.base import Metric

ROWS_PER_BATCH = 4  # rows of a small batch
BATCHES = 50  # small batches the kernel is computed from
GRADIENT_VALUES = 100  # gradient values kept per parameter tensor
MAX_TENSORS = 11  # parameter tensors kept


class KNAS(Metric):

    def score(self, arch: nn.Module, device: str, batch_data, batch_labels: torch.Tensor,
              space_name: str) -> float:
        if space_name != Config.MLPSP:
            raise NotImplementedError
        assert isinstance(batch_data, dict)

        grads = {}  # parameter name -> its first gradient values, one tensor per small batch
        total_batches = batch_data["id"].shape[0] // ROWS_PER_BATCH
        for i in range(total_batches):
            # 1. one small batch
            start_index = i * ROWS_PER_BATCH
            end_index = start_index + ROWS_PER_BATCH
            id_batch = batch_data["id"][start_index:end_index].to(device)
            value_batch = batch_data["value"][start_index:end_index].to(device)
            y_batch = batch_data["y"][start_index:end_index].type(torch.LongTensor).to(device)
            one_batch = {'id': id_batch, 'value': value_batch}

            loss_fn = nn.CrossEntropyLoss(reduction='mean').to(device)
            outputs = arch(one_batch)
            loss = loss_fn(outputs, y_batch)
            loss.backward()

            # 2. keep the first gradient values of the first parameter tensors
            last_name = 0
            kept = 0
            for name, param in arch.named_parameters():
                if param.grad == None:
                    continue
                if kept >= MAX_TENSORS:
                    break
                if len(param.grad.view(-1).data[0:GRADIENT_VALUES]) < 50:
                    continue
                last_name = name
                kept += 1
                if name in grads:
                    grads[name].append(copy.copy(param.grad.view(-1).data[0:GRADIENT_VALUES]))
                else:
                    grads[name] = [copy.copy(param.grad.view(-1).data[0:GRADIENT_VALUES])]

            # 3. and 4. once 50 small batches are collected
            if len(grads[last_name]) == BATCHES:
                conv = 0
                for name in grads:
                    for j in range(50):
                        grad1 = torch.tensor([grads[name][k][j] for k in range(25)])
                        grad2 = torch.tensor([grads[name][k][j] for k in range(25, 50)])
                        grad1 = grad1 - grad1.mean()
                        grad2 = grad2 - grad2.mean()
                        conv += torch.dot(grad1, grad2) / 2500
                break
        return conv
