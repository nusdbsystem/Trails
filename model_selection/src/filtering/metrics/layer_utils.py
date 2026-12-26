"""Helpers shared by the metrics that work layer by layer.

Adapted from "Zero-Cost Proxies for Lightweight NAS" (Abdelfattah et al., ICLR 2021),
https://github.com/SamsungLabs/zero-cost-nas (foresight/pruners/p_utils.py).
"""
from collections.abc import Callable

import torch
import torch.nn as nn


def get_layer_metric_array(net: nn.Module, metric: Callable, mode: str) -> list:
    """
    Apply `metric` to every convolution and linear layer of the model.
    :param net: the model
    :param metric: a function of one layer
    :param mode: "param" for every such layer; "channel" leaves out the layers marked `dont_ch_prune`
    :return: the results, one per layer, in the order of net.modules()
    """
    metric_array = []
    for layer in net.modules():
        if mode == 'channel' and hasattr(layer, 'dont_ch_prune'):
            continue
        if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
            metric_array.append(metric(layer))
    return metric_array


def reshape_elements(elements: list, shapes: list, device: str) -> list:
    """
    Broadcast a value per channel to every parameter of that channel.
    :param elements: per layer, a vector with one value per output channel
    :param shapes: per layer, the shape of the weights of one output channel
    :param device: where the result is put
    :return: per layer, a tensor of the shape of the layer's weights
    """

    def broadcast_val(elements, shapes):
        ret_grads = []
        for e, sh in zip(elements, shapes):
            ret_grads.append(torch.stack([torch.Tensor(sh).fill_(v) for v in e], dim=0).to(device))
        return ret_grads

    if type(elements[0]) == list:
        outer = []
        for e, sh in zip(elements, shapes):
            outer.append(broadcast_val(e, sh))
        return outer
    else:
        return broadcast_val(elements, shapes)
