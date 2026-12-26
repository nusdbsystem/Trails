"""Points at even distances on a logarithmic axis, for the time budgets of the figures."""
from typing import List

import numpy as np


def log_scale_x_array(num_points, max_minute, base=10, min_val=1) -> list:
    """
    :param num_points: number of budgets
    :param max_minute: the largest budget, in minutes
    :param min_val: the smallest budget, in seconds
    :return: the budgets in minutes, at even distances on a logarithmic axis
    """
    max_val = max_minute * 60
    log_vals = np.logspace(np.log10(min_val), np.log10(max_val), num=num_points, base=base)
    return (log_vals / 60).tolist()


def sample_in_log_scale_new(lstM: List, num_points: int) -> List:
    """
    :param lstM: positive numbers
    :param num_points: how many of them to pick
    :return: the positions of the numbers closest to `num_points` values at even distances on a logarithmic
             axis between the smallest and the largest number
    """
    lst = np.array(lstM)
    evenly_spaced_log_x = np.linspace(np.log10(lst.min()), np.log10(lst.max()), num_points)
    evenly_spaced_x = 10 ** evenly_spaced_log_x
    indices = [np.abs(lst - point).argmin() for point in evenly_spaced_x]
    return indices
