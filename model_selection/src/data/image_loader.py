"""Data loaders of the image datasets: CIFAR-10, CIFAR-100 and ImageNet16-120."""
import os

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100

from .imagenet16 import ImageNet16


def get_dataloader(train_batch_size: int, test_batch_size: int, dataset: str,
                   num_workers: int, datadir: str, resize=None) -> (DataLoader, DataLoader, int):
    """
    :param train_batch_size, test_batch_size: rows per mini-batch
    :param dataset: "cifar10", "cifar100" or "ImageNet16-120"
    :param num_workers: not used; the loaders always read with 4 workers
    :param datadir: folder of the data; CIFAR is downloaded into it when missing
    :param resize: side of the images in pixels; default: their own size
    :return: the training loader (shuffled, with random crop and flip), the test loader, the number of classes
    """
    if 'ImageNet16' in dataset:
        mean = [x / 255 for x in [122.68, 116.66, 104.01]]
        std = [x / 255 for x in [63.22, 61.26, 65.09]]
        size, pad = 16, 2
    elif 'cifar' in dataset:
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
        size, pad = 32, 4
    else:
        raise ValueError(f"unknown image dataset: {dataset}")

    if resize is None:
        resize = size

    train_transform = transforms.Compose([
        transforms.RandomCrop(size, padding=pad),
        transforms.Resize(resize),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    if dataset == 'cifar10':
        class_num = 10
        train_dataset = CIFAR10(datadir, True, train_transform, download=True)
        test_dataset = CIFAR10(datadir, False, test_transform, download=True)
    elif dataset == 'cifar100':
        class_num = 100
        train_dataset = CIFAR100(datadir, True, train_transform, download=True)
        test_dataset = CIFAR100(datadir, False, test_transform, download=True)
    elif dataset == 'ImageNet16-120':
        class_num = 120
        train_dataset = ImageNet16(os.path.join(datadir, 'ImageNet16'), True, train_transform, 120)
        test_dataset = ImageNet16(os.path.join(datadir, 'ImageNet16'), False, test_transform, 120)
    else:
        raise ValueError(f"unknown image dataset: {dataset}")

    train_loader = DataLoader(
        train_dataset,
        train_batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset,
        test_batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=False
    )

    print("dataset load done")

    return train_loader, test_loader, class_num


def get_mini_batch(dataloader: DataLoader) -> (torch.Tensor, torch.Tensor):
    """:return: the images and the labels of the next mini-batch of a loader started anew"""
    inputs, targets = next(iter(dataloader))
    return inputs, targets
