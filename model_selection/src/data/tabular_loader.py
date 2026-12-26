"""Data loaders of the tabular datasets (Frappe, Diabetes, Criteo), which are stored as libsvm files:
one row per line, "label feature_id:value feature_id:value ...".
"""
import os

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


def load_data(data_dir, namespace):
    """
    The tensors that libsvm_to_tensors.py stored.
    :param namespace: "decoded_train" or "decoded_valid"
    :return: feature ids [rows, columns], feature values [rows, columns], labels [rows], number of rows
    """
    print(f'# loading data from '
          f'{data_dir}/{namespace}_feat_id.pt, '
          f'{data_dir}/{namespace}_feat_value.pt'
          f'{data_dir}/{namespace}_y.pt ......')

    feat_id = torch.load(f'{data_dir}/{namespace}_feat_id.pt')
    feat_value = torch.load(f'{data_dir}/{namespace}_feat_value.pt')
    y = torch.load(f'{data_dir}/{namespace}_y.pt')

    print(f'# {int(y.shape[0])} data samples loaded...')

    return feat_id, feat_value, y, int(y.shape[0])


class LibsvmDatasetReadOnce(Dataset):
    """A libsvm file whose rows were stored as tensors once (libsvm_to_tensors.py), so that loading it is fast.
    A row is {'id': feature ids, 'value': feature values, 'y': label}."""

    def __init__(self, fname):
        # the tensors that libsvm_to_tensors.py stored next to the file
        parent_directory, name = os.path.split(fname)
        if "train" in name:
            namespace = "decoded_train"
        elif "valid" in name:
            namespace = "decoded_valid"
        else:
            raise ValueError(f"neither a training nor a validation file: {fname}")
        self.feat_id, self.feat_value, self.y, self.nsamples = load_data(parent_directory, namespace)

        print(f'# {self.nsamples} data samples loaded...')

    def __len__(self):
        return self.nsamples

    def __getitem__(self, idx):
        return {'id': self.feat_id[idx],
                'value': self.feat_value[idx],
                'y': self.y[idx]}


class LibsvmDataset(Dataset):
    """A libsvm file, decoded line by line when the dataset is built. Rows as in LibsvmDatasetReadOnce."""

    def __init__(self, fname, nfields, max_load=-1):
        """
        :param fname: the libsvm file
        :param nfields: number of columns of a row
        :param max_load: read no more than about this many rows; -1: all
        """

        def decode_libsvm(line):
            columns = line.split(' ')
            map_func = lambda pair: (int(pair[0]), float(pair[1]))
            id, value = zip(*map(lambda col: map_func(col.split(':')), columns[1:]))
            sample = {'id': torch.LongTensor(id),
                      'value': torch.FloatTensor(value),
                      'y': float(columns[0])}
            return sample

        with open(fname) as f:
            sample_lines = sum(1 for line in f)

        self.feat_id = torch.LongTensor(sample_lines, nfields)
        self.feat_value = torch.FloatTensor(sample_lines, nfields)
        self.y = torch.FloatTensor(sample_lines)

        self.nsamples = 0
        with tqdm(total=sample_lines) as pbar:
            with open(fname) as fp:
                line = fp.readline()
                while line:
                    if max_load > 0 and self.nsamples > max_load:
                        break
                    try:
                        sample = decode_libsvm(line)
                        self.feat_id[self.nsamples] = sample['id']
                        self.feat_value[self.nsamples] = sample['value']
                        self.y[self.nsamples] = sample['y']
                        self.nsamples += 1
                    except Exception:
                        print(f'incorrect data format line "{line}" !')
                    line = fp.readline()
                    pbar.update(1)
        print(f'# {self.nsamples} data samples loaded...')

    def __len__(self):
        return self.nsamples

    def __getitem__(self, idx):
        return {'id': self.feat_id[idx],
                'value': self.feat_value[idx],
                'y': self.y[idx]}


def libsvm_dataloader(cfg, data_dir, nfield, batch_size):
    """
    :param cfg: the parameters; cfg.device and cfg.loader.workers are read
    :param data_dir: folder of the dataset, with the tensors of libsvm_to_tensors.py
    :param nfield: not used
    :param batch_size: rows per training mini-batch; the validation loader takes 8 times as many
    :return: the training loader (shuffled), the validation loader, and the validation loader again in the
             place of a test loader
    """
    print("Loading data from ", data_dir)
    train_file_name = f"{data_dir}/train.libsvm"
    valid_file_name = f"{data_dir}/valid.libsvm"
    print(f"using train={train_file_name}, valid={valid_file_name}")
    # on a GPU, worker processes read the data
    workers = {} if cfg.device == "cpu" else {"num_workers": cfg.loader.workers, "pin_memory": False}
    train_loader = DataLoader(LibsvmDatasetReadOnce(train_file_name), batch_size=batch_size, shuffle=True, **workers)
    val_loader = DataLoader(LibsvmDatasetReadOnce(valid_file_name), batch_size=batch_size * 8, shuffle=False,
                            **workers)
    return train_loader, val_loader, val_loader
