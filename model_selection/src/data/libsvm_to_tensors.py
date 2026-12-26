"""Stores the libsvm files of a tabular dataset as tensors next to them, so that loading the dataset is fast
(LibsvmDatasetReadOnce of tabular_loader.py reads them). Run from the root of the repository:

    python model_selection/src/data/libsvm_to_tensors.py --dataset frappe
"""
import argparse

from tqdm import tqdm
import torch
import os
import glob


def decode_libsvm(line):
    """One line "label feature_id:value ..." as {'id': feature ids, 'value': feature values, 'y': label}."""
    columns = line.split(' ')
    map_func = lambda pair: (int(pair[0]), float(pair[1]))
    id, value = zip(*map(lambda col: map_func(col.split(':')), columns[1:]))
    sample = {'id': torch.LongTensor(id),
              'value': torch.FloatTensor(value),
              'y': float(columns[0])}
    return sample


def _save_data(data_dir, fname, nfields, namespace):
    """Decodes the libsvm file `fname` with `nfields` columns and stores its feature ids, feature values and
    labels as <data_dir>/<namespace>_feat_id.pt, _feat_value.pt and _y.pt."""
    with open(fname) as f:
        sample_lines = sum(1 for line in f)

    feat_id = torch.LongTensor(sample_lines, nfields)
    feat_value = torch.FloatTensor(sample_lines, nfields)
    y = torch.FloatTensor(sample_lines)

    nsamples = 0
    with tqdm(total=sample_lines) as pbar:
        with open(fname) as fp:
            line = fp.readline()
            while line:
                try:
                    sample = decode_libsvm(line)
                    feat_id[nsamples] = sample['id']
                    feat_value[nsamples] = sample['value']
                    y[nsamples] = sample['y']
                    nsamples += 1
                except Exception:
                    print(f'incorrect data format line "{line}" !')
                line = fp.readline()
                pbar.update(1)
    print(f'# {nsamples} data samples loaded...')

    # save the tensors to disk
    torch.save(feat_id, f'{data_dir}/{namespace}_feat_id.pt')
    torch.save(feat_value, f'{data_dir}/{namespace}_feat_value.pt')
    torch.save(y, f'{data_dir}/{namespace}_y.pt')


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # model_selection/
    from src.config import DATASETS, TABULAR_DATASETS

    parser = argparse.ArgumentParser(
        description="Turn the libsvm files of a tabular dataset into tensors, stored next to them.")
    parser.add_argument('--dataset', default='frappe', choices=TABULAR_DATASETS)
    cli = parser.parse_args()
    nfield = DATASETS[cli.dataset].nfield

    _data_dir = os.path.join("../exp_data/data", cli.dataset)

    train_name_space = "decoded_train"
    valid_name_space = "decoded_valid"
    train_file = glob.glob("%s/tr*libsvm" % _data_dir)[0]
    val_file = glob.glob("%s/va*libsvm" % _data_dir)[0]
    _save_data(_data_dir, train_file, nfield, train_name_space)
    _save_data(_data_dir, val_file, nfield, valid_name_space)
