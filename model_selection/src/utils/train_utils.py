"""Small helpers of the training loop (src/refinement/trainer.py)."""
import math
import time
import warnings

# Every warning is an error from the moment this module is imported, as it always has been in this code:
# a numerical warning during scoring or training stops the computation instead of passing unnoticed.
# (experiments/plot.py switches this off while it draws.)
warnings.filterwarnings("error")


def timeSince(since=None, s=None) -> str:
    """Seconds `s` (or the seconds since the time `since`) as '<h>h <m>m <s>s'."""
    if s is None:
        s = int(time.time() - since)
    m = math.floor(s / 60)
    s %= 60
    h = math.floor(m / 60)
    m %= 60
    return '%dh %dm %ds' % (h, m, s)


class AverageMeter(object):
    """Keeps the last value, the sum, the count and the average of the values it is given."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def roc_auc_compute_fn(y_pred, y_target) -> float:
    """
    AUC of a batch (after ignite.contrib.metrics.ROC_AUC).
    :param y_pred: predicted probability of the positive class, one per row
    :param y_target: the labels, 0 or 1
    :return: the AUC; 0 when the batch holds one class only, where the AUC is not defined
    """
    from sklearn.metrics import roc_auc_score

    if y_pred.requires_grad:
        y_pred = y_pred.detach()

    if y_target.is_cuda:
        y_target = y_target.cpu()
    if y_pred.is_cuda:
        y_pred = y_pred.cpu()

    y_true = y_target.numpy()
    y_pred = y_pred.numpy()
    try:
        return roc_auc_score(y_true, y_pred)
    except ValueError:
        return 0.
