"""Training a model of the tabular search space."""
import time

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

from src.utils import train_utils as utils


class ModelTrainer:

    @classmethod
    def fully_train_arch(cls,
                         model: nn.Module,
                         use_test_acc: bool,
                         epoch_num,
                         train_loader: DataLoader,
                         val_loader: DataLoader,
                         test_loader: DataLoader,
                         cfg,
                         logger=None
                         ) -> (float, float, dict):
        """
        Train a model with Adam, a cosine learning-rate schedule and gradients clipped to [-1, 1], and
        evaluate it after every epoch.
        :param model: the model, on cfg.device
        :param use_test_acc: also evaluate on the test data after every epoch
        :param epoch_num: number of epochs
        :param train_loader, val_loader, test_loader: the data
        :param cfg: the parameters: cfg.device, cfg.refinement.lr, cfg.refinement.iter_per_epoch (mini-batches
                    that make one epoch) and cfg.refinement.report_freq
        :param logger: where the progress is logged; None: the logger of the system
        :return: the validation AUC after the last epoch, the seconds of training and evaluation, and per epoch
                 {"train_auc", "valid_auc", "train_loss", "valid_loss", "train_val_total_time"}
        """
        if logger is None:
            from src.logger import logger

        start_time, best_valid_auc = time.time(), 0.

        # training params
        device = cfg.device
        num_labels = cfg.data.num_labels
        lr = cfg.refinement.lr
        iter_per_epoch = cfg.refinement.iter_per_epoch

        opt_metric = nn.CrossEntropyLoss(reduction='mean').to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epoch_num,
            eta_min=1e-4)

        # gradient clipping
        for p in model.parameters():
            p.register_hook(lambda grad: torch.clamp(grad, -1., 1.))

        info_dic = {}
        valid_auc = -1
        valid_loss = 0
        for epoch in range(epoch_num):
            logger.info(f'Epoch [{epoch:3d}/{epoch_num:3d}]')
            logger.info(f"Begin to train.....")
            train_auc, train_loss = ModelTrainer.run(logger,
                                                     epoch, epoch_num, iter_per_epoch, model, train_loader, opt_metric, cfg,
                                                     optimizer=optimizer, namespace='train')
            scheduler.step()
            logger.info(f"Begin to evaluate on valid.....")
            valid_auc, valid_loss = ModelTrainer.run(logger,
                                                     epoch, epoch_num, iter_per_epoch, model, val_loader,
                                                     opt_metric, cfg, namespace='val')

            if use_test_acc:
                logger.info(f"Begin to evaluate on test.....")
                test_auc, test_loss = ModelTrainer.run(logger,
                                                       epoch, epoch_num, iter_per_epoch, model, test_loader,
                                                       opt_metric, cfg, namespace='test')
            else:
                test_auc = -1

            info_dic[epoch] = {
                "train_auc": train_auc,
                "valid_auc": valid_auc,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "train_val_total_time": time.time() - start_time}

            if valid_auc >= best_valid_auc:
                best_valid_auc, best_test_auc = valid_auc, test_auc
                logger.info(f'best valid auc: valid {valid_auc:.4f}, test {test_auc:.4f}')
            else:
                logger.info(f'valid {valid_auc:.4f}, test {test_auc:.4f}')

        return valid_auc, time.time() - start_time, info_dic

    @classmethod
    def run(cls, logger, epoch, epoch_num, iter_per_epoch, model, data_loader, opt_metric, cfg, optimizer=None,
            namespace='train') -> (float, float):
        """
        One pass over the data: training if an optimizer is given, evaluation otherwise.
        :param iter_per_epoch: a training pass stops after this many mini-batches; None: the whole data
        :param namespace: 'train', 'val' or 'test'
        :return: the AUC and the loss, averaged over the mini-batches
        """
        if optimizer:
            model.train()
        else:
            model.eval()

        time_avg, timestamp = utils.AverageMeter(), time.time()
        loss_avg, auc_avg = utils.AverageMeter(), utils.AverageMeter()

        batch_idx = 0
        for batch_idx, batch in enumerate(data_loader):
            if namespace == 'train' and iter_per_epoch is not None and batch_idx >= iter_per_epoch:
                logger.info(f"Traing Iteration {batch_idx} > iter_per_epoch = {iter_per_epoch}, breakout")
                break

            target = batch['y'].type(torch.LongTensor).to(cfg.device)
            batch['id'] = batch['id'].to(cfg.device)
            batch['value'] = batch['value'].to(cfg.device)

            if namespace == 'train':
                y = model(batch)
                loss = opt_metric(y, target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            else:
                with torch.no_grad():
                    y = model(batch)
                    loss = opt_metric(y, target)

            # the model has two outputs; the AUC is that of the probability of the positive class
            auc = utils.roc_auc_compute_fn(torch.nn.functional.softmax(y, dim=1)[:, 1], target)
            loss_avg.update(loss.item(), target.size(0))
            auc_avg.update(auc, target.size(0))

            time_avg.update(time.time() - timestamp)
            timestamp = time.time()
            if batch_idx % cfg.refinement.report_freq == 0:
                logger.info(f'Epoch [{epoch:3d}/{epoch_num}][{batch_idx:3d}/{len(data_loader)}]\t'
                            f'{time_avg.val:.3f} ({time_avg.avg:.3f}) AUC {auc_avg.val:4f} ({auc_avg.avg:4f}) '
                            f'Loss {loss_avg.val:8.4f} ({loss_avg.avg:8.4f})')


        logger.info(f'Epoch [{epoch:3d}/{epoch_num}][{batch_idx:3d}/{len(data_loader)}]\t'
                    f'{time_avg.val:.3f} ({time_avg.avg:.3f}) AUC {auc_avg.val:4f} ({auc_avg.avg:4f}) '
                    f'Loss {loss_avg.val:8.4f} ({loss_avg.avg:8.4f})')


        logger.info(f'{namespace}\tTime {utils.timeSince(s=time_avg.sum):>12s} '
                    f'AUC {auc_avg.avg:8.4f} Loss {loss_avg.avg:8.4f}')


        return auc_avg.avg, loss_avg.avg
