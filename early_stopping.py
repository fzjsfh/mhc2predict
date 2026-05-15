import random

import torch
import numpy as np


class EarlyStopping:
    def __init__(self, patience=10, delta=0, verbose=True, path='checkpoint.pt'):
        """
        参数:
            patience (int): 在性能不再提升后等待的 epoch 数
            delta (float): 性能改善的最小阈值
            verbose (bool): 是否打印早停信息
            path (str): 保存最佳模型的路径
        """
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.path = path

        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_loss = np.inf

    def __call__(self, val_loss, model, epoch=None, optimizer=None, scheduler=None, args=None):
        """
        参数:
            val_loss (float): 当前 epoch 的验证损失
            model: 当前模型实例
        """
        score = -val_loss  # 如果监控的是损失，负值转换为得分（越大越好）

        if self.best_score is None:
            # 第一个 epoch 初始化最佳得分
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            # 如果得分没有改善
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            # 如果得分改善
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(val_loss, model)


    def save_checkpoint(self, val_loss, model, epoch=None, optimizer=None, scheduler=None, args=None):
        """保存当前最佳模型"""
        if self.verbose:
            print(f'Validation loss decreased ({self.best_loss:.4f} --> {val_loss:.4f}). Saving model...')
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'best_val_loss': val_loss,
            'best_val_auc': self.best_score * -1 if self.best_score is not None else None,
            'last_attention_weights': getattr(model, 'last_attention_weights', None)
        }
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        checkpoint['random_states'] = {
            'random': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        }
        if args is not None:
            checkpoint['args'] = vars(args) if hasattr(args, '__dict__') else args

        torch.save(checkpoint, self.path)
        self.best_loss = val_loss
