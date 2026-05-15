import argparse
import gc
import os
from argparse import ArgumentParser
from datetime import datetime
import random

from sklearn import logger

#from data_loader import load_data_with_cache
from data_process_vae_fusion import FusionVAEDataset
#from log_metrics import log_metrics, log_and_print_all_metrics
from logger import Logger
from argument_parser import get_parser, get_fusion_vae_parser
#from loss import FocalLoss
from train_vae_fusion import *
#from visualization import visualize_embeddings, compare_embeddings
import copy

import numpy as np
import pandas as pd

import torch
import sys

from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from preprocess_dataset import preprocess_dataset
from model_vae_fusion import FusionVAENet
from seed import setup_seed
from early_stopping import EarlyStopping
from peptide_visualization import PeptideVisualization
from attention_motif_visualizer_v2 import *

def main():
    print('starting...')
    setup_seed(2025)
    if torch.cuda.is_available():
        print("当前使用的GPU编号:", torch.cuda.current_device())
        print("GPU名称:", torch.cuda.get_device_name(torch.cuda.current_device()))

    args = get_fusion_vae_parser()
    device = torch.device(args.device)

    root = "./dataset"

    if args.transfer_learning:
        print("=== 迁移学习模式 ===")
        pep_train_file = "mhc2_train.csv"  # 固定 model_name + im/el + task
        pep_valid_file = "mhc2_valid.csv"
        pep_test_file = "mhc2_test.csv"
        hla_seq_csv = "mhc2_pseudosequence.csv"

        # feature_dir = "/processed"

        # 数据预处理
        train_com, train_pep, train_hla = (
            preprocess_dataset(root, pep_train_file, hla_seq_csv, device, "esm2", "train"))
        valid_com, valid_pep, valid_hla = (
            preprocess_dataset(root, pep_valid_file, hla_seq_csv, device, "esm2", "valid"))
        test_com, test_pep, test_hla = (
            preprocess_dataset(root, pep_test_file, hla_seq_csv, device, "esm2", "test"))

        # 免疫原性数据
        train_dataset = FusionVAEDataset(train_pep, train_hla, train_com, "train")
        valid_dataset = FusionVAEDataset(valid_pep, valid_hla, valid_com, "valid")
        test_dataset = FusionVAEDataset(test_pep, test_hla, test_com, "test")

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
        valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

        setup_seed(2025)

        # 加载预训练模型
        model = FusionVAENet(args, args.num_filters)
        # checkpoint = torch.load(args.pretrained_model_path,)
        # model.load_state_dict(checkpoint['model_state_dict'])
        checkpoint = torch.load(args.pretrained_model_path, map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print("Missing keys:", missing)
        print("Unexpected keys:", unexpected)
        model.to(device)

        # optimizer
        if args.freeze_backbone:  # 效果不佳
            print("冻结backbone，只训练免疫原性预测头（im_predictor）")  # 关键：冻结除 im_predictor 外所有模块，并将冻结模块置为 eval（BN/Dropout不会再更新/生效）
            model.freeze_for_im_finetune(freeze_backbone_eval=True)

            optimizer = optim.AdamW(
                model.im_predictor.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay
            )
        else:
            print("微调整个模型（IM head lr 大，backbone lr 小）")
            model.unfreeze_all()

            # optimizer = optim.AdamW([
            #     {'params': model.peptide_encoder.parameters(), 'lr': args.lr * 0.1},
            #     {'params': model.hla_encoder.parameters(), 'lr': args.lr * 0.1},
            #     {'params': model.cross_interaction.parameters(), 'lr': args.lr * 0.1},
            #     {'params': model.peptide_decoder.parameters(), 'lr': args.lr * 0.05},
            #     {'params': model.hla_decoder.parameters(), 'lr': args.lr * 0.05},
            #     {'params': model.im_predictor.parameters(), 'lr': args.lr},
            #
            #     {'params': [model.im_gate], 'lr': 0.001, 'weight_decay': 0.0},
            #
            # ], weight_decay=args.weight_decay)
            optimizer = optim.AdamW([
                {'params': model.peptide_encoder.parameters(), 'lr': args.lr * 0.3},
                {'params': model.hla_encoder.parameters(), 'lr': args.lr * 0.3},
                {'params': model.cross_interaction.parameters(), 'lr': args.lr * 0.3},
                {'params': model.peptide_decoder.parameters(), 'lr': args.lr * 0.1},
                {'params': model.hla_decoder.parameters(), 'lr': args.lr * 0.1},
                {'params': model.im_predictor.parameters(), 'lr': args.lr},

                {'params': [model.im_gate], 'lr': 0.001, 'weight_decay': 0.0},

            ], weight_decay=args.weight_decay)

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3, verbose=True, min_lr=1e-7
        )
        total_para = sum(p.numel() for p in model.parameters())
        print('total_parameters:', total_para)

        # 创建保存目录
        save_dir = './saves/BindingPred/{time}_transfer_learning_batch{batch_size}_lr{lr}'.format(
            time=datetime.now().strftime("%Y-%m-%d_%H:%M"),
            batch_size=args.batch_size,
            lr=args.lr
        )
        os.makedirs(save_dir, exist_ok=True)

        sys.stdout = Logger(save_dir)
        print('Saving to', save_dir)

        model_structure_path = os.path.join(save_dir, 'model_structure.txt')
        save_model_structure(model, model_structure_path)
        print("Model structure saved to: 'model_structure.txt'")

        best_val_auc = 0

        print("Logging to 'output.txt'")
        writer = SummaryWriter(log_dir=save_dir)
        early_stopping = EarlyStopping(args.patience, delta=0.0001, verbose=True, path=f"{save_dir}/early_stop_transfer_model.pt")

        metrics_df = pd.DataFrame(columns=['epoch'])

        # beta = compute_beta_annealing(epoch, args.epochs, args.beta_annealing)
        beta = 1.0

        # 训练迁移学习
        for epoch in range(1, args.transfer_epochs + 1):
            print(f'  ==== Transfer Learning Epoch {epoch} ====  ')

            train_metrics = train_fusion_vae(args, model, train_loader, optimizer, device, beta, task="im")
            val_metrics = evaluate_fusion_vae(args, model, valid_loader, device, beta, task="im")
            test_metrics = test_fusion_vae(model, test_loader, device, save_dir, task="im", save_file_name=pep_test_file)

            scheduler.step(val_metrics['auc'])

            # 记录指标
            metrics_df = log_fusion_metrics(writer, epoch, 'train', train_metrics, metrics_df)
            metrics_df = log_fusion_metrics(writer, epoch, 'valid', val_metrics, metrics_df)
            metrics_df = log_fusion_metrics(writer, epoch, 'test', test_metrics, metrics_df)

            print("Train: ",
                        "total_loss:{:.4f}, pred_loss:{:.4f}, peptide_recon_loss:{:.4f}, hla_recon_loss:{:.4f}, kld_loss:{:.4f}, "
                        "ROC_AUC: {:.4f}, PR_AUC:{:.4f}, Accuracy:{:.4f}, "
                        "Precision: {:.4f}, Recall: {:.4f}, F1: {:.4f}, MCC: {:.4f}"
                        .format(train_metrics['total_loss'], train_metrics['pred_loss'],
                               train_metrics['peptide_recon_loss'], train_metrics['hla_recon_loss'],
                               train_metrics['kld_loss'], train_metrics['auc'], train_metrics['aupr'], train_metrics['accuracy'],
                               train_metrics['precision'], train_metrics['recall'],
                               train_metrics['f1'], train_metrics['mcc']), sep="")

            print("Validate: ",
                  "total_loss:{:.4f}, pred_loss:{:.4f}, peptide_recon_loss:{:.4f}, hla_recon_loss:{:.4f}, kld_loss:{:.4f}, "
                  "ROC_AUC: {:.4f}, PR_AUC:{:.4f}, Accuracy:{:.4f}, "
                  "Precision: {:.4f}, Recall: {:.4f}, F1: {:.4f}, MCC: {:.4f}"
                  .format(val_metrics['total_loss'], val_metrics['pred_loss'],
                          val_metrics['peptide_recon_loss'], val_metrics['hla_recon_loss'],
                          val_metrics['kld_loss'], val_metrics['auc'], val_metrics['aupr'], val_metrics['accuracy'],
                          val_metrics['precision'], val_metrics['recall'],
                          val_metrics['f1'], val_metrics['mcc']), sep="")

            print("Test: ",
                  "ROC_AUC: {:.4f}, PR_AUC:{:.4f}, Accuracy:{:.4f},"
                  " Precision: {:.4f}, Recall: {:.4f}, F1: {:.4f}, MCC: {:.4f}"
                  .format(test_metrics['auc'], test_metrics['aupr'], test_metrics['accuracy'],
                          test_metrics['precision'], test_metrics['recall'],
                          test_metrics['f1'], test_metrics['mcc']), sep="")

            print("**Train_peptide_recon_acc:{:.4f}, Train_hla_recon_acc:{:.4f}"
                  .format(train_metrics['peptide_recon_acc'], train_metrics['hla_recon_acc']), sep="")
            print("**Val_peptide_recon_acc:{:.4f}, Val_hla_recon_acc:{:.4f}"
                  .format(val_metrics['peptide_recon_acc'], val_metrics['hla_recon_acc']), sep="")

            # print("IM gate:", model.im_gate.detach().cpu().numpy())
            # print("IM gate:", np.round(model.im_gate.detach().cpu().numpy(), 4))

            # 保存检查点
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_auc': best_val_auc,
                'train_metrics': train_metrics,
                'random_state': {
                    'python': random.getstate(),
                    'numpy': np.random.get_state(),
                    'pytorch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None
                },
                'args': vars(args),
            }

            if val_metrics['auc'] > best_val_auc:
                print(f'Saving best val checkpoint (AUC:{val_metrics["auc"]:.4f})...')
                torch.save(checkpoint, save_dir + '/best_val_auc.pt')
                best_val_auc = val_metrics['auc']

            # 保存最新的检查点
            torch.save(checkpoint, os.path.join(save_dir, f'checkpoint_latest.pt'))

            if epoch % 5 == 0:
                torch.save(checkpoint, os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pt'))

            # for param_group in optimizer.param_groups:
            #     print(f"Current learning rate: {param_group['lr']}")
            for i, param_group in enumerate(optimizer.param_groups):
                component_name = ["peptide_encoder", "hla_encoder", "cross_interaction",
                                  "peptide_decoder", "hla_decoder", "im_predictor", "im_gate"][i]
                print(f"Component {component_name}: Learning rate = {param_group['lr']}")

            # 格式化数值列为四位小数
            formatted_df = metrics_df.copy()
            numeric_columns = formatted_df.select_dtypes(include=['float64', 'float32']).columns
            formatted_df[numeric_columns] = formatted_df[numeric_columns].round(6)
            formatted_df.to_csv(os.path.join(save_dir, 'transfer_learning_training_metrics.csv'), index=False)

            # 早停检查（基于平均测试AUC）
            early_stopping(val_metrics['total_loss'], model, epoch, optimizer, scheduler, args)
            if early_stopping.early_stop:
                print("Early stopping triggered")
                break

        print(f"迁移学习完成，最佳验证AUC: {best_val_auc:.4f}")

    else:
        print("=== 训练模式 ===")
        print("Loading datasets...")

        pep_train_file = "mhc2_train.csv"  # 固定 model_name + im/el + task
        pep_valid_file = "mhc2_valid.csv"
        pep_test_file = "mhc2_test.csv"
        hla_seq_csv = "mhc2_pseudosequence.csv"

        # 数据预处理
        train_com, train_pep, train_hla = (
            preprocess_dataset(root, pep_train_file, hla_seq_csv, device, "esm2", "train"))
        valid_com, valid_pep, valid_hla = (
            preprocess_dataset(root, pep_valid_file, hla_seq_csv, device, "esm2", "valid"))
        test_com, test_pep, test_hla = (
            preprocess_dataset(root, pep_test_file, hla_seq_csv, device, "esm2", "test"))

        # 免疫原性数据
        train_dataset = FusionVAEDataset(train_pep, train_hla, train_com, "train")
        valid_dataset = FusionVAEDataset(valid_pep, valid_hla, valid_com, "valid")
        test_dataset = FusionVAEDataset(test_pep, test_hla, test_com, "test")

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
        valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

        setup_seed(2025)

        model = FusionVAENet(args, args.num_filters)
        model.to(device)

        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True, min_lr=1e-6)

        total_parameters = sum(p.numel() for p in model.parameters())
        print('total_parameters:', total_parameters)

        if args.continue_training:
            save_dir = args.save_dir
            checkpoint = torch.load(save_dir + '/best_val_auc.pt')
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch']
            best_val_auc = checkpoint['best_val_auc']
            random_state = checkpoint['random_state']
            # 恢复随机状态
            random.setstate(random_state['python'])
            np.random.set_state(random_state['numpy'])
            torch.set_rng_state(random_state['pytorch'])
            if torch.cuda.is_available():
                torch.cuda.set_rng_state(random_state['cuda'])
            os.makedirs(save_dir, exist_ok=True)
            sys.stdout = Logger(save_dir)

            model_structure_path = os.path.join(save_dir, 'output.txt')
            save_model_structure(model, model_structure_path)
            print(f"Model structure saved to: {model_structure_path}")

        else:
            save_dir = './saves/BindingPred/{time}_fusion_vae_batch{batch_size}_num_filters{num_filters}_lr{lr}_lamda{lamda}'.format(
                time=datetime.now().strftime("%Y-%m-%d_%H:%M"),
                batch_size=args.batch_size,
                num_filters=args.num_filters,
                lr=args.lr,
                lamda=args.lamda)
            os.makedirs(save_dir, exist_ok=True)
            sys.stdout = Logger(save_dir)
            print('saving to...', save_dir)

            model_structure_path = os.path.join(save_dir, 'model_structure.txt')
            save_model_structure(model, model_structure_path)
            print("Model structure saved to: 'model_structure.txt'")

            start_epoch = 1
            best_val_auc = 0

        print("Logging to 'output.txt'")
        writer = SummaryWriter(log_dir=save_dir)
        early_stopping = EarlyStopping(args.patience, delta=0.0, verbose=True, path=f"{save_dir}/early_stop_model.pt")

        metrics_df = pd.DataFrame(columns=['epoch'])

        if args.visualize_peptide:
            print("可视化训练前的数据...")
            try:
                vis_summary_before = visualize_peptide_data(model, test_loader, args, save_dir, stage="before_training")
                print(f"训练前可视化完成 - 样本数: {vis_summary_before['total_samples']}, "
                      f"阳性比例: {vis_summary_before['positive_ratio']:.2%}, "
                      f"可分离性: {vis_summary_before['separability_ratio']:.4f}")
            except Exception as e:
                print(f"训练前可视化出错: {e}")

        # beta = compute_beta_annealing(epoch, args.epochs, args.beta_annealing)
        beta = 1.0
        sharding = False

        for epoch in range(1, args.epochs + 1):
            print('  ==== Epoch {} ====  '.format(epoch))

            if sharding:
                # 分段训练
                # 初始化累计指标
                metrics_sum = {
                    'total_loss': 0, 'pred_loss': 0, 'peptide_recon_loss': 0, 'hla_recon_loss': 0, 'kld_loss': 0,
                    'peptide_recon_acc': 0, 'hla_recon_acc': 0, 'auc': 0, 'aupr': 0, 'accuracy': 0, 'precision': 0,
                    'recall': 0, 'f1': 0, 'mcc': 0,
                }

                part = 6  # All data split 6 parts
                train_parts = []
                for i in range(1, part + 1):
                    pep_path = f"dataset/processed/conv_train_peptide_features_esm2_part{i}.pt"
                    hla_path = f"dataset/processed/conv_train_hla_features_esm2_part{i}.pt"
                    combo_path = f"dataset/processed/conv_train_combination_esm2_part{i}.csv"
                    if os.path.exists(pep_path) and os.path.exists(hla_path) and os.path.exists(combo_path):
                        train_parts.append((pep_path, hla_path, combo_path))
                    else:
                        break

                for part_num in range(1, part + 1):

                    train_dataset = FusionVAEDataset(
                        peptide_feature_file=f"dataset/processed/conv_train_peptide_features_esm2_part{part_num}.pt",
                        hla_feature_file=f"dataset/processed/conv_train_hla_features_esm2_part{part_num}.pt",
                        combination_file=f"dataset/processed/conv_train_combination_esm2_part{part_num}.csv",
                        dataset="train"
                    )
                    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

                    train_metrics = train_fusion_vae(args, model, train_loader, optimizer, device, beta, task="el")

                    # del train_loader, train_dataset
                    # if torch.cuda.is_available():
                    #     torch.cuda.empty_cache()
                    # gc.collect()

                    # 累计指标
                    for key in metrics_sum:
                        metrics_sum[key] += train_metrics[key]

                    del train_loader, train_dataset, train_metrics
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

                # 计算平均指标
                for key in metrics_sum:
                    metrics_sum[key] /= part

                metrics_df = log_fusion_metrics(writer, epoch, 'train', metrics_sum, metrics_df)
                print("Train: ",
                      "total_loss:{:.4f}, pred_loss:{:.4f}, peptide_recon_loss:{:.4f}, hla_recon_loss:{:.4f}, kld_loss:{:.4f}, "
                      "ROC_AUC: {:.4f}, PR_AUC:{:.4f}, Accuracy:{:.4f}, "
                      "Precision: {:.4f}, Recall: {:.4f}, F1: {:.4f}, MCC: {:.4f}"
                      .format(metrics_sum['total_loss'], metrics_sum['pred_loss'],
                              metrics_sum['peptide_recon_loss'], metrics_sum['hla_recon_loss'],
                              metrics_sum['kld_loss'], metrics_sum['auc'], metrics_sum['aupr'], metrics_sum['accuracy'],
                              metrics_sum['precision'], metrics_sum['recall'],
                              metrics_sum['f1'], metrics_sum['mcc']), sep="")
                print("**Train_peptide_recon_acc:{:.4f}, Train_hla_recon_acc:{:.4f}"
                      .format(metrics_sum['peptide_recon_acc'], metrics_sum['hla_recon_acc']), sep="")
            else:
                train_metrics = train_fusion_vae(args, model, train_loader, optimizer, device, beta, task="el")
                metrics_df = log_fusion_metrics(writer, epoch, 'train', train_metrics, metrics_df)
                print("Train: ",
                            "total_loss:{:.4f}, pred_loss:{:.4f}, peptide_recon_loss:{:.4f}, hla_recon_loss:{:.4f}, kld_loss:{:.4f}, "
                            "ROC_AUC: {:.4f}, PR_AUC:{:.4f}, Accuracy:{:.4f}, "
                            "Precision: {:.4f}, Recall: {:.4f}, F1: {:.4f}, MCC: {:.4f}"
                            .format(train_metrics['total_loss'], train_metrics['pred_loss'],
                                   train_metrics['peptide_recon_loss'], train_metrics['hla_recon_loss'],
                                   train_metrics['kld_loss'], train_metrics['auc'], train_metrics['aupr'], train_metrics['accuracy'],
                                   train_metrics['precision'], train_metrics['recall'],
                                   train_metrics['f1'], train_metrics['mcc']), sep="")
                print("**Train_peptide_recon_acc:{:.4f}, Train_hla_recon_acc:{:.4f}"
                      .format(train_metrics['peptide_recon_acc'], train_metrics['hla_recon_acc']), sep="")

            # 验证
            val_metrics = evaluate_fusion_vae(args, model, valid_loader, device, beta, task="el")

            # 测试
            test_metrics = test_fusion_vae(model, test_loader, device, save_dir, task="el", save_file_name=pep_test_file)
            # GBM_test_metrics = test_fusion_vae(model, GBM_test_loader, device)
            # TESLA_test_metrics = test_fusion_vae(model, TESLA_test_loader, device)

            scheduler.step(val_metrics['auc'])
            # scheduler.step(TESLA_test_metrics['auc'])

            # 记录指标(valid + test)
            metrics_df = log_fusion_metrics(writer, epoch, 'val', val_metrics, metrics_df)
            metrics_df = log_fusion_metrics(writer, epoch, 'test', test_metrics, metrics_df)
            # metrics_df = log_fusion_metrics(writer, epoch, 'train', train_metrics, metrics_df)
            # metrics_df = log_fusion_metrics(writer, epoch, 'GBM_test', GBM_test_metrics, metrics_df)
            # metrics_df = log_fusion_metrics(writer, epoch, 'TESLA_test', TESLA_test_metrics, metrics_df)

            # 打印训练结果
            print("Validate: ",
                  "total_loss:{:.4f}, pred_loss:{:.4f}, peptide_recon_loss:{:.4f}, hla_recon_loss:{:.4f}, kld_loss:{:.4f}, "
                  "ROC_AUC: {:.4f}, PR_AUC:{:.4f}, Accuracy:{:.4f}, "
                  "Precision: {:.4f}, Recall: {:.4f}, F1: {:.4f}, MCC: {:.4f}"
                  .format(val_metrics['total_loss'], val_metrics['pred_loss'],
                         val_metrics['peptide_recon_loss'], val_metrics['hla_recon_loss'],
                         val_metrics['kld_loss'], val_metrics['auc'], val_metrics['aupr'], val_metrics['accuracy'],
                         val_metrics['precision'], val_metrics['recall'],
                         val_metrics['f1'], val_metrics['mcc']), sep="")

            print("Test: ",
                  "ROC_AUC: {:.4f}, PR_AUC:{:.4f}, Accuracy:{:.4f},"
                  " Precision: {:.4f}, Recall: {:.4f}, F1: {:.4f}, MCC: {:.4f}"
                  .format(test_metrics['auc'], test_metrics['aupr'], test_metrics['accuracy'],
                          test_metrics['precision'], test_metrics['recall'],
                          test_metrics['f1'], test_metrics['mcc']), sep="")

            print("**Val_peptide_recon_acc:{:.4f}, Val_hla_recon_acc:{:.4f}"
                  .format(val_metrics['peptide_recon_acc'], val_metrics['hla_recon_acc']), sep="")

            # 保存检查点
            if sharding:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_auc': best_val_auc,
                    'train_metrics': metrics_sum,
                    # 'train_metrics': train_metrics,
                    # 'val_metrics': val_metrics,
                    'random_state': {
                        'python': random.getstate(),
                        'numpy': np.random.get_state(),
                        'pytorch': torch.get_rng_state(),
                        'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None
                    },
                    'args': vars(args),
                }
            else:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_auc': best_val_auc,
                    'train_metrics': train_metrics,
                    'random_state': {
                        'python': random.getstate(),
                        'numpy': np.random.get_state(),
                        'pytorch': torch.get_rng_state(),
                        'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None
                    },
                    'args': vars(args),
                }

            if val_metrics['auc'] > best_val_auc:
                print(f'Saving best val checkpoint (AUC:{val_metrics["auc"]:.4f})...')
                torch.save(checkpoint, save_dir + '/best_val_auc.pt')
                best_val_auc = val_metrics['auc']

            # 保存最新的检查点
            torch.save(checkpoint, os.path.join(save_dir, f'checkpoint_latest.pt'))

            if epoch % 5 == 0:
                torch.save(checkpoint, os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pt'))

            early_stopping(val_metrics['total_loss'], model, epoch, optimizer, scheduler, args)
            if early_stopping.early_stop:
                print("Early stopping triggered!")
                break

            for param_group in optimizer.param_groups:
                print(f"Current learning rate: {param_group['lr']}")

            # 格式化数值列为四位小数
            formatted_df = metrics_df.copy()
            numeric_columns = formatted_df.select_dtypes(include=['float64', 'float32']).columns
            formatted_df[numeric_columns] = formatted_df[numeric_columns].round(6)
            formatted_df.to_csv(os.path.join(save_dir, 'training_metrics.csv'), index=False)

        writer.close()
        print(f"训练完成，最佳验证AUC: {best_val_auc:.4f}")

        if args.visualize_peptide:  # 添加命令行参数控制
            print("\n=== 训练后肽段数据可视化 ===")
            # 加载最佳模型进行可视化
            best_model_path = os.path.join(save_dir, 'best_val_auc.pt')
            if os.path.exists(best_model_path):
                print(f"加载最佳模型进行可视化: {best_model_path}")
                checkpoint = torch.load(best_model_path)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()
                print(f"已加载最佳模型 (验证AUC: {checkpoint.get('best_val_auc', 'Unknown'):.4f})")
            else:
                print("未找到最佳模型文件，使用当前模型进行可视化")
                model.eval()

            try:
                vis_summary_after = visualize_peptide_data(model, test_loader, args, save_dir, stage="after_training")
                print(f"训练后可视化完成 - 样本数: {vis_summary_after['total_samples']}, "
                      f"阳性比例: {vis_summary_after['positive_ratio']:.2%}, "
                      f"可分离性: {vis_summary_after['separability_ratio']:.4f}")

                # 比较训练前后的可分离性
                if 'vis_summary_before' in locals():
                    separability_improvement = vis_summary_after['separability_ratio'] - vis_summary_before[
                        'separability_ratio']
                    print(f"\n=== 训练前后对比 ===")
                    print(f"训练前可分离性: {vis_summary_before['separability_ratio']:.4f}")
                    print(f"训练后可分离性: {vis_summary_after['separability_ratio']:.4f}")
                    print(
                        f"可分离性改善: {separability_improvement:+.4f} ({'提升' if separability_improvement > 0 else '下降'})")

            except Exception as e:
                print(f"训练后可视化出错: {e}")

        if args.visualize_motif:
            print("\n=== 训练后motif数据可视化 ===")
            best_model_path = os.path.join(save_dir, 'best_val_auc.pt')
            if os.path.exists(best_model_path):
                print(f"加载最佳模型进行注意力可视化: {best_model_path}")
                checkpoint = torch.load(best_model_path)
                model.load_state_dict(checkpoint['model_state_dict'])
                model.eval()

                try:
                    # 使用测试集进行注意力可视化
                    # attention_summary = visualize_attention_motifs(model, GBM_test_loader, args, save_dir,
                    #                                                stage="GBM_test")
                    # attention_summary_tesla = visualize_attention_motifs(model, TESLA_test_loader, args, save_dir,
                    #                                                      stage="TESLA_test")
                    attention_summary = visualize_attention_motifs(model, test_loader, args, save_dir, stage="test")
                    print(f"注意力motif可视化完成！")
                except Exception as e:
                    print(f"注意力可视化出错: {e}")

            else:
                print("未找到最佳模型文件，使用当前模型进行注意力可视化")
                model.eval()


def log_fusion_metrics(writer, epoch, stage, metrics, metrics_df):
    """记录融合VAE的指标"""
    # 记录到tensorboard
    if 'total_loss' in metrics:
        writer.add_scalar(f'{stage}/total_loss', metrics['total_loss'], epoch)
        writer.add_scalar(f'{stage}/pred_loss', metrics['pred_loss'], epoch)
        writer.add_scalar(f'{stage}/peptide_recon_loss', metrics['peptide_recon_loss'], epoch)
        writer.add_scalar(f'{stage}/hla_recon_loss', metrics['hla_recon_loss'], epoch)
        writer.add_scalar(f'{stage}/kld_loss', metrics['kld_loss'], epoch)

    writer.add_scalar(f'{stage}/auc', metrics['auc'], epoch)
    writer.add_scalar(f'{stage}/aupr', metrics['aupr'], epoch)
    writer.add_scalar(f'{stage}/accuracy', metrics['accuracy'], epoch)
    writer.add_scalar(f'{stage}/precision', metrics['precision'], epoch)
    writer.add_scalar(f'{stage}/recall', metrics['recall'], epoch)
    writer.add_scalar(f'{stage}/f1', metrics['f1'], epoch)
    writer.add_scalar(f'{stage}/mcc', metrics['mcc'], epoch)

    if 'peptide_recon_acc' in metrics:
        writer.add_scalar(f'{stage}/peptide_recon_acc', metrics['peptide_recon_acc'], epoch)
        writer.add_scalar(f'{stage}/hla_recon_acc', metrics['hla_recon_acc'], epoch)

    if epoch not in metrics_df['epoch'].values:
        # 该 epoch 第一次出现，先建一行
        metrics_df = pd.concat(
            [metrics_df, pd.DataFrame([{'epoch': epoch}])],
            ignore_index=True
        )
    row_idx = metrics_df.index[metrics_df['epoch'] == epoch][0]

    for key, value in metrics.items():
        metrics_df.loc[row_idx, f'{stage}_{key}'] = value

    return metrics_df


def save_model_structure(model, save_path):
    """保存模型结构信息到指定文件"""
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("FUSION VAE MODEL ARCHITECTURE SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        # 基本信息
        f.write(f"Model Type: {model.__class__.__name__}\n")
        f.write(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}\n")
        f.write(f"Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n\n")

        # 详细结构
        f.write("DETAILED MODEL STRUCTURE:\n")
        f.write("-" * 50 + "\n")
        f.write(str(model) + "\n\n")

        # 参数统计
        f.write("PARAMETER STATISTICS BY MODULE:\n")
        f.write("-" * 50 + "\n")
        for name, module in model.named_modules():
            if len(list(module.parameters())) > 0:
                params = sum(p.numel() for p in module.parameters())
                f.write(f"{name}: {params:,} parameters\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF FUSION VAE MODEL ARCHITECTURE\n")
        f.write("=" * 80 + "\n")


def compute_beta_annealing(epoch, total_epochs, strategy='linear', max_beta=1.0):
    """计算beta退火值"""
    if strategy == 'constant':
        return max_beta
    elif strategy == 'linear':
        return min(max_beta, epoch / (total_epochs * 0.5))
    elif strategy == 'cosine':
        import math
        return max_beta * (1 - math.cos(math.pi * epoch / total_epochs)) / 2
    elif strategy == 'cyclical':
        import math
        cycle_length = total_epochs // 4
        return max_beta * (1 - math.cos(2 * math.pi * (epoch % cycle_length) / cycle_length)) / 2
    else:
        return max_beta


def visualize_peptide_data(model, test_loader, args, save_dir, stage="test"):
    """可视化肽段阴性阳性数据"""
    print(f"\n=== Starting Peptide Data Visualization ({stage}) ===")

    # Create visualizer
    visualizer = PeptideVisualization(model, device=args.device)

    # Extract latent space representations
    peptide_data = visualizer.extract_peptide_latents(test_loader, max_samples=10000)

    # Create output directory
    vis_output_dir = os.path.join(save_dir, f'peptide_visualization_{stage}')

    # Generate comprehensive report
    summary = visualizer.generate_comprehensive_report(peptide_data, vis_output_dir)

    print(f"Visualization complete! Results saved in: {vis_output_dir}")
    return summary


def visualize_attention_motifs(model, test_loader, args, save_dir, stage="test"):
    """可视化注意力权重motif"""
    print(f"\n=== Starting Attention Motif Visualization ({stage}) ===")

    # 创建可视化器
    visualizer = AttentionMotifVisualizer(model, device=args.device)

    # 提取注意力权重数据
    attention_data = visualizer.extract_attention_weights(test_loader, max_samples=10000)

    # 创建输出目录
    motif_output_dir = os.path.join(save_dir, f'attention_motif_{stage}')

    # 生成综合报告
    # summary = visualizer.generate_comprehensive_motif_report(attention_data, motif_output_dir)
    summary = visualizer.generate_motif_logo_report(attention_data, motif_output_dir)

    print(f"Attention motif visualization complete! Results saved in: {motif_output_dir}")
    return summary

if __name__ == "__main__":
    main()
