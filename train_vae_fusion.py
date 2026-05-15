import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_process_vae_fusion import FusionVAEDataset
from model_vae_fusion import FusionVAENet
from loss_vae_fusion import fusion_loss_function
from sklearn.metrics import *
import os
import pandas as pd
from scipy.stats import spearmanr  # 添加SRCC计算


def train_fusion_vae(args, model, train_loader, optimizer, device, beta, task):
    model.to(device)
    model.train()

    total_loss = 0
    total_pred_loss = 0
    total_pep_recon_loss = 0
    total_hla_recon_loss = 0
    total_kl_loss = 0
    total_pep_acc = 0
    total_hla_acc = 0

    all_labels = []
    all_preds = []

    for batch in tqdm(train_loader, desc=f"Training (β={beta:.3f})", ncols=80):
        peptide_onehot, peptide_esm, hla_onehot, hla_esm, labels, peptide_seq, hla_seq, peptide_mask, hla_type_idx, hla_allele = batch

        peptide_onehot = peptide_onehot.to(device)
        peptide_esm = peptide_esm.to(device)
        hla_onehot = hla_onehot.to(device)
        hla_esm = hla_esm.to(device)
        labels = labels.to(device)
        peptide_mask = peptide_mask.to(device)

        optimizer.zero_grad()

        (prediction, peptide_recon, hla_recon, peptide_onehot_orig, hla_onehot_orig,
         mu_peptide, logvar_peptide, mu_hla, logvar_hla, peptide_mask_orig, attn_weights
         ) = model(peptide_onehot, peptide_esm, hla_onehot, hla_esm, hla_type_idx, peptide_mask, task=task)

        all_preds.append(prediction.cpu().detach().numpy())
        all_labels.append(labels.cpu().numpy())

        # if task == "el":
        if task:
            # 计算损失
            loss_dict = fusion_loss_function(
                args, prediction, labels,
                peptide_recon, peptide_onehot_orig, hla_recon, hla_onehot_orig,
                mu_peptide, logvar_peptide, mu_hla, logvar_hla,
                peptide_mask_orig, task=task
            )

            # 反向传播
            loss_dict['total_loss'].backward()
            optimizer.step()

            # 累计损失
            total_loss += loss_dict['total_loss'].item()
            total_pred_loss += loss_dict['prediction_loss'].item()
            total_pep_recon_loss += loss_dict['peptide_recon_loss'].item()
            total_hla_recon_loss += loss_dict['hla_recon_loss'].item()
            total_kl_loss += loss_dict['kl_loss'].item()
            total_pep_acc += loss_dict['peptide_acc'].item()
            total_hla_acc += loss_dict['hla_acc'].item()

        # elif task == "im":
        #     loss_dict = fusion_loss_function(
        #         args, prediction, labels,
        #         peptide_recon, peptide_onehot_orig, hla_recon, hla_onehot_orig,
        #         mu_peptide, logvar_peptide, mu_hla, logvar_hla,
        #         peptide_mask_orig, task=task
        #     )
        #     # 反向传播
        #     loss_dict['total_loss'].backward()
        #     optimizer.step()
        #
        #     total_loss += loss_dict['total_loss'].item()
        #     total_pred_loss += loss_dict['prediction_loss'].item()
        else:
            raise ValueError("task must be el or im")

        # 计算预测性能指标
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    preds_prob = torch.sigmoid(torch.tensor(all_preds)).numpy()

    precision_curve, recall_curve, thresholds = precision_recall_curve(all_labels, preds_prob)
    f1_scores = 2 * (precision_curve * recall_curve) / (precision_curve + recall_curve + 1e-10)
    best_f1_idx = f1_scores.argmax()
    if best_f1_idx >= len(thresholds):
        best_f1_idx = len(thresholds) - 1
    best_threshold = thresholds[best_f1_idx]
    f1 = f1_scores[best_f1_idx]

    preds_binary = (preds_prob >= best_threshold).astype(int)
    labels_binary = all_labels.reshape(-1)

    aucroc = roc_auc_score(labels_binary, preds_prob)
    aupr = average_precision_score(labels_binary, preds_prob)
    accuracy = accuracy_score(labels_binary, preds_binary)
    precision = precision_score(labels_binary, preds_binary)
    recall = recall_score(labels_binary, preds_binary)
    mcc = matthews_corrcoef(labels_binary, preds_binary)

    num_batches = len(train_loader)
    return {
        'total_loss': total_loss / num_batches,
        'pred_loss': total_pred_loss / num_batches,
        'peptide_recon_loss': total_pep_recon_loss / num_batches,
        'hla_recon_loss': total_hla_recon_loss / num_batches,
        'kld_loss': total_kl_loss / num_batches,
        'peptide_recon_acc': total_pep_acc / num_batches,
        'hla_recon_acc': total_hla_acc / num_batches,
        'auc': aucroc,
        'aupr': aupr,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mcc': mcc
    }


def evaluate_fusion_vae(args, model, val_loader, device, beta, task):
    model.eval()

    total_loss = 0
    total_pred_loss = 0
    total_pep_recon_loss = 0
    total_hla_recon_loss = 0
    total_kl_loss = 0
    total_pep_acc = 0
    total_hla_acc = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Validating (β={beta:.3f})", ncols=80):
            peptide_onehot, peptide_esm, hla_onehot, hla_esm, labels, peptide_seq, hla_seq, peptide_mask, hla_type_idx, hla_allele = batch

            peptide_onehot = peptide_onehot.to(device)
            peptide_esm = peptide_esm.to(device)
            hla_onehot = hla_onehot.to(device)
            hla_esm = hla_esm.to(device)
            labels = labels.to(device)
            peptide_mask = peptide_mask.to(device)
            (
                prediction, peptide_recon, hla_recon,
                peptide_onehot_orig, hla_onehot_orig,
                mu_peptide, logvar_peptide, mu_hla, logvar_hla,
                peptide_mask_orig, attn_weight
            ) = model(peptide_onehot, peptide_esm, hla_onehot, hla_esm, hla_type_idx, peptide_mask, task=task)

            all_preds.append(prediction.cpu().detach().numpy())
            all_labels.append(labels.cpu().numpy())

            # if task =="el":
            if task:
                loss_dict = fusion_loss_function(
                    args, prediction, labels,
                    peptide_recon, peptide_onehot_orig,
                    hla_recon, hla_onehot_orig,
                    mu_peptide, logvar_peptide,
                    mu_hla, logvar_hla,
                    peptide_mask_orig,
                    task=task
                )

                # 累计损失
                total_loss += loss_dict['total_loss'].item()
                total_pred_loss += loss_dict['prediction_loss'].item()
                total_pep_recon_loss += loss_dict['peptide_recon_loss'].item()
                total_hla_recon_loss += loss_dict['hla_recon_loss'].item()
                total_kl_loss += loss_dict['kl_loss'].item()
                total_pep_acc += loss_dict['peptide_acc'].item()
                total_hla_acc += loss_dict['hla_acc'].item()

            elif task == "im":
                loss_dict = fusion_loss_function(
                    args, prediction, labels,
                    peptide_recon, peptide_onehot_orig,
                    hla_recon, hla_onehot_orig,
                    mu_peptide, logvar_peptide,
                    mu_hla, logvar_hla,
                    peptide_mask_orig,
                    task=task
                )

                total_loss += loss_dict['total_loss'].item()
                total_pred_loss += loss_dict['prediction_loss'].item()

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    preds_prob = torch.sigmoid(torch.tensor(all_preds)).numpy()

    precision_curve, recall_curve, thresholds = precision_recall_curve(all_labels, preds_prob)
    f1_scores = 2 * (precision_curve * recall_curve) / (precision_curve + recall_curve + 1e-10)
    best_f1_idx = f1_scores.argmax()
    if best_f1_idx >= len(thresholds):
        best_f1_idx = len(thresholds) - 1
    best_threshold = thresholds[best_f1_idx]
    f1 = f1_scores[best_f1_idx]

    preds_binary = (preds_prob >= best_threshold).astype(int)
    labels_binary = all_labels.reshape(-1)

    aucroc = roc_auc_score(labels_binary, preds_prob)
    aupr = average_precision_score(labels_binary, preds_prob)
    accuracy = accuracy_score(labels_binary, preds_binary)
    precision = precision_score(labels_binary, preds_binary)
    recall = recall_score(labels_binary, preds_binary)
    mcc = matthews_corrcoef(labels_binary, preds_binary)

    num_batches = len(val_loader)
    return {
        'total_loss': total_loss / num_batches,
        'pred_loss': total_pred_loss / num_batches,
        'peptide_recon_loss': total_pep_recon_loss / num_batches,
        'hla_recon_loss': total_hla_recon_loss / num_batches,
        'kld_loss': total_kl_loss / num_batches,
        'peptide_recon_acc': total_pep_acc / num_batches,
        'hla_recon_acc': total_hla_acc / num_batches,
        'auc': aucroc,
        'aupr': aupr,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mcc': mcc
    }


def test_fusion_vae(model, test_loader, device, save_pred_path=None, task="el", ref=False, save_file_name=None):
    """
    测试融合VAE模型，只进行binding预测，不包含重建部分
    """
    model.eval()

    all_preds = []
    all_labels = []

    all_peptides = []
    all_hlas = []

    all_refs = []
    all_pep_lens = []

    with ((torch.no_grad())):
        for batch in tqdm(test_loader, desc="Testing", ncols=60):
            # if ref == True:
            # peptide_onehot, peptide_esm, hla_onehot, hla_esm, labels, peptide_seq, \
            #     hla_seq, peptide_mask, hla_type_idx, hla_allele, iedb_ref, pep_len = batch
            # else:
            peptide_onehot, peptide_esm, hla_onehot, hla_esm, labels, peptide_seq, \
                hla_seq, peptide_mask, hla_type_idx, hla_allele = batch

            peptide_onehot = peptide_onehot.to(device)
            hla_onehot = hla_onehot.to(device)
            peptide_esm = peptide_esm.to(device)
            hla_esm = hla_esm.to(device)
            labels = labels.float().to(device)
            peptide_mask = peptide_mask.to(device)
            hla_type_idx = hla_type_idx.to(device)

            # 只进行编码和预测，不进行重建
            z_peptide, _, _, peptide_fusion_feat = model.peptide_encoder(
                peptide_onehot, peptide_esm, peptide_mask
            )
            z_hla, _, _, hla_fusion_feat = model.hla_encoder(
                hla_onehot, hla_esm
            )
            interaction_feat, _ = model.cross_interaction(
                peptide_fusion_feat, hla_fusion_feat, hla_type_idx
            )

            if task == "el":
                combined_z = torch.cat([z_peptide, z_hla, interaction_feat], dim=1)
                pred = model.predictor(combined_z).squeeze()
            elif task == "im":
                # w_pep, w_hla, w_int = model.im_gate
                # combined_z = torch.cat([
                #     z_peptide * w_pep,
                #     z_hla * w_hla,
                #     interaction_feat * w_int
                # ], dim=1)
                combined_z = torch.cat([
                    z_peptide * 1.0,
                    z_hla * 1.0,
                    interaction_feat * 1.0
                ], dim=1)
                pred = model.im_predictor(combined_z).squeeze()

            all_preds.append(pred.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

            if isinstance(peptide_seq, (list, tuple)):
                all_peptides.extend(peptide_seq)
            else:
                all_peptides.extend(list(peptide_seq))

            if isinstance(hla_allele, (list, tuple)):
                all_hlas.extend(hla_allele)
            else:
                all_hlas.extend(list(hla_allele))

            if ref == True:
                all_peptides.extend(list())
                if isinstance(iedb_ref, (list, tuple)):
                    all_refs.extend(iedb_ref)
                else:
                    all_refs.extend(list(iedb_ref))

                if isinstance(pep_len, (list, tuple)):
                    all_pep_lens.extend([int(x) for x in pep_len])
                else:
                    all_pep_lens.extend([int(x) for x in list(pep_len)])

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        preds_prob = torch.sigmoid(torch.tensor(all_preds)).numpy()

        if save_pred_path:
            # # 对齐长度检查（避免 DataLoader 最后一批 drop_last=False 时长度不一致）
            # n = min(len(all_peptides), len(all_hlas), len(preds_prob), len(all_labels))
            # df_out = pd.DataFrame({
            #     "peptide": all_peptides[:n],
            #     "hla": all_hlas[:n],
            #     "y_true": all_labels[:n].reshape(-1),
            #     "y_score": preds_prob[:n].reshape(-1),  # 概率
            #     "y_logit": all_preds[:n].reshape(-1),  # 原始输出（可选，但建议保留）
            # })
            if ref == True:
                df_out = pd.DataFrame({
                    "iedb_ref": all_refs,
                    "pep_len": all_pep_lens,
                    "peptide": all_peptides,
                    "hla": all_hlas,
                    "y_true": all_labels.reshape(-1),
                    "y_score": np.round(preds_prob.reshape(-1), 4),  # 概率
                    "y_logit": np.round(all_preds.reshape(-1), 4),  # 原始输出
                })
            else:
                df_out = pd.DataFrame({
                    "peptide": all_peptides,
                    "hla": all_hlas,
                    "y_true": all_labels.reshape(-1),
                    "y_score": np.round(preds_prob.reshape(-1), 4),  # 概率
                    "y_logit": np.round(all_preds.reshape(-1), 4),  # 原始输出
                })
            save_pred_path = os.path.abspath(save_pred_path)
            os.makedirs(save_pred_path, exist_ok=True)

            pred_path = os.path.join(save_pred_path, save_file_name)
            df_out.to_csv(pred_path, index=False)

            if ref == True:
                group_cols = ["iedb_ref", "hla", "pep_len"]

                g = df_out.groupby(group_cols, as_index=False).agg(
                    n=("y_true", "size"),
                    pos=("y_true", "sum"),
                    y_score_mean=("y_score", lambda x: round(x.mean(), 4)),  # 保留4位小数
                    y_score_max=("y_score", lambda x: round(x.max(), 4)),  # 保留4位小数
                    y_score_min=("y_score", lambda x: round(x.min(), 4)),
                )

                auc_list = []
                srcc_list = []
                for _, sub in df_out.groupby(group_cols):
                    y = sub["y_true"].values
                    s = sub["y_score"].values
                    if len(np.unique(y)) < 2:
                        auc_list.append(np.nan)
                        srcc_list.append(np.nan)
                    else:
                        auc_list.append(roc_auc_score(y, s))
                        srcc_val, _ = spearmanr(y, s)  # 计算SRCC
                        srcc_list.append(round(srcc_val, 4))  # 保留4位小数

                # 写回（按 groupby 的顺序对齐需要小心；更稳妥是 merge）
                g_auc = (
                    df_out.groupby(group_cols)
                    .apply(lambda sub: round(roc_auc_score(sub["y_true"], sub["y_score"]),4) if sub["y_true"].nunique() > 1 else np.nan)
                    .reset_index(name="auc")
                )
                # 创建SRCC数据框
                g_srcc = (
                    df_out.groupby(group_cols)
                    .apply(lambda sub: round(spearmanr(sub["y_true"], sub["y_score"])[0], 4) if len(
                        np.unique(sub["y_true"])) > 1 else np.nan)
                    .reset_index(name="srcc")
                )
                g = g.merge(g_auc, on=group_cols, how="left")
                g = g.merge(g_srcc, on=group_cols, how="left")

                save_file_name_group = save_file_name.split(".")[0] + "_group.csv"
                g.to_csv(os.path.join(save_pred_path, save_file_name_group), index=False)

        precision_curve, recall_curve, thresholds = precision_recall_curve(all_labels, preds_prob)
        f1_scores = 2 * (precision_curve * recall_curve) / (precision_curve + recall_curve + 1e-10)
        best_f1_idx = f1_scores.argmax()
        if best_f1_idx >= len(thresholds):
            best_f1_idx = len(thresholds) - 1
        best_threshold = thresholds[best_f1_idx]
        f1 = f1_scores[best_f1_idx]

        preds_binary = (preds_prob >= best_threshold).astype(int)
        labels_binary = all_labels.reshape(-1)

        aucroc = roc_auc_score(labels_binary, preds_prob)
        aupr = average_precision_score(labels_binary, preds_prob)
        accuracy = accuracy_score(labels_binary, preds_binary)
        precision = precision_score(labels_binary, preds_binary)
        recall = recall_score(labels_binary, preds_binary)
        mcc = matthews_corrcoef(labels_binary, preds_binary)

    return {
        'auc': aucroc,
        'aupr': aupr,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mcc': mcc
    }


def train_immunogenicity_transfer(args, model, train_loader, optimizer, device):
    """免疫原性迁移学习训练"""
    model.to(device)
    model.train()

    # # 设置冻结状态
    # if freeze_backbone:
    #     model.freeze_encoders()
    # else:
    #     model.unfreeze_encoders()

    total_loss = 0
    all_labels = []
    all_preds = []

    # 使用FocalLoss
    from loss_vae_fusion import FocalLoss
    criterion = FocalLoss(gamma=1.3, alpha=0.7)

    for batch in tqdm(train_loader, desc="Transfer Learning", ncols=80):
        peptide_onehot, peptide_esm, hla_onehot, hla_esm, labels, peptide_seq, hla_seq, peptide_mask, hla_type_idx, hla_allele = batch

        # 移动到设备
        peptide_onehot = peptide_onehot.to(device)
        peptide_esm = peptide_esm.to(device)
        hla_onehot = hla_onehot.to(device)
        hla_esm = hla_esm.to(device)
        labels = labels.to(device)
        peptide_mask = peptide_mask.to(device)

        optimizer.zero_grad()

        # 前向传播（免疫原性任务）
        (prediction, _, _, _, _, _, _, _, _, _, _) = model(
            peptide_onehot, peptide_esm, hla_onehot, hla_esm,
            hla_type_idx, peptide_mask, task='im'
        )

        # 计算损失
        loss = criterion(prediction, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        all_preds.append(prediction.cpu().detach().numpy())
        all_labels.append(labels.cpu().numpy())

    # 计算指标
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    preds_prob = torch.sigmoid(torch.tensor(all_preds)).numpy()

    precision_curve, recall_curve, thresholds = precision_recall_curve(all_labels, preds_prob)
    f1_scores = 2 * (precision_curve * recall_curve) / (precision_curve + recall_curve + 1e-10)
    best_f1_idx = f1_scores.argmax()
    if best_f1_idx >= len(thresholds):
        best_f1_idx = len(thresholds) - 1
    best_threshold = thresholds[best_f1_idx]
    f1 = f1_scores[best_f1_idx]

    preds_binary = (preds_prob >= best_threshold).astype(int)
    labels_binary = all_labels.reshape(-1)

    aucroc = roc_auc_score(labels_binary, preds_prob)
    aupr = average_precision_score(labels_binary, preds_prob)
    accuracy = accuracy_score(labels_binary, preds_binary)
    precision = precision_score(labels_binary, preds_binary)
    recall = recall_score(labels_binary, preds_binary)
    mcc = matthews_corrcoef(labels_binary, preds_binary)

    # num_batches = len(train_loader)

    return {
        'total_loss': total_loss / len(train_loader),
        'auc': aucroc,
        'aupr': aupr,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mcc': mcc
    }


def test_immunogenicity_transfer(model, test_loader, device):
    """免疫原性迁移学习测试"""
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing", ncols=80):
            peptide_onehot, peptide_esm, hla_onehot, hla_esm, labels, peptide_seq, hla_seq, peptide_mask, hla_type_idx, hla_allele = batch

            # 移动到设备
            peptide_onehot = peptide_onehot.to(device)
            peptide_esm = peptide_esm.to(device)
            hla_onehot = hla_onehot.to(device)
            hla_esm = hla_esm.to(device)
            peptide_mask = peptide_mask.to(device)

            # 前向传播
            (prediction, _, _, _, _, _, _, _, _, _, _) = model(
                peptide_onehot, peptide_esm, hla_onehot, hla_esm,
                hla_type_idx, peptide_mask, task='im'
            )

            predictions = torch.sigmoid(prediction).cpu().numpy()
            all_predictions.extend(predictions)
            all_labels.extend(labels.numpy())

    all_preds = np.concatenate(all_predictions)
    all_labels = np.concatenate(all_labels)

    preds_prob = torch.sigmoid(torch.tensor(all_preds)).numpy()

    precision_curve, recall_curve, thresholds = precision_recall_curve(all_labels, preds_prob)
    f1_scores = 2 * (precision_curve * recall_curve) / (precision_curve + recall_curve + 1e-10)
    best_f1_idx = f1_scores.argmax()
    if best_f1_idx >= len(thresholds):
        best_f1_idx = len(thresholds) - 1
    best_threshold = thresholds[best_f1_idx]
    f1 = f1_scores[best_f1_idx]

    preds_binary = (preds_prob >= best_threshold).astype(int)
    labels_binary = all_labels.reshape(-1)

    aucroc = roc_auc_score(labels_binary, preds_prob)
    aupr = average_precision_score(labels_binary, preds_prob)
    accuracy = accuracy_score(labels_binary, preds_binary)
    precision = precision_score(labels_binary, preds_binary)
    recall = recall_score(labels_binary, preds_binary)
    mcc = matthews_corrcoef(labels_binary, preds_binary)

    return {
        'auc': aucroc,
        'aupr': aupr,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mcc': mcc
    }
