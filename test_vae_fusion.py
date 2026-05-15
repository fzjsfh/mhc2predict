import argparse
import os
import random
import gc

import pandas as pd
import torch
import numpy as np
from tqdm import tqdm

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, matthews_corrcoef


from torch.utils.data import DataLoader

from preprocess_dataset import preprocess_dataset
from train_vae_fusion import test_fusion_vae  # 你原来的指标函数（保留）
from model_vae_fusion import FusionVAENet
from data_process_vae_fusion import FusionVAEDataset



# =========================
# 1) 固定随机种子（推理也建议固定）
# =========================
def set_seed(seed: int = 2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 让 cudnn 更可复现（略慢，但推理影响很小）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================
# 2) 离线测试：保存 peptide/hla/pred/label
#    说明：按你 train_fusion_vae 的 batch 顺序解析
# =========================
@torch.no_grad()
def test_fusion_vae_save_preds(model, test_loader, device, save_csv_path: str):
    """
    直接在 test_loader 上推理并保存：
    peptide, hla, y_true, y_score(sigmoid), y_logit
    """
    model.eval()

    all_logits = []
    all_labels = []
    all_peptides = []
    all_hlas = []

    for batch in tqdm(test_loader, desc="Infer & Save", ncols=80):
        # 你的 FusionVAEDataset 在 train_vae_fusion.py 里 test_fusion_vae 的 batch 解包顺序是：
        # peptide_onehot, peptide_esm, hla_onehot, hla_esm, labels, peptide_seq, hla_seq, peptide_mask, hla_type_idx
        peptide_onehot, peptide_esm, hla_onehot, hla_esm, labels, peptide_seq, hla_seq, peptide_mask, hla_type_idx, hla_allele = batch

        peptide_onehot = peptide_onehot.to(device)
        peptide_esm = peptide_esm.to(device)
        hla_onehot = hla_onehot.to(device)
        hla_esm = hla_esm.to(device)
        labels = labels.float().to(device)
        peptide_mask = peptide_mask.to(device)
        hla_type_idx = hla_type_idx.to(device)

        # 与你 test_fusion_vae 一致：只做 binding 预测（不做重构）
        z_peptide, _, _, peptide_fusion_feat = model.peptide_encoder(peptide_onehot, peptide_esm, peptide_mask)
        z_hla, _, _, hla_fusion_feat = model.hla_encoder(hla_onehot, hla_esm)
        interaction_feat, _ = model.cross_interaction(peptide_fusion_feat, hla_fusion_feat, hla_type_idx)

        combined_z = torch.cat([z_peptide, z_hla, interaction_feat], dim=1)

        if hasattr(model, "predictor"):
            logit = model.predictor(combined_z).squeeze()
        else:
            logit = model.im_predictor(combined_z).squeeze()

        all_logits.append(logit.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

        # peptide_seq / hla_seq 预计是 list[str] 或 np.array[str]
        if isinstance(peptide_seq, (list, tuple)):
            all_peptides.extend(peptide_seq)
        else:
            all_peptides.extend(list(peptide_seq))

        if isinstance(hla_allele, (list, tuple)):
            all_hlas.extend(hla_allele)
        else:
            all_hlas.extend(list(hla_allele))

    y_logit = np.concatenate(all_logits).reshape(-1)
    y_true = np.concatenate(all_labels).reshape(-1).astype(np.int32)
    y_score = 1 / (1 + np.exp(-y_logit))  # sigmoid

    # 对齐长度（防止异常情况）
    n = min(len(all_peptides), len(all_hlas), len(y_true), len(y_score), len(y_logit))

    out_df = pd.DataFrame({
        "peptide": all_peptides[:n],
        "hla": all_hlas[:n],
        "y_true": y_true[:n],
        "y_score": y_score[:n],
        "y_logit": y_logit[:n],
    })

    os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
    out_df.to_csv(save_csv_path, index=False)
    print(f"✓ Saved predictions CSV: {save_csv_path}")
    return out_df


def calculate_spearman_correlation(csv_file_path):
    """
    计算预测结果中的斯皮尔曼相关性系数
    """
    # 读取CSV文件
    df = pd.read_csv(csv_file_path)

    # 检查必需的列是否存在
    required_cols = ['y_true', 'y_score', 'y_logit']
    for col in required_cols:
        if col not in df.columns:
            print(f"错误: 缺少列 '{col}'")
            return None

    # 计算斯皮尔曼相关性系数
    spearman_corr, spearman_p_value = spearmanr(df['y_true'], df['y_score'])

    print(f"斯皮尔曼相关性系数: {spearman_corr:.8f}")
    print(f"p值: {spearman_p_value:.8f}")

    # 也可以计算y_logit和y_true的相关性
    spearman_corr_logit, spearman_p_value_logit = spearmanr(df['y_true'], df['y_logit'])
    print(f"y_logit 与 y_true 的斯皮尔曼相关性系数: {spearman_corr_logit:.8f}")
    print(f"y_logit 的 p值: {spearman_p_value_logit:.8f}")

    return spearman_corr, spearman_p_value

def main():
    parser = argparse.ArgumentParser()

    # ====== 你原来的参数保留（只截取与你推理相关的）======
    parser.add_argument('--num_runs', type=int, default=1, help='推理建议=1；多次运行只用于统计方差')
    parser.add_argument('--model_type', type=str, default='vae', choices=['vae', 'v3'], help='测试的模型类型')

    parser.add_argument('--max_hla_len', type=int, default=34)
    parser.add_argument('--max_pep_len', type=int, default=25)
    parser.add_argument('--num_filters', type=int, default=64)
    parser.add_argument('--esm_dim', type=int, default=1280)
    parser.add_argument('--onehot_dim', type=int, default=21)
    parser.add_argument('--fusion_dim', type=int, default=256)

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda')

    parser.add_argument('--latent_dim', type=int, default=64)
    parser.add_argument('--peptide_latent_dim', type=int, default=64)
    parser.add_argument('--hla_latent_dim', type=int, default=32)

    parser.add_argument('--pred_weight', type=float, default=1.0)
    parser.add_argument('--pep_recon_weight', type=float, default=3.0)
    parser.add_argument('--hla_recon_weight', type=float, default=0.5)
    parser.add_argument('--kld_weight', type=float, default=0.2)
    parser.add_argument('--dropout', type=float, default=0.2)

    parser.add_argument('--lamda', type=float, default=-3)

    # ====== 新增：固定 seed + 输出路径 ======
    parser.add_argument('--seed', type=int, default=2025, help='固定随机种子')
    parser.add_argument('--save_pred', action='store_true', help='是否保存测试集样本级预测CSV')
    args = parser.parse_args()

    args.save_pred = True

    # 1) 在任何 DataLoader / 模型前固定种子
    set_seed(2025)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, seed={args.seed}, model_type={args.model_type}")

    if args.model_type != "vae":
        raise ValueError("当前需求是 FusionVAE（vae），如需 v3 另行适配。")

    # 模型目录与 model_paths
    # model_folder = "./saves/BindingPred/2025-08-20_10:21_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3"
    # model_folder = "./saves/BindingPred/2025-12-31_10_50_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3_full"  # full
    # model_folder = "./saves/BindingPred/2025-11-20_10:40_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3_esm" # esm消融
    # model_folder = "./saves/BindingPred/2025-11-20_10:44_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3_attention"  #attention消融
    # model_folder = "./saves/BindingPred/2025-11-21_14:43_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3_vae_recon"  # vae重构消融
    # model_folder = "./saves/BindingPred/2026-01-08_15:24_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3_gatedconv"  # gatedconv消融
    # model_folder = "./saves/BindingPred/2026-01-12_11:01_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3_focalloss"  # focal loss消融
    model_folder = "./saves/BindingPred/2026-05-13_18:37_fusion_vae_batch64_num_filters64_lr0.0001_lamda-3"  # im backbone_lr—0.1
    # model_folder = "./saves/BindingPred/2026-01-12_19:13_transfer_learning_batch128_lr0.0001_wo_backbone"  # im w/o backbone_
    # model_folder = "./saves/BindingPred/2026-01-28_15:20_transfer_learning_batch128_lr0.0001_bigmhc_data" # bigmhc_im_traindata
    model_paths = [
        f"{model_folder}/best_val_auc.pt",
        # f"{model_folder}/early_stop_model.pt",
        # f"{model_folder}/best_val_auc.pt",
        # f"{model_folder}/checkpoint_epoch_40.pt",
        # f"{model_folder}/checkpoint_epoch_35.pt",
        # f"{model_folder}/checkpoint_epoch_45.pt",
    ]

    more_length_flag = False
    if more_length_flag == True:
        peptide_lengths = [8, 9, 10, 11]

        for pep_len in peptide_lengths:
            test_peptide_features = f'./dataset/processed/conv_test_peptide_features_esm2_pep{pep_len}.pt'
            test_hla_features = f'./dataset/processed/conv_test_hla_features_esm2_pep{pep_len}.pt'
            test_combination = f'./dataset/processed/conv_test_combination_esm2_pep{pep_len}.csv'

            if not (os.path.exists(test_peptide_features) and os.path.exists(test_hla_features) and os.path.exists(test_combination)):
                print(f"[Skip] Missing test files for pep_len={pep_len}")
                continue

            test_dataset = FusionVAEDataset(
                peptide_feature_file=test_peptide_features,
                hla_feature_file=test_hla_features,
                combination_file=test_combination,
                dataset="test"
            )

            # 推理阶段 shuffle 必须 False，保证保存顺序可复现
            test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

            for model_path in model_paths:
                if not os.path.exists(model_path):
                    print(f"[Skip] Missing model: {model_path}")
                    continue

                print(f"\n=== pep_len={pep_len} | model={os.path.basename(model_path)} ===")

                # 加载模型
                model = FusionVAENet(args, args.num_filters)
                ckpt = torch.load(model_path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"], strict=False)
                model.to(device)

                # （可选）先跑一次指标（你原来的函数）
                test_metrics = test_fusion_vae(model, test_loader, device, task="el")
                print("Metrics:", {k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in test_metrics.items()})

                # 保存样本级输出（peptide/hla/pred/label）
                if args.save_pred:
                    # model_folder = 保存该 checkpoint 的目录
                    model_folder = os.path.dirname(model_path)

                    # 在 model_folder 下创建 predictions 子目录
                    pred_dir = os.path.join(model_folder, "predictions")
                    os.makedirs(pred_dir, exist_ok=True)

                    # 每个 peptide 长度一个文件（更清晰）
                    out_csv = os.path.join(
                        pred_dir,
                        f"pep{pep_len}_test_preds.csv"
                    )

                    test_fusion_vae_save_preds(
                        model,
                        test_loader,
                        device,
                        save_csv_path=out_csv
                    )

                # 清理
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
    else:
        # ===== 单套测试集文件（不按长度拆分）=====
        # test_peptide_features = './dataset/processed/GBM_test_peptide_features_esm2.pt'
        # test_hla_features = './dataset/processed/GBM_test_hla_features_esm2.pt'
        # test_combination = './dataset/processed/GBM_test_combination_esm2.csv'
        # test_peptide_features = './dataset/processed/TESLA_test_peptide_features_esm2.pt'
        # test_hla_features = './dataset/processed/TESLA_test_hla_features_esm2.pt'
        # test_combination = './dataset/processed/TESLA_test_combination_esm2.csv'
        # test_peptide_features = './dataset/processed/bigmhc_im_test_peptide_features_esm2.pt'
        # test_hla_features = './dataset/processed/bigmhc_im_test_hla_features_esm2.pt'
        # test_combination = './dataset/processed/bigmhc_im_test_combination_esm2.csv'
        # # EL 测试集
        # test_peptide_features = './dataset/processed/conv_test_peptide_features_esm2.pt'
        # test_hla_features = './dataset/processed/conv_test_hla_features_esm2.pt'
        # test_combination = './dataset/processed/conv_test_combination_esm2.csv'

        # pep_test_file = "bigmhc_im_test.csv"
        pep_test_file = "mhc2_test.csv"
        hla_seq_csv = "mhc2_pseudosequence.csv"

        root = "./dataset"
        test_com, test_pep, test_hla = (
            preprocess_dataset(root, pep_test_file, hla_seq_csv, device, "esm2", "test"))

        test_dataset = FusionVAEDataset(
            peptide_feature_file=test_pep,
            hla_feature_file=test_hla,
            combination_file=test_com,
            dataset="test"
        )

        # 推理阶段 shuffle=False，保证可复现
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

        for model_path in model_paths:
            if not os.path.exists(model_path):
                print(f"[Skip] Missing model: {model_path}")
                continue

            print(f"\n=== test_all | model={os.path.basename(model_path)} ===")

            model = FusionVAENet(args, args.num_filters)
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            model.to(device)

            if args.save_pred:
                pred_dir = os.path.join(model_folder, "predictions")
                os.makedirs(pred_dir, exist_ok=True)
                out_csv = os.path.join(
                    pred_dir,
                    pep_test_file
                )
                test_metrics = test_fusion_vae(model, test_loader, device, save_pred_path=pred_dir,
                                               task="el", ref=False,save_file_name=pep_test_file)

                spearman_result = calculate_spearman_correlation(out_csv)

                print("Metrics:", {k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in test_metrics.items()})
                if spearman_result:
                    corr, p_value = spearman_result
                    print(f"斯皮尔曼相关性系数: {corr:.4f}, p值: {p_value:}")

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()


if __name__ == "__main__":
    main()
