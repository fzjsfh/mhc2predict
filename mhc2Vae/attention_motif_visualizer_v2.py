import argparse
import os
import math
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import matplotlib as mpl
import matplotlib.transforms as mtransforms

try:
    import logomaker
    HAS_LOGOMAKER = True
except Exception:
    HAS_LOGOMAKER = False

AA_LIST = [
    'A','R','N','D','C','E','Q','G','H','I','L','K','M','F','P','S','T','W','Y','V'
]
AA_SET = set(AA_LIST)
IDX_MAP = {aa: i for i, aa in enumerate(AA_LIST)}

COOLORS = [
    "#D9ED92",
    "#B5E48C",
    "#99D98C",
    "#76C893",
    "#52B69A",
    "#34A0A4",
    "#168AAD",
    "#1A759F",
    "#1E6091",
    "#184E77",
]

coolors_cmap = mpl.colors.LinearSegmentedColormap.from_list(
    "coolors_greenblue",
    COOLORS,
    N=256
)


def _aggregate_heads(attn: np.ndarray, agg: str = 'mean') -> np.ndarray:
    """Aggregate multi-head attention if input is 4D (N, H, Lp, Lh)."""
    if attn.ndim == 4:
        if agg == 'max':
            attn = attn.max(axis=1)
        else:
            attn = attn.mean(axis=1)
    return attn  # (N, Lp, Lh)


def _reduce_attn_to_pos_weight(attn: np.ndarray, reduction: str = 'entropy') -> np.ndarray:
    """Reduce cross-attention at each peptide position to a scalar weight.
    - attn: (N, Lp, Lh), assumed softmax-like across Lh.
    - reduction: 'entropy' or 'max'.
    """
    eps = 1e-12
    if reduction == 'max':
        return attn.max(axis=2)  # (N, Lp)
    # entropy-based: w = 1 - H/log(Lh)
    p = attn.clip(eps, None)
    H = -(p * np.log(p)).sum(axis=2)
    Lh = attn.shape[2]
    return 1.0 - H / math.log(Lh)


def _seqs_to_indices(seqs: List[str], Lp: int) -> List[List[int]]:
    out: List[List[int]] = []
    for s in seqs:
        row = []
        for j in range(Lp):
            if j < len(s) and s[j] in AA_SET:
                row.append(IDX_MAP[s[j]])
            else:
                row.append(-1)  # mask for pad/unknown
        out.append(row)
    return out


def _build_pfm(attn_pos_w: np.ndarray, seq_indices: List[List[int]], labels: np.ndarray,
               target_label: int, normalize_per_sample: bool = True) -> np.ndarray:
    N, Lp = attn_pos_w.shape
    pfm = np.zeros((Lp, len(AA_LIST)), dtype=np.float64)
    for i in range(N):
        if int(labels[i]) != target_label:
            continue
        w = attn_pos_w[i]
        if normalize_per_sample:
            s = w.sum()
            if s > 0:
                w = w / s
        for j in range(Lp):
            idx = seq_indices[i][j]
            if idx >= 0:
                pfm[j, idx] += w[j]
    return pfm


def _pfm_to_ppm(pfm: np.ndarray) -> np.ndarray:
    col_sums = pfm.sum(axis=1, keepdims=True)
    ppm = np.divide(pfm, np.where(col_sums == 0, 1.0, col_sums))
    return ppm


def _ppm_to_information(ppm: np.ndarray) -> np.ndarray:
    eps = 1e-12
    p = ppm.clip(eps, None)
    H = -(p * np.log2(p)).sum(axis=1, keepdims=True)
    IC = math.log2(len(AA_LIST)) - H  # per-position scalar
    return ppm * IC  # information-weighted heights


def _plot_logo(matrix: np.ndarray, kind: str, out_path: str, pep_positions: int = 9):
    df = pd.DataFrame(matrix, columns=AA_LIST)
    df['pos'] = np.arange(1, df.shape[0] + 1)
    df = df.set_index('pos')
    df = df.iloc[:pep_positions]

    plt.figure(figsize=(max(6, pep_positions * 0.5), 4))
    if HAS_LOGOMAKER:
        logo = logomaker.Logo(df, color_scheme='chemistry', width=0.85)
        logo.style_glyphs(pad=0.01)

        ax = logo.ax
        plt.title(f'{kind} sequence logo')
        ax.set_xlabel('Position')
        ax.set_ylabel('Information')

        ax.set_xlim(0.5, pep_positions + 0.5)
        ax.set_xticks(range(1, pep_positions + 1))
        ax.set_xticklabels([str(i) for i in range(1, pep_positions + 1)])

        plt.tight_layout()
        plt.savefig(out_path, format='svg')
        # plt.savefig(out_path, format='png')
        png_path = out_path.replace(".svg", ".png")
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        print("Logo generation failed, falling back to heatmap.")
        sns.heatmap(df.T, cmap='viridis')
        plt.title(f'{kind} logo (heatmap fallback)')
        plt.tight_layout()
        plt.savefig(out_path, format='svg')
        plt.close()

def _plot_heatmap(matrix: np.ndarray, title: str, out_path: str, pep_positions: int = 9):

    df = pd.DataFrame(matrix, columns=AA_LIST)
    df = df.iloc[:pep_positions]

    plt.figure(figsize=(max(6, pep_positions * 0.5), 4))
    # plt.subplots(figsize=(pep_positions * 0.5, 3))
    # plt.figure(figsize=(5.0, 3.0))

    # 显式控制颜色范围，避免整体偏暗
    vmin = 0
    # vmax = np.percentile(df.values, 95)
    vmax = df.values.max()
    ax = sns.heatmap(
        df.T,
        cmap=coolors_cmap,
        vmin=vmin,
        vmax=vmax,
        cbar=True,
        linewidths=0.3,
        linecolor="white"
    )

    ax.set_title(title)
    ax.set_xlabel("Position")
    ax.set_ylabel("Amino Acid")

    # ax.set_xticks(range(1, pep_positions + 1))
    # ax.set_xticklabels([str(i) for i in range(1, pep_positions + 1)])
    ax.set_xticks([i + 0.5 for i in range(pep_positions)])
    ax.set_xticklabels([str(i) for i in range(1, pep_positions + 1)])

    ax.set_xlim(0, pep_positions)

    plt.tight_layout()
    plt.savefig(out_path, format="svg")

    png_path = out_path.replace(".svg", ".png")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()


def _save_csv(matrix: np.ndarray, out_path: str):
    df = pd.DataFrame(matrix, columns=AA_LIST)
    df.insert(0, 'pos', np.arange(1, df.shape[0] + 1))
    df.to_csv(out_path, index=False)


class AttentionMotifVisualizer:
    """轻量版 Attention 可视化器（v2），接口与旧版相同：
    - extract_attention_weights(dataloader, max_samples)
    - generate_motif_logo_report(attention_data, output_dir, ...)
    仅依赖 numpy/pandas/matplotlib/seaborn/logomaker（可选）。
    """

    def __init__(self, model, device: str = 'cpu'):
        self.model = model
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        if hasattr(self.model, 'to'):
            self.model.to(self.device)
        self.model.eval()



    @torch.no_grad()
    def extract_attention_weights(self, dataloader, max_samples: int = 10000) -> Dict:
        """与旧版相同的接口：返回 attention_data 字典。
        期望 batch 结构为：
        (peptide_onehot, peptide_esm, hla_onehot, hla_esm, label, peptide_seq, hla_seq, peptide_mask, hla_type_idx)
        模型前向：self.model(..., task='binding')，返回 (..., attn_weights) 末尾。
        """
        attention_weights: List[np.ndarray] = []
        peptide_sequences: List[str] = []
        hla_sequences: List[str] = []
        labels: List[float] = []
        predictions: List[float] = []
        hla_alleles: List[str] = []
        sample_count = 0
        for batch_idx, batch in enumerate(dataloader):
            if max_samples and sample_count >= max_samples:
                break

            (peptide_onehot, peptide_esm, hla_onehot, hla_esm, label, peptide_seq,
             hla_seq, peptide_mask, hla_type_idx, hla_allele) = batch

            # move to device
            peptide_onehot = peptide_onehot.to(self.device)
            peptide_esm = peptide_esm.to(self.device)
            hla_onehot = hla_onehot.to(self.device)
            hla_esm = hla_esm.to(self.device)
            peptide_mask = peptide_mask.to(self.device)
            hla_type_idx = hla_type_idx.to(self.device)

            outputs = self.model(
                peptide_onehot, peptide_esm, hla_onehot, hla_esm,
                hla_type_idx, peptide_mask, task='binding'
            )
            prediction = outputs[0]
            attn_weights = outputs[-1]

            if attn_weights is not None:
                attention_weights.append(attn_weights.detach().cpu().numpy())
                peptide_sequences.extend(list(peptide_seq))
                hla_sequences.extend(list(hla_seq))
                hla_alleles.extend(list(hla_allele))
                labels.extend(list(label.detach().cpu().numpy()))
                predictions.extend(list(prediction.detach().cpu().numpy()))
                sample_count += len(peptide_seq)

        result = {
            'attention_weights': np.concatenate(attention_weights, axis=0) if attention_weights else np.empty((0, 0, 0)),
            'peptide_sequences': peptide_sequences,
            'hla_sequences': hla_sequences,
            'hla_alleles': hla_alleles,
            'labels': np.array(labels),
            'predictions': np.array(predictions)
        }
        return result

    def generate_motif_logo_report_by_allele(
            self,
            attention_data: Dict,
            output_dir: str,
            allele_col: str = "hla_alleles",
            top_k: int = 10,
            min_samples: int = 50,
            **kwargs
    ):
        os.makedirs(output_dir, exist_ok=True)

        alleles = np.array(attention_data[allele_col])
        labels = np.asarray(attention_data["labels"])

        # 统计 allele 次数，选 top_k 且样本数>=min_samples
        vc = pd.Series(alleles).value_counts()
        selected = [a for a in vc.index.tolist() if vc[a] >= min_samples][:top_k]

        summaries = {}
        for a in selected:
            idx = np.where(alleles == a)[0]
            sub = {
                "attention_weights": attention_data["attention_weights"][idx],
                "peptide_sequences": [attention_data["peptide_sequences"][i] for i in idx],
                "hla_sequences": [attention_data["hla_sequences"][i] for i in idx],
                "labels": attention_data["labels"][idx],
                "predictions": attention_data["predictions"][idx] if "predictions" in attention_data else None,
            }

            safe = str(a).replace("*", "_").replace(":", "_").replace("/", "_")
            out_a = os.path.join(output_dir, f"allele_{safe}")

            # 复用原来的单组绘图逻辑
            summaries[a] = self.generate_motif_logo_report(
                sub,
                output_dir=out_a,
                **kwargs
            )

        return summaries

    def generate_motif_logo_report(self,
                                   attention_data: Dict,
                                   output_dir: str,
                                   reduction: str = 'entropy',
                                   head_agg: str = 'mean',
                                   normalize_per_sample: bool = True,
                                   pos_pred_threshold: Optional[float] = None,
                                   neg_pred_threshold: Optional[float] = None) -> Dict:
        """根据 attention_data 生成阳性/阴性 motif logo 与全局热图，并导出矩阵 CSV。"""
        os.makedirs(output_dir, exist_ok=True)
        attn = np.asarray(attention_data.get('attention_weights'))
        seqs = list(attention_data.get('peptide_sequences', []))
        labels = np.asarray(attention_data.get('labels'))
        preds = np.asarray(attention_data.get('predictions')) if 'predictions' in attention_data else None

        if attn.size == 0:
            return {
                'total_samples': 0,
                'positive_samples': 0,
                'negative_samples': 0,
                'pep_len': 0,
                'hla_len': 0,
                'logomaker_installed': HAS_LOGOMAKER,
                'output_dir': output_dir,
                'note': 'No attention weights available.'
            }

        # 预测值过滤（可选）
        if preds is not None:
            mask = np.ones_like(labels, dtype=bool)
            if pos_pred_threshold is not None:
                mask = mask & ~((labels == 1) & (preds < pos_pred_threshold))
            if neg_pred_threshold is not None:
                mask = mask & ~((labels == 0) & (preds > neg_pred_threshold))
            attn = attn[mask]
            seqs = [s for i, s in enumerate(seqs) if mask[i]]
            labels = labels[mask]
            preds = preds[mask]

        # 多头聚合
        attn = _aggregate_heads(attn, head_agg)
        N, Lp, Lh = attn.shape
        seq_indices = _seqs_to_indices(seqs, Lp)

        # 位置权重
        pos_w = _reduce_attn_to_pos_weight(attn, reduction)

        # 分别构建 PFM
        pfm_pos = _build_pfm(pos_w, seq_indices, labels, target_label=1, normalize_per_sample=normalize_per_sample)
        pfm_neg = _build_pfm(pos_w, seq_indices, labels, target_label=0, normalize_per_sample=normalize_per_sample)

        ppm_pos = _pfm_to_ppm(pfm_pos)
        ppm_neg = _pfm_to_ppm(pfm_neg)
        info_pos = _ppm_to_information(ppm_pos)
        info_neg = _ppm_to_information(ppm_neg)

        # 保存 CSV
        _save_csv(pfm_pos, os.path.join(output_dir, 'pos_pfm.csv'))
        _save_csv(ppm_pos, os.path.join(output_dir, 'pos_ppm.csv'))
        _save_csv(info_pos, os.path.join(output_dir, 'pos_information_matrix.csv'))
        _save_csv(pfm_neg, os.path.join(output_dir, 'neg_pfm.csv'))
        _save_csv(ppm_neg, os.path.join(output_dir, 'neg_ppm.csv'))
        _save_csv(info_neg, os.path.join(output_dir, 'neg_information_matrix.csv'))

        # 绘制 logos
        _plot_logo(ppm_pos, 'Probability (Positive)', os.path.join(output_dir, 'pos_logo_probability.svg'))
        _plot_logo(info_pos, 'Information (Positive)', os.path.join(output_dir, 'pos_logo_information.svg'))
        _plot_logo(ppm_neg, 'Probability (Negative)', os.path.join(output_dir, 'neg_logo_probability.svg'))
        _plot_logo(info_neg, 'Information (Negative)', os.path.join(output_dir, 'neg_logo_information.svg'))

        # 全局热图（AA×Position，使用 PFM）
        _plot_heatmap(pfm_pos, 'Global AA Heatmap (Positive)', os.path.join(output_dir, 'pos_global_heatmap.svg'))
        _plot_heatmap(pfm_neg, 'Global AA Heatmap (Negative)', os.path.join(output_dir, 'neg_global_heatmap.svg'))

        summary = {
            'total_samples': int(N),
            'positive_samples': int((labels == 1).sum()),
            'negative_samples': int((labels == 0).sum()),
            'pep_len': int(Lp),
            'hla_len': int(Lh),
            'logomaker_installed': HAS_LOGOMAKER,
            'output_dir': output_dir
        }
        return summary

if __name__ == "__main__":
    import argparse
    import torch
    from torch.utils.data import DataLoader

    from model_vae_fusion import FusionVAENet
    from data_process_vae_fusion import FusionVAEDataset

    parser = argparse.ArgumentParser(description="Attention motif visualization")

    # parser.add_argument("--model_path", type=str,
    #                     default="./saves/BindingPred/2025-12-28_00:15_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3/checkpoint_epoch_15.pt",
    #                     help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--model_path", type=str,
                        default="./saves/BindingPred/2026-01-08_15:24_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3/best_val_auc.pt",
                        help="Path to trained model checkpoint (.pt)")

    parser.add_argument("--peptide_features", type=str, default="./dataset/processed/conv_test_peptide_features_esm2_pep9.pt")
    parser.add_argument("--hla_features", type=str, default="./dataset/processed/conv_test_hla_features_esm2_pep9.pt")
    parser.add_argument("--combination_file", type=str, default="./dataset/processed/conv_test_combination_esm2_pep9.csv")
    # parser.add_argument("--output_dir", type=str,
    #                     default="./saves/BindingPred/2025-12-28_00:15_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3/attention_motif")
    parser.add_argument("--output_dir", type=str,
                        default="./saves/BindingPred/2026-01-08_15:24_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3/attention_motif")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument('--max_hla_len', type=int, default=34)
    parser.add_argument('--max_pep_len', type=int, default=25)
    parser.add_argument('--num_filters', type=int, default=64)
    parser.add_argument('--esm_dim', type=int, default=1280)
    parser.add_argument('--onehot_dim', type=int, default=21)
    parser.add_argument('--fusion_dim', type=int, default=256)

    parser.add_argument('--latent_dim', type=int, default=64)
    parser.add_argument('--peptide_latent_dim', type=int, default=64)
    parser.add_argument('--hla_latent_dim', type=int, default=32)

    parser.add_argument('--pred_weight', type=float, default=1.0)
    parser.add_argument('--pep_recon_weight', type=float, default=3.0)
    parser.add_argument('--kld_weight', type=float, default=0.2)
    parser.add_argument('--dropout', type=float, default=0.2)

    parser.add_argument('--lamda', type=float, default=-3)

    # motif 相关参数
    parser.add_argument("--reduction", type=str, default="entropy",
                        choices=["entropy", "max"])
    parser.add_argument("--head_agg", type=str, default="mean",
                        choices=["mean", "max"])
    parser.add_argument("--max_samples", type=int, default=10000)

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 1) 加载模型
    model = FusionVAENet(args, args.num_filters)
    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.to(device)
    model.eval()

    # 2) 构建 test dataset / loader
    dataset = FusionVAEDataset(
        peptide_feature_file=args.peptide_features,
        hla_feature_file=args.hla_features,
        combination_file=args.combination_file,
        dataset="test"
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # 3) 可视化
    visualizer = AttentionMotifVisualizer(model, device=device)
    attention_data = visualizer.extract_attention_weights(
        loader, max_samples=args.max_samples
    )

    summary = visualizer.generate_motif_logo_report(
        attention_data,
        output_dir=args.output_dir,
        reduction=args.reduction,
        head_agg=args.head_agg,
    )
    summaries_by_allele = visualizer.generate_motif_logo_report_by_allele(
        attention_data,
        output_dir=os.path.join(args.output_dir, "by_allele"),
        top_k=10,
        min_samples=50,
        reduction=args.reduction,
        head_agg=args.head_agg,
    )

    print("Motif visualization finished.")
    print(summary)
