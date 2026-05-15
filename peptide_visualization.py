import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import pandas as pd
from torch.utils.data import DataLoader
import os
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class PeptideVisualization:
    """肽段阴性阳性数据可视化类"""
    
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.eval()
        
        # 设置中文字体
        # plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        # plt.rcParams['axes.unicode_minus'] = False
        
    def extract_peptide_latents(self, dataloader: DataLoader, max_samples: int = 10000) -> Dict:
        """提取肽段隐空间表示"""
        peptide_latents = []
        peptide_mus = []
        peptide_logvars = []
        labels = []
        peptide_seqs = []
        sample_count = 0
        
        print(f"Extracting peptide latent space representations, max samples: {max_samples}")
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if max_samples and sample_count >= max_samples:
                    break
                    
                peptide_onehot, peptide_esm, hla_onehot, hla_esm, label, peptide_seq, hla_seq, peptide_mask, hla_type_idx, hla_allele = batch

                # Move to device
                peptide_onehot = peptide_onehot.to(self.device)
                peptide_esm = peptide_esm.to(self.device)
                peptide_mask = peptide_mask.to(self.device)
                
                # Get peptide latent space representation
                z_peptide, mu_peptide, logvar_peptide, peptide_fusion_feat = self.model.peptide_encoder(
                    peptide_onehot, peptide_esm, peptide_mask
                )
                
                # Collect data
                peptide_latents.append(z_peptide.cpu().numpy())
                peptide_mus.append(mu_peptide.cpu().numpy())
                peptide_logvars.append(logvar_peptide.cpu().numpy())
                labels.extend(label.cpu().numpy())
                peptide_seqs.extend(peptide_seq)
                
                sample_count += len(label)
                
                # if batch_idx % 50 == 0:
                #     print(f"Processed {sample_count} samples")
        
        # print(f"Total extracted latent representations for {sample_count} samples")
        
        return {
            'latents': np.vstack(peptide_latents),
            'mus': np.vstack(peptide_mus),
            'logvars': np.vstack(peptide_logvars),
            'labels': np.array(labels),
            'sequences': peptide_seqs
        }
    
    def plot_2d_distribution(self, data: Dict, method: str = 'tsne', 
                           save_path: Optional[str] = None, figsize: Tuple[int, int] = (12, 8)):
        """绘制2D分布图"""
        latents = data['mus']  # 使用均值作为确定性表示
        labels = data['labels']
        
        plt.figure(figsize=figsize)
        
        # 降维
        if method == 'tsne':
            print("Performing t-SNE dimensionality reduction...")
            reducer = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
            reduced_data = reducer.fit_transform(latents)
            title = 'Peptide Latent Space Distribution (t-SNE)'
            xlabel, ylabel = 't-SNE 1', 't-SNE 2'
        elif method == 'pca':
            print("Performing PCA dimensionality reduction...")
            reducer = PCA(n_components=2, random_state=42)
            reduced_data = reducer.fit_transform(latents)
            explained_var = reducer.explained_variance_ratio_
            title = f'Peptide Latent Space Distribution (PCA)\nExplained Variance: PC1={explained_var[0]:.2%}, PC2={explained_var[1]:.2%}'
            xlabel, ylabel = 'PC1', 'PC2'
        else:
            raise ValueError("method must be 'tsne' or 'pca'")
        
        # 分离阴性和阳性样本
        negative_mask = labels == 0
        positive_mask = labels == 1
        
        # 绘制散点图
        plt.scatter(reduced_data[negative_mask, 0], reduced_data[negative_mask, 1], 
                   c='blue', alpha=0.6, s=20, label=f'Negative samples (n={np.sum(negative_mask)})')
        plt.scatter(reduced_data[positive_mask, 0], reduced_data[positive_mask, 1], 
                   c='red', alpha=0.6, s=20, label=f'Positive samples (n={np.sum(positive_mask)})')
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        # 添加统计信息
        total_samples = len(labels)
        positive_ratio = np.sum(positive_mask) / total_samples
        plt.text(0.02, 0.98, f'Total samples: {total_samples}\nPositive ratio: {positive_ratio:.2%}',
                 transform=plt.gca().transAxes, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            # print(f"图片已保存到: {save_path}")
        
        # plt.show()
        plt.close()
        
        return reduced_data

    def plot_length_based_distribution(self, data: Dict, method: str = 'tsne',
                                       save_path: Optional[str] = None, figsize: Tuple[int, int] = (16, 12)):
        """Plot distribution based on peptide length and positive/negative labels"""
        latents = data['mus']
        labels = data['labels']
        sequences = data['sequences']

        # Calculate sequence lengths
        seq_lengths = [len(seq) for seq in sequences]
        seq_lengths = np.array(seq_lengths)

        # Filter for lengths 8, 9, 10, 11
        valid_lengths = [8, 9, 10, 11]
        valid_mask = np.isin(seq_lengths, valid_lengths)

        if not np.any(valid_mask):
            print("No peptides found with lengths 8, 9, 10, or 11")
            return

        # Filter data
        filtered_latents = latents[valid_mask]
        filtered_labels = labels[valid_mask]
        filtered_lengths = seq_lengths[valid_mask]

        # Dimensionality reduction
        if method == 'tsne':
            print("Performing t-SNE dimensionality reduction for length-based analysis...")
            reducer = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
            reduced_data = reducer.fit_transform(filtered_latents)
            method_name = 't-SNE'
            xlabel, ylabel = 't-SNE 1', 't-SNE 2'
        elif method == 'pca':
            print("Performing PCA dimensionality reduction for length-based analysis...")
            reducer = PCA(n_components=2, random_state=42)
            reduced_data = reducer.fit_transform(filtered_latents)
            explained_var = reducer.explained_variance_ratio_
            method_name = f'PCA (PC1={explained_var[0]:.2%}, PC2={explained_var[1]:.2%})'
            xlabel, ylabel = 'PC1', 'PC2'
        else:
            raise ValueError("method must be 'tsne' or 'pca'")

        # Create subplots: 2x2 for each length
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.flatten()

        colors = {'negative': 'blue', 'positive': 'red'}

        for i, length in enumerate(valid_lengths):
            ax = axes[i]

            # Get data for this length
            length_mask = filtered_lengths == length
            if not np.any(length_mask):
                ax.text(0.5, 0.5, f'No peptides\nwith length {length}',
                        ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_title(f'Length {length}', fontsize=12, fontweight='bold')
                continue

            length_data = reduced_data[length_mask]
            length_labels = filtered_labels[length_mask]

            # Separate by label
            neg_mask = length_labels == 0
            pos_mask = length_labels == 1

            # Plot
            if np.any(neg_mask):
                ax.scatter(length_data[neg_mask, 0], length_data[neg_mask, 1],
                           c=colors['negative'], alpha=0.6, s=20,
                           label=f'Negative (n={np.sum(neg_mask)})')

            if np.any(pos_mask):
                ax.scatter(length_data[pos_mask, 0], length_data[pos_mask, 1],
                           c=colors['positive'], alpha=0.6, s=20,
                           label=f'Positive (n={np.sum(pos_mask)})')

            ax.set_title(f'Length {length} Peptides', fontsize=12, fontweight='bold')
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.suptitle(f'Peptide Distribution by Length and Label ({method_name})',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            # print(f"Length-based distribution plot saved to: {save_path}")

        # plt.show()
        plt.close()

        # Print statistics
        print("\n=== Peptide Length Statistics ===")
        for length in valid_lengths:
            length_mask = filtered_lengths == length
            if np.any(length_mask):
                length_labels = filtered_labels[length_mask]
                total = len(length_labels)
                positive = np.sum(length_labels == 1)
                negative = np.sum(length_labels == 0)
                pos_ratio = positive / total if total > 0 else 0
                print(
                    f"Length {length}: Total={total}, Positive={positive}, Negative={negative}, Pos_ratio={pos_ratio:.2%}")

        return reduced_data

    
    def analyze_separability(self, data: Dict, save_path: Optional[str] = None):
        """分析可分离性"""
        latents = data['mus']
        labels = data['labels']
        
        # PCA分析
        pca = PCA(n_components=min(10, latents.shape[1]), random_state=42)
        reduced_data = pca.fit_transform(latents)
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)

        # Calculate inter-class and intra-class distances
        negative_data = reduced_data[labels == 0]
        positive_data = reduced_data[labels == 1]

        # Inter-class distance (distance between centroids)
        negative_centroid = np.mean(negative_data, axis=0)
        positive_centroid = np.mean(positive_data, axis=0)
        inter_class_distance = np.linalg.norm(negative_centroid - positive_centroid)

        # Intra-class distances (average distance within each class)
        negative_intra_distances = [np.linalg.norm(point - negative_centroid) for point in negative_data]
        positive_intra_distances = [np.linalg.norm(point - positive_centroid) for point in positive_data]

        avg_negative_intra = np.mean(negative_intra_distances)
        avg_positive_intra = np.mean(positive_intra_distances)
        avg_intra_distance = (avg_negative_intra + avg_positive_intra) / 2

        # Separability ratio
        separability_ratio = inter_class_distance / avg_intra_distance if avg_intra_distance > 0 else 0

        # Plotting
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. Explained variance
        axes[0, 0].bar(range(1, len(explained_variance) + 1), explained_variance)
        axes[0, 0].set_title('Principal Component Explained Variance', fontweight='bold')
        axes[0, 0].set_xlabel('Principal Component')
        axes[0, 0].set_ylabel('Explained Variance Ratio')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Cumulative explained variance
        axes[0, 1].plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'bo-')
        axes[0, 1].axhline(y=0.95, color='r', linestyle='--', label='95% threshold')
        axes[0, 1].set_title('Cumulative Explained Variance', fontweight='bold')
        axes[0, 1].set_xlabel('Number of Components')
        axes[0, 1].set_ylabel('Cumulative Explained Variance')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Distance analysis
        distance_data = {
            'Inter-class': [inter_class_distance],
            'Avg Negative Intra-class': [avg_negative_intra],
            'Avg Positive Intra-class': [avg_positive_intra]
        }
        x_pos = np.arange(len(distance_data))
        axes[1, 0].bar(x_pos, [inter_class_distance, avg_negative_intra, avg_positive_intra])
        axes[1, 0].set_title('Distance Analysis', fontweight='bold')
        axes[1, 0].set_ylabel('Distance')
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels(['Inter-class', 'Neg Intra-class', 'Pos Intra-class'], rotation=45)
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Separability assessment
        axes[1, 1].bar(['Separability Ratio'], [separability_ratio],
                       color='green' if separability_ratio > 1 else 'orange')
        axes[1, 1].axhline(y=1, color='r', linestyle='--', label='Threshold=1')
        axes[1, 1].set_title('Separability Assessment', fontweight='bold')
        axes[1, 1].set_ylabel('Ratio')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            # print(f"Separability analysis plot saved to: {save_path}")

        # plt.show()
        plt.close()
        print(f"\n=== Separability Analysis Results ===")
        # print(f"Inter-class distance: {inter_class_distance:.4f}")
        print(f"Average negative intra-class distance: {avg_negative_intra:.4f}")
        print(f"Average positive intra-class distance: {avg_positive_intra:.4f}")
        print(f"Separability ratio: {separability_ratio:.4f}")
        # print(f"Separability assessment: {'Good' if separability_ratio > 1 else 'Poor'}")

        return {
            'inter_class_distance': inter_class_distance,
            'avg_negative_intra_distance': avg_negative_intra,
            'avg_positive_intra_distance': avg_positive_intra,
            'separability_ratio': separability_ratio,
            'explained_variance': explained_variance,
            'cumulative_variance': cumulative_variance
        }
    
    def plot_sequence_length_analysis(self, data: Dict, save_path: Optional[str] = None, 
                                    figsize: Tuple[int, int] = (12, 8)):
        """分析序列长度与隐空间表示的关系"""
        sequences = data['sequences']
        labels = data['labels']
        latents = data['mus']

        # Calculate sequence lengths
        seq_lengths = [len(seq) for seq in sequences]
        seq_lengths = np.array(seq_lengths)

        # PCA for dimensionality reduction
        pca = PCA(n_components=2, random_state=42)
        reduced_data = pca.fit_transform(latents)

        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # 1. Sequence length distribution
        axes[0, 0].hist(seq_lengths, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Sequence Length Distribution', fontweight='bold')
        axes[0, 0].set_xlabel('Sequence Length')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Latent space colored by sequence length
        scatter = axes[0, 1].scatter(reduced_data[:, 0], reduced_data[:, 1],
                                     c=seq_lengths, cmap='viridis', alpha=0.6, s=20)
        axes[0, 1].set_title('Latent Space Colored by Sequence Length', fontweight='bold')
        axes[0, 1].set_xlabel('PC1')
        axes[0, 1].set_ylabel('PC2')
        plt.colorbar(scatter, ax=axes[0, 1], label='Sequence Length')

        # 3. Sequence length vs PC1
        axes[1, 0].scatter(seq_lengths, reduced_data[:, 0], alpha=0.6, s=20)
        axes[1, 0].set_title('Sequence Length vs PC1', fontweight='bold')
        axes[1, 0].set_xlabel('Sequence Length')
        axes[1, 0].set_ylabel('PC1')
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Sequence length vs PC2
        axes[1, 1].scatter(seq_lengths, reduced_data[:, 1], alpha=0.6, s=20)
        axes[1, 1].set_title('Sequence Length vs PC2', fontweight='bold')
        axes[1, 1].set_xlabel('Sequence Length')
        axes[1, 1].set_ylabel('PC2')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            # print(f"Sequence length analysis plot saved to: {save_path}")

        # plt.show()
        plt.close()

        # Print statistics
        print(f"\n=== Sequence Length Statistics ===")
        print(f"Min length: {np.min(seq_lengths)}")
        print(f"Max length: {np.max(seq_lengths)}")
        print(f"Unique lengths: {sorted(np.unique(seq_lengths))}")

    def generate_comprehensive_report(self, data: Dict, output_dir: str):
        """Generate comprehensive visualization report"""
        os.makedirs(output_dir, exist_ok=True)

        print("\n=== Generating Comprehensive Visualization Report ===")

        # 1. 2D distribution (t-SNE)
        # print("1. Generating t-SNE distribution plot...")
        self.plot_2d_distribution(data, method='tsne',
                                  save_path=os.path.join(output_dir, 'peptide_tsne.png'))

        # 2. 2D distribution (PCA)
        # print("2. Generating PCA distribution plot...")
        self.plot_2d_distribution(data, method='pca',
                                  save_path=os.path.join(output_dir, 'peptide_pca.png'))

        # 3. Length-based t-SNE distribution
        # print("3. Generating length-based t-SNE distribution plot...")
        self.plot_length_based_distribution(data, method='tsne',
                                            save_path=os.path.join(output_dir, 'peptide_length_tsne.png'))

        # 4. Length-based PCA distribution
        # print("4. Generating length-based PCA distribution plot...")
        self.plot_length_based_distribution(data, method='pca',
                                            save_path=os.path.join(output_dir, 'peptide_length_pca.png'))

        # 5. Separability analysis
        # print("5. Performing separability analysis...")
        separability_results = self.analyze_separability(data,
                                                         save_path=os.path.join(output_dir,
                                                                                'separability_analysis.png'))

        # 6. Sequence length analysis
        # print("6. Performing sequence length analysis...")
        self.plot_sequence_length_analysis(data,
                                           save_path=os.path.join(output_dir, 'sequence_length_analysis.png'))

        # 7. Save data summary
        summary = {
            'total_samples': len(data['labels']),
            'positive_samples': np.sum(data['labels'] == 1),
            'negative_samples': np.sum(data['labels'] == 0),
            'positive_ratio': np.mean(data['labels']),
            'latent_dim': data['latents'].shape[1],
            'separability_ratio': separability_results['separability_ratio']
        }

        summary_path = os.path.join(output_dir, 'summary.txt')
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("Peptide Negative/Positive Data Visualization Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Total samples: {summary['total_samples']}\n")
            f.write(f"Positive samples: {summary['positive_samples']}\n")
            f.write(f"Negative samples: {summary['negative_samples']}\n")
            f.write(f"Positive ratio: {summary['positive_ratio']:.2%}\n")
            f.write(f"Latent space dimension: {summary['latent_dim']}\n")
            f.write(f"Separability ratio: {summary['separability_ratio']:.4f}\n")

        # print(f"\nReport generation complete! All files saved in: {output_dir}")
        return summary

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("Peptide visualization using a trained checkpoint")
    parser.add_argument("--ckpt", type=str,
                        default="./saves/BindingPred/2025-12-31_10_50_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3/best_val_auc.pt",
                        help="path to .pt checkpoint (best_test_auc.pt / checkpoint_latest.pt etc.)")
    parser.add_argument("--peptide_feature_file", type=str, default="./dataset/processed/conv_test_peptide_features_esm2.pt")
    parser.add_argument("--hla_feature_file", type=str, default="./dataset/processed/conv_test_hla_features_esm2.pt")
    parser.add_argument("--combination_file", type=str, default="./dataset/processed/conv_test_combination_esm2.csv")
    parser.add_argument("--out_dir", type=str,
                        default="./saves/BindingPred/2025-12-31_10_50_fusion_vae_batch128_num_filters64_lr0.0001_lamda-3/peptide_vis")

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda")

    # 是否对 ESM 做消融（保持与训练一致）
    parser.add_argument("--ablate_esm", type=str, default="none", choices=["none", "zero"])

    # 下面这些参数用于构建模型 args（必须与你训练时一致）
    parser.add_argument("--max_pep_len", type=int, default=25)
    parser.add_argument("--max_hla_len", type=int, default=34)
    parser.add_argument("--peptide_latent_dim", type=int, default=64)
    parser.add_argument("--hla_latent_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num_filters", type=int, default=64)

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # ========= 1) 导入你的工程模型 & 数据集 =========
    # 按你的实际文件名修改下面两行 import
    from model_vae_fusion import FusionVAENet
    from data_process_vae_fusion import FusionVAEDataset

    # ========= 2) 构建 dataset / dataloader =========
    dataset = FusionVAEDataset(
        peptide_feature_file=args.peptide_feature_file,
        hla_feature_file=args.hla_feature_file,
        combination_file=args.combination_file,
        dataset="test",  # 可视化通常用 test 或你指定的 split
        ablate_esm=args.ablate_esm
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        # num_workers=args.num_workers,
        # pin_memory=(device.type == "cuda"),
        # persistent_workers=(args.num_workers > 0),
    )

    # ========= 3) 构建模型并加载 checkpoint =========
    # 用一个简易 “args-like” 对象来构造模型（保证字段齐全）
    class _ArgsObj:
        pass

    model_args = _ArgsObj()
    model_args.max_pep_len = args.max_pep_len
    model_args.max_hla_len = args.max_hla_len
    model_args.peptide_latent_dim = args.peptide_latent_dim
    model_args.hla_latent_dim = args.hla_latent_dim
    model_args.dropout = args.dropout

    model = FusionVAENet(model_args, num_filters=args.num_filters).to(device)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)  # 兼容直接存 state_dict 或存 dict 的 checkpoint
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Checkpoint] missing_keys={len(missing)} unexpected_keys={len(unexpected)}")
    if len(missing) > 0:
        print("  missing:", missing[:20], "..." if len(missing) > 20 else "")
    if len(unexpected) > 0:
        print("  unexpected:", unexpected[:20], "..." if len(unexpected) > 20 else "")

    model.eval()

    # ========= 4) 运行可视化 =========
    viz = PeptideVisualization(model=model, device=device)

    data = viz.extract_peptide_latents(loader, max_samples=args.max_samples)

    # 输出一整套报告（包含 tsne/pca 等）
    summary = viz.generate_comprehensive_report(data, output_dir=args.out_dir)
    print("\n[Done] Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
