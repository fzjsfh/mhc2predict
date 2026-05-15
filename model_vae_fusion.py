import json

import torch
import torch.nn as nn
from torch.autograd import Variable

class FusionEncoder(nn.Module):
    """融合独热编码和ESM特征的编码器"""
    def __init__(self, onehot_dim, esm_dim, latent_dim, num_filters, k_size=5, dropout=0.3, ablation_GatedConv=False):
        super().__init__()
        self.onehot_dim = onehot_dim  # 独热编码维度 (21)
        self.esm_dim = esm_dim  # ESM特征维度 (1280)
        self.latent_dim = latent_dim
        self.ablation_GatedConv = ablation_GatedConv
        
        # 独热编码特征投影
        self.onehot_proj = nn.Sequential(
            nn.Linear(onehot_dim, num_filters * 4),  # 21 -> 256
            nn.LayerNorm(num_filters * 4),
            nn.ELU(),
            nn.Dropout(dropout),

            # nn.Linear(num_filters * 4, num_filters * 6),  # 256 -> 256
            # nn.BatchNorm1d(num_filters * 6),
            # nn.ELU(),
            # nn.Dropout(dropout)
        )

        # ESM特征投影
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, num_filters * 4),  # 1280 -> 256
            nn.LayerNorm(num_filters * 4),
            # nn.BatchNorm1d(num_filters * 6),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        
        # 特征融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(num_filters * 8, num_filters * 8),
            # nn.BatchNorm1d(num_filters * 8),
            nn.ELU(),
            nn.Dropout(dropout),

            # nn.Linear(num_filters * 10, num_filters * 8),
            # nn.BatchNorm1d(num_filters * 8),
            # nn.ELU(),
            # nn.Dropout(dropout)
        )
        
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        # 潜在空间映射
        self.mu_layer = nn.Sequential(
            nn.Linear(num_filters, latent_dim),
            nn.ELU()
        )
        self.logvar_layer = nn.Sequential(
            nn.Linear(num_filters, latent_dim),
            nn.ELU()
        )

        # 卷积编码器
        conv1_dim = num_filters * 8
        conv2_dim = num_filters * 4
        conv3_dim = num_filters * 2

        if ablation_GatedConv:
            self.mlp1 = nn.Sequential(
                nn.Linear(conv1_dim*2, conv1_dim),
                nn.ELU()
            )
            self.mlp2 = nn.Sequential(
                nn.Linear(conv1_dim, conv2_dim),
                nn.ELU()
            )
            self.mlp3 = nn.Sequential(
                nn.Linear(conv2_dim, conv3_dim),
                nn.ELU()
            )
        else:
            self.conv1 = nn.Sequential(
                nn.Conv1d(in_channels=conv1_dim, out_channels=conv1_dim,
                          kernel_size=k_size, stride=1, padding=k_size // 2),
            )
            self.conv2 = nn.Sequential(
                nn.Dropout(dropout),
                nn.Conv1d(conv2_dim, conv2_dim, k_size, 1, k_size // 2),
            )
            self.conv3 = nn.Sequential(
                nn.Dropout(dropout),
                nn.Conv1d(conv3_dim, conv3_dim, k_size, 1, k_size // 2),
            )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        eps = Variable(eps)
        return eps.mul(std).add_(mu)
    
    def forward(self, onehot_feat, esm_feat, mask=None):
        # onehot_feat: [batch_size, seq_len, onehot_dim]
        # esm_feat: [batch_size, seq_len, esm_dim]
        batch_size, seq_len, _ = onehot_feat.shape
        
        # 特征投影
        onehot_proj = self.onehot_proj(onehot_feat)  # [batch_size, seq_len, num_filters*4]
        esm_proj = self.esm_proj(esm_feat)  # [batch_size, seq_len, num_filters*4]
        
        # 特征融合
        fused_feat = torch.cat([onehot_proj, esm_proj], dim=-1)  # [batch_size, seq_len, num_filters*8]
        fused_feat = self.fusion_layer(fused_feat)  # [batch_size, seq_len, num_filters*6]
        
        # 应用掩码  mask_1
        if mask is not None:
            fused_feat = fused_feat * mask.unsqueeze(2)

        if self.ablation_GatedConv:
            x = self.mlp1(fused_feat)
            x = self.mlp2(x)
            x = self.mlp3(x)

            x = x.permute(0, 2, 1)
        else:
            # 转置为卷积层所需的形状
            x = fused_feat.permute(0, 2, 1)  # [batch_size, num_filters*6, seq_len]

            # 卷积编码
            x = self.conv1(x)
            out, gate = x.split(int(x.size(1) / 2), 1)
            x = out * torch.sigmoid(gate)

            x = self.conv2(x)
            out, gate = x.split(int(x.size(1) / 2), 1)
            x = out * torch.sigmoid(gate)

            x = self.conv3(x)
            out, gate = x.split(int(x.size(1) / 2), 1)
            x = out * torch.sigmoid(gate)

        output = self.global_pool(x).squeeze()
        
        # 计算潜在变量
        mu = self.mu_layer(output)
        logvar = self.logvar_layer(output)
        z = self.reparameterize(mu, logvar)
        
        return z, mu, logvar, fused_feat


class OneHotDecoder(nn.Module):
    """只生成独热编码的解码器"""
    def __init__(self, latent_dim, output_dim, onehot_dim, k_size=5):
        super().__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim  # max_seq_len
        self.onehot_dim = onehot_dim  # 独热编码维度
        self.k_size = k_size
        
        # 计算初始序列长度
        self.init_seq_len = max(3, output_dim - 3 * (k_size - 1))
        # 转置卷积层
        self.convt = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, latent_dim * 2, k_size, 1, 0),
            nn.ELU(),
            nn.ConvTranspose1d(latent_dim * 2, latent_dim * 4, k_size, 1, 0),
            nn.ELU(),
            nn.ConvTranspose1d(latent_dim * 4, 128, k_size, 1, 0),
            nn.ELU(),
        )

        # 从潜在空间映射到初始序列
        self.layer = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * self.init_seq_len),
            nn.ELU()
        )

        # 最终投影到独热编码空间
        self.final_projection = nn.Sequential(
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(64, onehot_dim)
        )
        
    def forward(self, z, seq_len, mask=None):
        batch_size = z.size(0)
        
        # 从潜在空间映射到初始序列
        x = self.layer(z)
        x = x.view(batch_size, self.latent_dim, self.init_seq_len)
        
        # 转置卷积
        x = self.convt(x)
        
        # 调整序列长度
        # if x.size(2) > seq_len:
        #     x = x[:, :, :seq_len]
        #     # print(f"Warning: Sequence length {x.size(2)}< input length")
        # elif x.size(2) < seq_len:
        #     padding = torch.zeros(batch_size, x.size(1), seq_len - x.size(2), device=x.device)
        #     x = torch.cat([x, padding], dim=2)
        #     # print(f"Warning: Sequence length {x.size(2)}> input length")

        if x.size(2) != seq_len:
            ValueError("Invalid sequence length")
        
        # 转置回原始形状
        x = x.permute(0, 2, 1)  # [batch_size, seq_len, 128]
        
        # 投影到独热编码空间
        x = self.final_projection(x)  # [batch_size, seq_len, onehot_dim]

        # mask_1
        # if mask is not None:
        #     x = x * mask.unsqueeze(2)
        
        return x


class FusionVAENet(nn.Module):
    """融合独热编码和ESM特征的VAE网络"""
    def __init__(self, args, num_filters):
        super().__init__()
        self.onehot_dim = 21  # 20个氨基酸 + 1个padding
        self.esm_dim = 1280
        self.peptide_latent_dim = args.peptide_latent_dim
        self.hla_latent_dim = args.hla_latent_dim
        
        # 融合编码器
        self.peptide_encoder = FusionEncoder(
            self.onehot_dim, self.esm_dim, self.peptide_latent_dim, num_filters
        )
        self.hla_encoder = FusionEncoder(
            self.onehot_dim, self.esm_dim, self.hla_latent_dim, num_filters
        )
        
        # 独热编码解码器
        self.peptide_decoder = OneHotDecoder(
            self.peptide_latent_dim, args.max_pep_len, self.onehot_dim
        )
        self.hla_decoder = OneHotDecoder(
            self.hla_latent_dim, args.max_hla_len, self.onehot_dim
        )

        self.cross_interaction = CrossInteractionModule(
            hidden_dim=args.peptide_latent_dim * 8,
            num_heads=8, 
            dropout=args.dropout
        )

        total_input_dim = self.peptide_latent_dim + self.hla_latent_dim + num_filters * 8

        # binding predictor
        self.predictor = nn.Sequential(
            nn.Linear(total_input_dim, 256),
            nn.BatchNorm1d(256),
            # nn.LayerNorm(256),
            nn.ELU(),
            nn.Dropout(0.5),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            # nn.LayerNorm(128),
            nn.ELU(),
            nn.Dropout(0.4),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            # nn.LayerNorm(64),
            nn.ELU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            # nn.LayerNorm(32),
            nn.ELU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1),
        )

        # immunogenicity predictor
        self.im_predictor = nn.Sequential(
            nn.Linear(total_input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ELU(),
            nn.Dropout(0.5),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.Dropout(0.4),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1),
        )

        self.im_gate = nn.Parameter(torch.tensor([1.2, 0.2, 1.0]))

    def forward(self, peptide_onehot, peptide_esm, hla_onehot, hla_esm, hla_type_idx, peptide_mask, task):
        # 编码
        z_peptide, mu_peptide, logvar_peptide, peptide_fusion_feat = self.peptide_encoder(
            peptide_onehot, peptide_esm, peptide_mask
        )
        z_hla, mu_hla, logvar_hla, hla_fusion_feat = self.hla_encoder(hla_onehot, hla_esm)

        interaction_feat, attn_weights = self.cross_interaction(
            peptide_fusion_feat, hla_fusion_feat, hla_type_idx
        )

        # # 预测
        # combined_z = torch.cat([z_peptide, z_hla, interaction_feat], dim=1)  # (batchsize,feat_dim)

        if task == 'im':
            combined_z = torch.cat([
                z_peptide,
                z_hla,
                interaction_feat
            ], dim=1)

            # w_pep, w_hla, w_int = self.im_gate
            # combined_z = torch.cat([
            #     z_peptide * w_pep,
            #     z_hla * w_hla,
            #     interaction_feat * w_int
            # ], dim=1)

            prediction = self.im_predictor(combined_z).squeeze()
            # return (prediction, None, None, None, None,
            #         mu_peptide, logvar_peptide, mu_hla, logvar_hla, peptide_mask, attn_weights)

        elif task == 'el':
            combined_z = torch.cat([
                z_peptide,
                z_hla,
                interaction_feat
            ], dim=1)
            prediction = self.predictor(combined_z).squeeze()
            # # 解码（只重建独热编码）
            # peptide_recon = self.peptide_decoder(z_peptide, peptide_onehot.size(1), peptide_mask)
            # hla_recon = self.hla_decoder(z_hla, hla_onehot.size(1))
            # return (
            #     prediction, peptide_recon, hla_recon, peptide_onehot, hla_onehot,
            #     mu_peptide, logvar_peptide, mu_hla, logvar_hla, peptide_mask, attn_weights
            # )
        else:
            raise ValueError("Invalid task")

        peptide_recon = self.peptide_decoder(z_peptide, peptide_onehot.size(1), peptide_mask)
        hla_recon = self.hla_decoder(z_hla, hla_onehot.size(1))
        return (
            prediction, peptide_recon, hla_recon, peptide_onehot, hla_onehot,
            mu_peptide, logvar_peptide, mu_hla, logvar_hla, peptide_mask, attn_weights)

    @staticmethod
    def _set_requires_grad(module: nn.Module, requires_grad: bool):
        for p in module.parameters():
            p.requires_grad = requires_grad

    @staticmethod
    def _set_module_eval(module: nn.Module):
        """
        冻结迁移学习时推荐将冻结模块置为 eval()，避免 BN running stats 继续更新、dropout 生效。
        """
        module.eval()

    def freeze_for_im_finetune(self, freeze_backbone_eval: bool = True):
        """
        IM 迁移学习：冻结除 im_predictor 之外的所有模块。
        - backbone 包括：encoder、cross_interaction、decoder、binding predictor
        - 仅 im_predictor 可训练
        """
        # 冻结 backbone
        self._set_requires_grad(self.peptide_encoder, False)
        self._set_requires_grad(self.hla_encoder, False)
        self._set_requires_grad(self.cross_interaction, False)
        self._set_requires_grad(self.peptide_decoder, False)
        self._set_requires_grad(self.hla_decoder, False)
        self._set_requires_grad(self.predictor, False)

        # 解冻 IM head
        self._set_requires_grad(self.im_predictor, True)

        # 推荐：冻结模块设为 eval，防 BN/Dropout
        if freeze_backbone_eval:
            self._set_module_eval(self.peptide_encoder)
            self._set_module_eval(self.hla_encoder)
            self._set_module_eval(self.cross_interaction)
            self._set_module_eval(self.peptide_decoder)
            self._set_module_eval(self.hla_decoder)
            self._set_module_eval(self.predictor)

    def unfreeze_all(self):
        """全量解冻（全模型微调）"""
        self._set_requires_grad(self, True)

class CrossInteractionModule(nn.Module):
    """交互特征提取模块"""
    def __init__(self, hidden_dim, num_heads=8, dropout=0.1, ablate_attention=False):
        super().__init__()
        # 基于接触图注意力
        # self.contact_attention = ContactGraphAttention(hidden_dim, num_heads, dropout)   # 只有针对9肽的接触图

        # 标准注意力
        self.contact_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 交互特征融合
        self.interaction_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )

        self.ablate_attention = ablate_attention

    def forward(self, peptide_feat, hla_feat, hla_type_idx):
        # 基于接触图的注意力
        # enhanced_peptide, attn_weights = self.contact_attention(
        #     peptide_feat, hla_feat, hla_type_idx
        # )

        if self.ablate_attention:
            enhanced_peptide = peptide_feat  # 结构不变，跳过跨模态交互
            attn_weights = None  # 若后续有可视化逻辑，可根据 None 跳过

            peptide_global = enhanced_peptide.mean(dim=1)  # [batch, hidden_dim]
            hla_global = hla_feat.mean(dim=1)  # [batch, hidden_dim]

            interaction_feat = torch.cat([peptide_global, hla_global], dim=-1)
            interaction_feat = self.interaction_proj(interaction_feat)

            return interaction_feat, attn_weights

        # 标准注意力
        enhanced_peptide, attn_weights = self.contact_attention(
            peptide_feat, hla_feat, hla_feat
        )
        
        # 全局池化获取序列级特征
        peptide_global = enhanced_peptide.mean(dim=1)  # [batch, hidden_dim]
        hla_global = hla_feat.mean(dim=1)  # [batch, hidden_dim]
        
        # 交互特征
        interaction_feat = torch.cat([peptide_global, hla_global], dim=-1)
        interaction_feat = self.interaction_proj(interaction_feat)
        
        return interaction_feat, attn_weights


