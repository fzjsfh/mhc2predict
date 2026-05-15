import torch
import torch.nn as nn
import torch.nn.functional as F

def fusion_loss_function(args, prediction, target,
                        peptide_recon, peptide_onehot,
                        hla_recon, hla_onehot,
                        mu_peptide, logvar_peptide,
                        mu_hla, logvar_hla,
                        peptide_mask=None,
                        ablate_decoder_recon = False, ablate_focal_loss= False,
                        task="el"):
    """
    融合VAE的损失函数(预测损失+decoder重构损失+KL散度损失)
    
    Args:
        prediction: 预测是否结合
        target: 真实的结合强度
        peptide_recon: 重建的肽段独热编码
        peptide_onehot: 原始肽段独热编码
        hla_recon: 重建的HLA独热编码
        hla_onehot: 原始HLA独热编码
        mu_peptide, logvar_peptide: 肽段的潜在变量参数
        mu_hla, logvar_hla: HLA的潜在变量参数
        peptide_mask: 肽段掩码
        beta: KL散度权重
        lamda: 重构权重
    """
    lamda = args.lamda
    pred_weight = args.pred_weight
    pep_recon_weight = args.pep_recon_weight
    hla_recon_weight = args.hla_recon_weight
    kld_weight = args.kld_weight
    kl_peptide_weight = 0.2
    # if task == "im":
    #     kl_weight = 0.1
    # else:
    #     kl_weight = 1

    # if task == "el":
    #     focal_loss_fn = FocalLoss(gamma=1.3, alpha=0.7)
    # elif task == "im":
    #     focal_loss_fn = FocalLoss(gamma=1.5, alpha=0.5)
    # else:
    #     ValueError("task must be el or im")
    focal_loss_fn = FocalLoss(gamma=1.3, alpha=0.7)

    # if task == "el":
    if task:
        # 1. 预测损失
        if ablate_focal_loss:
            prediction_loss = F.binary_cross_entropy_with_logits(
                prediction.view(-1),
                target.view(-1).float()
            )
        else:
            prediction_loss = focal_loss_fn(prediction, target)

        # 2. 重建损失（交叉熵，因为是独热编码）
        # 肽段重建损失
        if ablate_decoder_recon:
            peptide_recon_loss = torch.tensor(0.0, device=prediction.device)
            hla_recon_loss = torch.tensor(0.0, device=prediction.device)
            peptide_acc = torch.tensor(0.0, device=prediction.device)
            hla_acc = torch.tensor(0.0, device=prediction.device)
        else:
            if peptide_mask is not None:
                # 只计算有效位置的损失
                # mask_expanded = peptide_mask.unsqueeze(-1).expand_as(peptide_onehot)
                valid_positions = peptide_mask.bool()

                # 使用交叉熵损失
                peptide_recon_loss = F.cross_entropy(
                    peptide_recon[valid_positions],
                    peptide_onehot[valid_positions].argmax(dim=-1),
                    # reduction='none'
                )

            else:
                peptide_recon_loss = F.cross_entropy(
                    peptide_recon.view(-1, peptide_recon.size(-1)),
                    peptide_onehot.argmax(dim=-1).view(-1)
                )

            # HLA重建损失
            hla_recon_loss = F.cross_entropy(
                hla_recon.view(-1, hla_recon.size(-1)),
                hla_onehot.argmax(dim=-1).view(-1),
                # reduction='none'
            )

        # 3. KL散度损失
        kl_peptide = -0.5 * torch.sum(1 + logvar_peptide - mu_peptide.pow(2) - logvar_peptide.exp(), dim=1)
        kl_hla = -0.5 * torch.sum(1 + logvar_hla - mu_hla.pow(2) - logvar_hla.exp(), dim=1)
        kl_loss = (kl_peptide_weight * kl_peptide + kl_hla).mean()
        # kl_loss = kl_weight * kl_loss

        # 总损失
        total_loss = (pred_weight * prediction_loss + 10 ** lamda *
                      (pep_recon_weight * peptide_recon_loss +
                       hla_recon_weight * hla_recon_loss +
                       kld_weight * kl_loss))

        # 计算准确率（重建质量指标）
        if not ablate_decoder_recon:
            with torch.no_grad():
                peptide_pred_classes = peptide_recon.argmax(dim=-1)
                peptide_true_classes = peptide_onehot.argmax(dim=-1)

                if peptide_mask is not None:
                    valid_positions = peptide_mask.bool()
                    peptide_acc = (peptide_pred_classes[valid_positions] ==
                                  peptide_true_classes[valid_positions]).float().mean()
                else:
                    peptide_acc = (peptide_pred_classes == peptide_true_classes).float().mean()

                hla_pred_classes = hla_recon.argmax(dim=-1)
                hla_true_classes = hla_onehot.argmax(dim=-1)
                hla_acc = (hla_pred_classes == hla_true_classes).float().mean()

    # elif task == "im":
    #     focal_loss_fn = FocalLoss(gamma=1.3, alpha=0.7)
    #     prediction_loss = focal_loss_fn(prediction, target)
    #
    #     total_loss = (pred_weight * prediction_loss)
    #
    #     return {
    #         'total_loss': total_loss,
    #         'prediction_loss': prediction_loss,
    #     }

    else:
        ValueError("task must be el or im")

    return {
        'total_loss': total_loss,
        'prediction_loss': prediction_loss,
        'peptide_recon_loss': peptide_recon_loss,
        'hla_recon_loss': hla_recon_loss,
        'kl_loss': kl_loss,
        'peptide_acc': peptide_acc,
        'hla_acc': hla_acc
    }

class FocalLoss(nn.Module):
    def __init__(self, gamma=1.0, alpha=0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        inputs = inputs.view(-1, 1)
        targets = targets.view(-1, 1)
        BCE_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        # return focal_loss
        return focal_loss.mean()
