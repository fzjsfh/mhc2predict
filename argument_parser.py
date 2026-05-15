import os
from argparse import ArgumentParser

import yaml


def load_config(config_path="model_config_conv.yml"):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file '{config_path}' not found.")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_parser():
    parser = ArgumentParser()

    # 加载默认配置
    config = load_config()

    # 数据路径相关
    parser.add_argument('--root', type=str, default=config['data']['root'], help='Root directory for dataset')
    parser.add_argument('--model', type=str, default=config['model']['esm_model'], help='select ESM model')
    parser.add_argument('--device', type=str, default=config['model']['device'], help='Device to use (cuda or cpu)')
    parser.add_argument('--hla_csv', type=str, default=config['data']['hla_csv'], help='HLA sequence CSV file')
    parser.add_argument('--json_file', type=str, default=config['data']['json_file'],
                        help='JSON file for graph connections')

    # 训练集参数
    parser.add_argument('--train_peptide_csv_path', type=str, default=config['data']['train']['peptide_csv'])
    parser.add_argument('--train_peptide_feature_file', type=str, default=config['data']['train']['peptide_features'])
    parser.add_argument('--train_hla_feature_file', type=str, default=config['data']['train']['hla_features'])
    parser.add_argument('--train_combination_file', type=str, default=config['data']['train']['combination'])

    # 验证集参数
    parser.add_argument('--valid_peptide_csv_path', type=str, default=config['data']['valid']['peptide_csv'])
    parser.add_argument('--valid_peptide_feature_file', type=str, default=config['data']['valid']['peptide_features'])
    parser.add_argument('--valid_hla_feature_file', type=str, default=config['data']['valid']['hla_features'])
    parser.add_argument('--valid_combination_file', type=str, default=config['data']['valid']['combination'])

    # 测试集参数
    parser.add_argument('--test_peptide_csv_path', type=str, default=config['data']['test']['peptide_csv'])
    parser.add_argument('--test_peptide_feature_file', type=str, default=config['data']['test']['peptide_features'])
    parser.add_argument('--test_hla_feature_file', type=str, default=config['data']['test']['hla_features'])
    parser.add_argument('--test_combination_file', type=str, default=config['data']['test']['combination'])

    # 模型结构参数
    parser.add_argument('--num_blocks', type=int, default=config['model']['num_blocks'], help='Model layers')
    parser.add_argument('--backbone_dropout', type=float, default=config['model']['backbone_dropout'])
    parser.add_argument('--subgraph_dropout', type=float, default=config['model']['subgraph_dropout'])
    parser.add_argument('--fc_dropout', type=float, default=config['model']['fc_dropout'])
    parser.add_argument('--hidden_channels', type=int, default=config['model']['hidden_channels'])
    parser.add_argument('--latent_dim', type=int, default=config['model']['latent_dim'])
    parser.add_argument('--out_channels', type=int, default=config['model']['out_channels'])

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=config['model']['batch_size'])
    parser.add_argument('--epochs', type=int, default=config['training']['epochs'])
    parser.add_argument('--learning_rate', type=float, default=config['training']['learning_rate'])
    parser.add_argument('--lr_decay_step_size', type=int, default=config['training']['lr_decay_step_size'])
    parser.add_argument('--lr_decay_factor', type=float, default=config['training']['lr_decay_factor'])
    parser.add_argument('--weight_decay', type=float, default=config['training']['weight_decay'])
    parser.add_argument('--patience', type=float, default=config['training']['patience'])
    parser.add_argument('--test_start_epoch', type=float, default=config['training']['test_start_epoch'])
    parser.add_argument('--in_channels', type=int,
                        default=config['model']['in_channels'][config['model']['esm_model']],
                        help='Input feature dimension (determined by ESM model)')

    # 日志与恢复训练
    parser.add_argument('--continue_training', action='store_true',
                        default=config['logging']['continue_training'])
    parser.add_argument('--save_dir', type=str, default=config['logging']['save_dir'])

    return parser.parse_args()


def get_fusion_vae_parser():
    """获取融合VAE模型的参数解析器"""
    parser = ArgumentParser()

    config = load_config("model_config_fusion_vae.yml")

    # 数据路径参数
    parser.add_argument('--train_peptide_features', type=str,default=config['data']['train']['peptide_features'])
    parser.add_argument('--train_hla_features', type=str,default=config['data']['train']['hla_features'])
    parser.add_argument('--train_combination', type=str,default=config['data']['train']['combination'])

    parser.add_argument('--valid_peptide_features', type=str,default=config['data']['valid']['peptide_features'])
    parser.add_argument('--valid_hla_features', type=str,default=config['data']['valid']['hla_features'])
    parser.add_argument('--valid_combination', type=str,default=config['data']['valid']['combination'])

    parser.add_argument('--test_peptide_features', type=str,default=config['data']['test']['peptide_features'])
    parser.add_argument('--test_hla_features', type=str,default=config['data']['test']['hla_features'])
    parser.add_argument('--test_combination', type=str,default=config['data']['test']['combination'])

    # 模型参数

    parser.add_argument('--max_hla_len', type=int, default=config['model']['max_hla_len'],
                        help='HLA序列最大长度')
    parser.add_argument('--max_pep_len', type=int, default=config['model']['max_pep_len'],
                        help='肽段序列最大长度')
    parser.add_argument('--num_filters', type=int, default=config['model']['num_filters'],
                        help='卷积滤波器数量')
    parser.add_argument('--esm_dim', type=int, default=config['model']['esm_dim'],
                        help='ESM特征维度')
    parser.add_argument('--onehot_dim', type=int, default=config['model']['onehot_dim'],
                        help='独热编码维度')
    parser.add_argument('--fusion_dim', type=int, default=config['model']['fusion_dim'],
                        help='融合特征维度')
    parser.add_argument('--device', type=str, default=config['model']['device'], help='设备')
    parser.add_argument('--dropout', type=float, default=config['model']['dropout'],
                        help='dropout概率')

    # VAE潜在空间参数
    parser.add_argument('--latent_dim', type=int, default=config['model']['latent_dim'],
                        help='Latent dimension for encoder')
    parser.add_argument('--peptide_latent_dim', type=int,
                        default=config['model']['peptide_latent_dim'],
                        help='Latent dimension for peptide encoder')
    parser.add_argument('--hla_latent_dim', type=int, default=config['model']['hla_latent_dim'],
                        help='Latent dimension for HLA encoder')

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=config['training']['batch_size'],
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=config['training']['epochs'],
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=config['training']['lr'], help='学习率')
    parser.add_argument('--weight_decay', type=float, default=config['training']['weight_decay'],
                        help='权重衰减')
    parser.add_argument('--lamda', type=float, default=config['training']['lamda'],
                        help='VAE损失权重')
    parser.add_argument('--patience', type=int, default=config['training']['patience'],
                        help='早停耐心值')
    parser.add_argument('--continue_training', type=bool,
                        default=config['logging']['continue_training'], help='是否继续训练')

    # 融合VAE损失权重参数
    parser.add_argument('--pred_weight', type=float, default=config['training']['pred_weight'],
                        help='预测损失权重')
    parser.add_argument('--pep_recon_weight', type=float,
                        default=config['training']['pep_recon_weight'], help='肽段重建损失权重')
    parser.add_argument('--hla_recon_weight', type=float,
                        default=config['training']['hla_recon_weight'], help='HLA重建损失权重')
    parser.add_argument('--kld_weight', type=float, default=config['training']['kld_weight'],
                        help='KLD损失权重')
    parser.add_argument('--beta_annealing', type=str, default=config['training']['beta_annealing'],
                        choices=['linear', 'cosine', 'cyclical', 'constant'], help='Beta退火策略')

    parser.add_argument('--visualize_peptide', action='store_true',
                        default=config['logging']['visualize_peptide'],
                        help='是否进行肽段分布可视化')
    parser.add_argument('--visualize_motif', action='store_true',
                        default=config['logging']['visualize_motif'],
                        help='是否进行肽段motif可视化')

    # 迁移学习相关参数
    parser.add_argument('--transfer_learning', type=bool,
                        default=config['training']['transfer_learning'], help='是否进行迁移学习')
    parser.add_argument('--pretrained_model_path', type=str,
                        default=config['training']['pretrained_model_path'], help='预训练模型路径')
    parser.add_argument('--transfer_epochs', type=int,
                        default=config['training']['transfer_epochs'], help='迁移学习训练轮数')
    parser.add_argument('--freeze_backbone', type=bool,
                        default=config['training']['freeze_backbone'], help='是否冻结编码器')
    parser.add_argument('--progressive_unfreezing', type=bool,
                        default=config['training']['progressive_unfreezing'], help='是否使用渐进式解冻')
    # parser.add_argument('--task', type=str, default=config['training']['task'],
    # #                     choices=['binding', 'immunogenicity'], help='任务类型')
    # parser.add_argument('--transfer_lr', type=float,
    #                     default=config['training']['transfer_lr'], help='迁移学习学习率')
    # parser.add_argument('--encoder_lr', type=float,
    #                     default=config['training']['encoder_lr'], help='编码器学习率（用于差分学习率）')
    # parser.add_argument('--predictor_lr', type=float,
    #                     default=config['training']['predictor_lr'], help='预测器学习率（用于差分学习率）')
    # parser.add_argument('--unfreeze_epoch', type=int,
    #                     default=config['training']['unfreeze_epoch'], help='解冻编码器的轮次')
    return parser.parse_args()
