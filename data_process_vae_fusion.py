import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset

class FusionVAEDataset(Dataset):
    """支持独热编码和ESM特征的数据集"""
    def __init__(self, peptide_feature_file, hla_feature_file, combination_file, dataset="train", ablate_esm="none"):
        super().__init__()
        
        # 加载ESM特征
        peptide_data = torch.load(peptide_feature_file, weights_only=True)
        self.peptide_esm_features = peptide_data['features']
        self.peptide_mapping = peptide_data['mapping']
        
        hla_data = torch.load(hla_feature_file, weights_only=True)
        self.hla_esm_features = hla_data['features']
        self.hla_mapping = hla_data['mapping']
        self.hla_seq2name = hla_data['seq2name']
        
        # 创建索引映射
        self.hla_idx2name = {idx: self.hla_seq2name[seq] for seq, idx in self.hla_mapping.items()}
        self.idx2peptide_seq = {v: k for k, v in self.peptide_mapping.items()}
        self.idx2hla_seq = {v: k for k, v in self.hla_mapping.items()}
        
        # # 加载组合数据
        # self.combinations = pd.read_csv(combination_file)
        # self.combinations = self.combinations.dropna(subset=['peptide_idx', 'hla_idx']).reset_index(drop=True)
        comb = pd.read_csv(combination_file)  #（替代 iloc）
        comb = comb.dropna(subset=["peptide_idx", "hla_idx"]).reset_index(drop=True)

        self.peptide_idx_arr = comb["peptide_idx"].astype(np.int64).to_numpy()
        self.hla_idx_arr = comb["hla_idx"].astype(np.int64).to_numpy()
        self.label_arr = comb["Label"].astype(np.float32).to_numpy()

        self.iedb_ref_arr = comb["iedb_ref"].astype(str).to_numpy() if "iedb_ref" in comb.columns else None
        self.pep_len_arr = comb["pep_len"].astype(np.int64).to_numpy() if "pep_len" in comb.columns else None
        self.allele_arr = comb["allele"].astype(str).to_numpy() if "allele" in comb.columns else None

        self.max_pep_len = 25
        self.max_hla_len = 34
        
        # 氨基酸到索引的映射
        self.aa_to_idx = {
            'A': 0, 'R': 1, 'N': 2, 'D': 3, 'C': 4, 'Q': 5, 'E': 6, 'G': 7,
            'H': 8, 'I': 9, 'L': 10, 'K': 11, 'M': 12, 'F': 13, 'P': 14,
            'S': 15, 'T': 16, 'W': 17, 'Y': 18, 'V': 19, 'X': 20  # X为未知氨基酸
        }

        self.hla_type_map = {
            "HLA-A": 0, "HLA-B": 1, "HLA-C": 2, "H2": 3,
            "DRB1": 4, "DRB3": 5, "DRB4": 6, "DRB5": 7,
            "HLA-DQA": 8, "HLA-DQB": 9, "HLA-DPA": 10, "HLA-DPB": 11,
            "DQA": 12, "DQB": 13, "DPA": 14, "DPB": 15,
            "BoLA": 16
        }
        self.hla_idx2type = {}

        for hla_idx, allele in self.hla_idx2name.items():
            matched = False
            for prefix, idx in self.hla_type_map.items():
                if allele.startswith(prefix):
                    self.hla_idx2type[hla_idx] = idx
                    matched = True
                    break
            if not matched:
                print(f"警告: 未知的HLA类型 {allele}，使用默认类型 17")
                self.hla_idx2type[hla_idx] = 17

        self._hla_onehot_cache = {}  # hla_idx -> tensor[max_hla_len, 21]
        self._pep_mask_by_len = {}

        if isinstance(self.peptide_esm_features, list):
            dim = self.peptide_esm_features[0].size(1)
            padded_feats = []
            for t in self.peptide_esm_features:
                out = torch.zeros(self.max_pep_len, dim, dtype=t.dtype)
                L = min(t.size(0), self.max_pep_len)
                out[:L] = t[:L]
                padded_feats.append(out)
            self.peptide_esm_features = padded_feats

        # 消融设置
        self.ablate_esm = ablate_esm
        # if self.ablate_esm == "zero":
        #     self.peptide_esm_features = [torch.zeros_like(t) for t in self.peptide_esm_features]
        #     self.hla_esm_features = [torch.zeros_like(t) for t in self.hla_esm_features]

    
    # def sequence_to_onehot(self, sequence, max_len):
    #     """将氨基酸序列转换为独热编码"""
    #     onehot = torch.zeros(max_len, 21)  # 21维：20个氨基酸 + 1个padding
    #
    #     for i, aa in enumerate(sequence[:max_len]):
    #         if aa in self.aa_to_idx:
    #             onehot[i, self.aa_to_idx[aa]] = 1.0
    #         else:
    #             onehot[i, self.aa_to_idx['X']] = 1.0  # 未知氨基酸
    #
    #     return onehot
    def _sequence_to_onehot_fast(self, seq: str, max_len: int):
        # 用 index 列表 + scatter 替代 python 循环（更快）
        idxs = [self.aa_to_idx.get(a, self.aa_to_idx["X"]) for a in seq[:max_len]]
        onehot = torch.zeros(max_len, 21, dtype=torch.float32)
        if len(idxs) > 0:
            rows = torch.arange(len(idxs))
            cols = torch.tensor(idxs, dtype=torch.long)
            onehot[rows, cols] = 1.0
        return onehot

    # def get_hla_type_index(self,hla_allele):
    #     """根据HLA等位基因名称返回类型索引"""
    #     if hla_allele.startswith('HLA-A'):
    #         return 0
    #     elif hla_allele.startswith('HLA-B'):
    #         return 1
    #     elif hla_allele.startswith('HLA-C'):
    #         return 2
    #     elif hla_allele.startswith('H2'):
    #         return 3
    #     else:
    #         ValueError(f"未知的HLA类型: {hla_allele}")
    
    def __len__(self):
        # return len(self.combinations)
        return len(self.label_arr)
    
    def __getitem__(self, idx):

        # row = self.combinations.iloc[idx]
        # peptide_idx = int(row['peptide_idx'])
        # hla_idx = int(row['hla_idx'])
        # label = float(row['Label'])

        peptide_idx = int(self.peptide_idx_arr[idx])
        hla_idx = int(self.hla_idx_arr[idx])
        label = float(self.label_arr[idx])

        hla_allele = self.hla_idx2name[hla_idx]  # 获取HLA等位基因名称
        # hla_type_idx = self.get_hla_type_index(hla_allele)
        hla_type_idx = self.hla_idx2type[hla_idx]

        # 获取序列
        peptide_seq = self.idx2peptide_seq[peptide_idx]
        hla_seq = self.idx2hla_seq[hla_idx]

        # 获取独热编码
        # peptide_onehot = self.sequence_to_onehot(peptide_seq, self.max_pep_len)
        peptide_onehot = self._sequence_to_onehot_fast(peptide_seq, self.max_pep_len)

        # hla_onehot = self.sequence_to_onehot(hla_seq, self.max_hla_len)
        if hla_idx in self._hla_onehot_cache:  # HLA onehot（缓存）
            hla_onehot = self._hla_onehot_cache[hla_idx]
        else:
            hla_onehot = self._sequence_to_onehot_fast(hla_seq, self.max_hla_len)
            self._hla_onehot_cache[hla_idx] = hla_onehot

        # 获取ESM特征
        # peptide_esm_feat = self.peptide_esm_features[peptide_idx]
        # hla_esm_feat = self.hla_esm_features[hla_idx]

        padded_peptide_esm = self.peptide_esm_features[peptide_idx]
        if self.ablate_esm == "zero":
            padded_peptide_esm = torch.zeros_like(padded_peptide_esm)
            hla_esm_feat = torch.zeros_like(self.hla_esm_features[0])
        else:
            hla_esm_feat = self.hla_esm_features[hla_idx]

        pep_len = min(len(peptide_seq), self.max_pep_len)
        if pep_len in self._pep_mask_by_len:
            peptide_mask = self._pep_mask_by_len[pep_len]
        else:
            m = torch.zeros(self.max_pep_len, dtype=torch.float32)
            m[:pep_len] = 1.0
            self._pep_mask_by_len[pep_len] = m
            peptide_mask = m
        if self.iedb_ref_arr is not None:
            iedb_ref = self.iedb_ref_arr[idx] if self.iedb_ref_arr is not None else ""
            pep_len_col = int(self.pep_len_arr[idx]) if self.pep_len_arr is not None else len(peptide_seq)
            return (
                peptide_onehot, padded_peptide_esm, hla_onehot, hla_esm_feat,
                label, peptide_seq, hla_seq, peptide_mask, hla_type_idx, hla_allele,
                iedb_ref, pep_len_col
            )
        else:
            return (
                peptide_onehot, padded_peptide_esm, hla_onehot, hla_esm_feat,
                label, peptide_seq, hla_seq, peptide_mask, hla_type_idx, hla_allele
            )




