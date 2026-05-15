import os
import torch
import pandas as pd
import esm
from tqdm import tqdm
# from esm.models.esmc import ESMC
# from esm.sdk.api import ESMProtein, LogitsConfig, ESMProteinTensor
# from esm.sdk.forge import ESM3ForgeInferenceClient


def extract_esm2_features(sequences, model, batch_converter, device, batch_size=100):
    features = []
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(sequences), batch_size), desc="Extracting ESM2 features", ncols=80):
            batch_seqs = sequences[i:i + batch_size]
            batch_data = [('', seq) for seq in batch_seqs]
            _, _, batch_tokens = batch_converter(batch_data)
            batch_tokens = batch_tokens.to(device)
            results = model(batch_tokens, repr_layers=[33])
            # 取每个序列的[1:len+1]部分（去除CLS和EOS）
            for j, seq in enumerate(batch_seqs):
                emb = results["representations"][33][j, 1:len(seq) + 1, :].cpu()
                features.append(emb)
            del batch_tokens, results
            torch.cuda.empty_cache()
    return features


def extract_esmc_6b_features(sequences, device):
    features = []
    with torch.no_grad():
        for seq in tqdm(sequences, desc="Extracting ESMC features", ncols=80):
            forge_client = ESM3ForgeInferenceClient(model="esmc-6b-2024-12", url="https://forge.evolutionaryscale.ai",
                                                    token="4WEGaEXpuhFIFm3qhB6czi")
            # protein = ESMProtein(sequence=seq)
            # protein_tensor = forge_client.encode(protein)
            protein_tensor = ESMProteinTensor(sequence=esm_encoder_seq(seq, len(seq)).to(device))  # 本地encode加速
            logits_output = forge_client.logits(protein_tensor, LogitsConfig(sequence=True, return_embeddings=True))
            esm_embedding = (logits_output.embeddings.squeeze(0))[1:-1].cpu()
            features.append(esm_embedding)
    return features


def extract_esmc_features(sequences, client, device):
    features = []
    with torch.no_grad():
        for seq in tqdm(sequences, desc="Extracting ESMC features", ncols=80):
            protein_tensor = ESMProteinTensor(sequence=esm_encoder_seq(seq, len(seq)).to(device))
            logits_output = client.logits(protein_tensor, LogitsConfig(sequence=True, return_embeddings=True))
            esm_embedding = (logits_output.embeddings.squeeze(0))[1:-1].cpu()
            assert isinstance(esm_embedding, torch.Tensor)
            features.append(esm_embedding)
    return features


all_amino_acid_number = {'A': 5, 'B': 25, 'C': 23, 'D': 13, 'E': 9,
                         'F': 18, 'G': 6, 'H': 21, 'I': 12, 'J': 3,
                         'K': 15, 'L': 4, 'M': 20, 'N': 17, 'O': 28,
                         'P': 14, 'Q': 16, 'R': 10, 'S': 8, 'T': 11,
                         'U': 26, 'V': 7, 'W': 22, 'X': 24, 'Y': 19,
                         'Z': 27, '_': 32}


def esm_encoder_seq(seq, pad_len):
    s = [all_amino_acid_number[x] for x in seq]
    while len(s) < pad_len:
        s.append(1)
    s.insert(0, 0)
    s.append(2)
    return torch.tensor(s)


def preprocess_dataset(root, peptide_hla_label_csv, hla_seq_csv, device, model_type, dataset_type):
    peptide_csv_path = os.path.join(root, 'raw', peptide_hla_label_csv)
    hla_csv_path = os.path.join(root, 'raw', hla_seq_csv)
    dataset_name = os.path.splitext(peptide_hla_label_csv)[0]  # 提取文件名（不含扩展名）

    # if dataset_type == 'train':
    #     saved_conbination_path = f"./dataset/processed/{dataset_name}"+f"_combination_{model_type}.csv"
    #     saved_hla_features_path = f"./dataset/processed/{dataset_name}"+f"_hla_features_{model_type}.pt"
    #     saved_peptide_features_path = f"./dataset/processed/{dataset_name}"+f"_peptide_features_{model_type}.pt"
    # elif dataset_type == 'valid':
    #     saved_conbination_path = f"./dataset/processed/{dataset_name}"+f"_combination_{model_type}.csv"
    #     saved_hla_features_path = f"./dataset/processed/{dataset_name}"+f"_hla_features_{model_type}.pt"
    #     saved_peptide_features_path = f"./dataset/processed/{dataset_name}"+f"_peptide_features_{model_type}.pt"
    # elif dataset_type == 'test':
    #     saved_conbination_path = f"./dataset/processed/{dataset_name}"+f"_combination_{model_type}.csv"
    #     saved_hla_features_path = f"./dataset/processed/{dataset_name}"+f"_hla_features_{model_type}.pt"
    #     saved_peptide_features_path = f"./dataset/processed/{dataset_name}"+f"_peptide_features_{model_type}.pt"
    # else:
    #     raise ValueError("Invalid dataset type")
    if dataset_type is not None:
        saved_conbination_path = f"./dataset/processed/{dataset_name}" + f"_combination_{model_type}.csv"
        saved_hla_features_path = f"./dataset/processed/{dataset_name}" + f"_hla_features_{model_type}.pt"
        saved_peptide_features_path = f"./dataset/processed/{dataset_name}" + f"_peptide_features_{model_type}.pt"
    else:
        raise ValueError("Invalid dataset type")

    all_outputs_exist = (
            os.path.exists(saved_conbination_path) and
            os.path.exists(saved_hla_features_path) and
            os.path.exists(saved_peptide_features_path)
    )

    if all_outputs_exist:
        print(f"All processed files already exist for [ {dataset_name} ], skipping preprocessing.")
        return saved_conbination_path, saved_peptide_features_path, saved_hla_features_path

    print(f"Starting preprocessing for dataset: {dataset_name}")

    # 1. 读取原始数据
    df = pd.read_csv(peptide_csv_path)
    df['Peptide'] = df['Peptide'].astype(str)
    df['Alleles'] = df['Alleles'].astype(str)

    # 2. 读取HLA序列映射
    if 'pseudosequence' in hla_seq_csv.lower():
        hla_map = {}
        with open(hla_csv_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 2:
                        allele = parts[0]
                        sequence = parts[1]
                        hla_map[allele] = sequence
    else:
        hla_df = pd.read_csv(hla_csv_path)
        hla_map = dict(zip(hla_df['Alleles'], hla_df['Sequence']))

    # 3. 生成所有唯一肽段
    unique_peptides = sorted(df['Peptide'].unique())
    # 检查并过滤非法氨基酸的肽段
    invalid_peptides = []
    for peptide in unique_peptides:
        if not isinstance(peptide, str):
            print(f"Error:Peptide {peptide} is not string type")
            invalid_peptides.append(peptide)
            continue

        illegal_aa = set(peptide) - set(all_amino_acid_number.keys())
        if illegal_aa:
            print(f"Error:Peptide \"{peptide}\"includes illegal amino acids: {illegal_aa}")
            invalid_peptides.append(peptide)
    unique_peptides = sorted([pep for pep in unique_peptides if pep not in invalid_peptides])

    # 4. 生成所有唯一HLA名称
    unique_hla_names = sorted(df['Alleles'].unique())
    # 5. 生成所有唯一HLA序列
    unique_hla_seqs = []
    hla_name2seq = {}
    for hla_name in unique_hla_names:
        seq = hla_map.get(hla_name, "")
        if seq and seq not in unique_hla_seqs:
            unique_hla_seqs.append(seq)
        hla_name2seq[hla_name] = seq

    # 6. 加载ESM2模型
    # print("Loading ESM model...")
    if model_type == 'esm2':
        print("Loading ESM2 model...")
        os.environ['TORCH_HOME'] = './data'
        esm_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        esm_model = esm_model.to(device)
        batch_converter = alphabet.get_batch_converter()
    elif model_type == 'esmc':
        print("Loading ESMC model...")
        os.environ['INFRA_PROVIDER'] = "True"
        client = ESMC.from_pretrained("esmc_600m").to(device)

        # new_embeddings = logits_output.embeddings[0, 1:-1, :].cpu()

    # 7. 提取肽段特征
    # print(f"--Extracting {dataset_type}_peptide features...")
    if os.path.exists(saved_peptide_features_path):
        print(f"已有{dataset_type}_Peptide特征文件，用于重构combination.csv")
        peptide_features_data = torch.load(saved_peptide_features_path, weights_only=True)
        peptide2idx = peptide_features_data['mapping']
    else:
        if model_type == 'esm2':
            peptide_features = extract_esm2_features(unique_peptides, esm_model, batch_converter, device)
        elif model_type == 'esmc':
            # peptide_features = extract_esmc_features(unique_peptides, client, device)
            peptide_features = extract_esmc_6b_features(unique_peptides, device)
        else:
            raise ValueError("Error: model_type must be 'esm2' or 'esmc'")

        peptide2idx = {pep: i for i, pep in enumerate(unique_peptides)}
        torch.save({
            'features': peptide_features,
            'mapping': peptide2idx
        }, saved_peptide_features_path)

    # 8. 提取HLA序列特征
    # print(f"--Extracting {dataset_type}_HLA features...")
    if os.path.exists(saved_hla_features_path):
        print(f"已有{dataset_type}_HLA特征文件，用于重构combination.csv")
        hla_features_data = torch.load(saved_hla_features_path, weights_only=True)
        hla_seq2idx = hla_features_data['mapping']
        hla_name2seq = hla_features_data['name2seq']
    else:
        if model_type == 'esm2':
            hla_features = extract_esm2_features(unique_hla_seqs, esm_model, batch_converter, device)
        elif model_type == 'esmc':
            # hla_features = extract_esmc_features(unique_hla_seqs, client, device)
            hla_features = extract_esmc_6b_features(unique_hla_seqs, device)
        else:
            raise ValueError("Error: model_type must be 'esm2' or 'esmc'")
        hla_seq2idx = {seq: i for i, seq in enumerate(unique_hla_seqs)}
        torch.save({
            'features': hla_features,
            'mapping': hla_seq2idx,
            'name2seq': hla_name2seq,
            'seq2name': {v: k for k, v in hla_name2seq.items()}
        }, saved_hla_features_path)

    # 9. 生成组合索引文件
    print(f"--Generating {dataset_type}_combination.csv...")
    if os.path.exists(saved_conbination_path):
        print(f"已有{dataset_type}_conbination文件")
    else:
        df['peptide_idx'] = df['Peptide'].map(peptide2idx)
        df['hla_seq'] = df['Alleles'].map(hla_name2seq)
        df['hla_idx'] = df['hla_seq'].map(hla_seq2idx)
        df['Label'] = df['Label'].astype(float)

        nan_rows = df[df[['peptide_idx', 'hla_idx']].isna().any(axis=1)]
        if not nan_rows.empty:
            print("Data has NaN rows:")
            print(nan_rows)

        df = df.dropna(subset=['peptide_idx', 'hla_idx'])

        df['peptide_idx'] = df['peptide_idx'].astype(int)
        df['hla_idx'] = df['hla_idx'].astype(int)

        if 'IEDB reference' in df.columns:
            df['iedb_ref'] = df['IEDB reference'].astype(str)
            df['pep_len'] = df['Peptide length'].astype(int)
            df['allele'] = df['Alleles'].astype(str)
            df_out = df[['peptide_idx', 'hla_idx', 'Label', 'iedb_ref', 'pep_len', 'allele']]
            df_out.to_csv(saved_conbination_path, index=False)
        else:
            df[['peptide_idx', 'hla_idx', 'Label']].to_csv(saved_conbination_path, index=False)

    print(f"Dataset preprocessing completed: {dataset_name}")
    return saved_conbination_path, saved_peptide_features_path, saved_hla_features_path


if __name__ == "__main__":
    import os

    print("当前工作目录：", os.getcwd())
    # peptide_hla_label_csv = "./dataset/raw/small_test.csv"  # 包含Peptide, Alleles, Label
    root = "./dataset"
    peptide_hla_label_csv = "iedb_weeklydata.csv"

    # peptide_hla_label_csv = "small_test.csv"
    hla_seq_csv = "all_hla_sequence.csv"  # 包含Alleles, Sequence
    device = "cuda" if torch.cuda.is_available() else "cpu"

    preprocess_dataset(root, peptide_hla_label_csv, hla_seq_csv, device, "esm2", 'test',)

