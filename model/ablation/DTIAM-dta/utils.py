import os
import pickle
from typing import Tuple, Dict
from math import sqrt

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics


# ============================================================
# 手工特征加载（interpro_array / morgan，按 index 读取 .npy）
# ============================================================

def load_interpro_feat(data_dir: str) -> Dict[int, np.ndarray]:
    """
    从 kiba_embedding/interpro_array/ 按 Protein_index 加载蛋白手工特征。
    返回 {protein_index: feature_vector} 字典。
    """
    feat_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "kiba_embedding", "interpro_array")
    # 扫描所有 npy 文件
    result = {}
    for fname in os.listdir(feat_dir):
        if fname.endswith(".npy"):
            idx = int(fname[:-4])
            result[idx] = np.load(os.path.join(feat_dir, fname)).astype(np.float32)
    print(f"已加载 interpro_array 手工蛋白特征: {len(result)} 个")
    return result


def load_morgan_feat(data_dir: str) -> Dict[int, np.ndarray]:
    """
    从 kiba_embedding/morgan/ 按 SMILES_index 加载药物手工特征。
    返回 {smiles_index: feature_vector} 字典。
    """
    feat_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "kiba_embedding", "morgan")
    result = {}
    for fname in os.listdir(feat_dir):
        if fname.endswith(".npy"):
            idx = int(fname[:-4])
            result[idx] = np.load(os.path.join(feat_dir, fname)).astype(np.float32)
    print(f"已加载 morgan 手工药物特征: {len(result)} 个")
    return result


# ============================================================
# 特征提取函数（保持原有算法：BerMol提取药物特征，ESM2提取蛋白特征）
# ============================================================

def cal_comp_feat(smiles_list: list, bermol_model_path: str, device: str = "cuda") -> Dict:
    """
    使用 BerMol 预训练模型提取药物 SMILES 特征。
    输入: SMILES 字符串列表
    输出: {SMILES: feature_vector} 字典
    """
    with open(bermol_model_path, "rb") as f:
        import dill as pickle
        comp_model = pickle.load(f)
        comp_model.model.to(device)
        comp_model.model.eval()

    def smi_to_vec(smi):
        output = comp_model.transform(smi, device)
        return output[1].cpu().detach().numpy().reshape(-1)

    comp_feat = {}
    for smi in smiles_list:
        if smi not in comp_feat:
            comp_feat[smi] = smi_to_vec(smi)

    return comp_feat


def cal_prot_feat(seq_list: list, device: str = "cuda") -> Dict:
    """
    使用 ESM2 预训练模型提取蛋白序列特征。
    输入: 蛋白序列列表
    输出: {seq: feature_vector} 字典
    """
    import torch
    import esm

    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.cuda()
    batch_converter = alphabet.get_batch_converter()
    model.eval()
    repr_layer = model.num_layers

    def seq_to_vec(seq, max_length=1022):
        data = [("tmp", seq[:max_length])]
        _, _, batch_tokens = batch_converter(data)
        batch_tokens = batch_tokens.to(device=device, non_blocking=True)
        with torch.no_grad():
            results = model(batch_tokens, repr_layers=[repr_layer])
        token_representations = results["representations"][repr_layer]
        sequence_representations = token_representations[0, 1:].mean(0)
        return sequence_representations.cpu().detach().numpy().reshape(-1)

    prot_feat = {}
    for seq in seq_list:
        if seq not in prot_feat:
            prot_feat[seq] = seq_to_vec(seq)

    return prot_feat


# ============================================================
# 数据加载函数（从 kiba_data/{setting}/{train|val|test}.csv 读取）
# ============================================================

def load_kiba_data(data_dir: str, comp_feat: Dict, prot_feat: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    从 kiba_data 目录加载 train / val / test CSV 并打包特征。
    CSV 列: SMILES, Protein, Y, SMILES_index, Protein_index
    """
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    val   = pd.read_csv(os.path.join(data_dir, "val.csv"))
    test  = pd.read_csv(os.path.join(data_dir, "test.csv"))
    return pack_kiba(train, comp_feat, prot_feat), \
           pack_kiba(val,   comp_feat, prot_feat), \
           pack_kiba(test,  comp_feat, prot_feat)


def pack_kiba(data: pd.DataFrame, comp_feat: Dict, prot_feat: Dict) -> pd.DataFrame:
    """
    将 SMILES 和 Protein 序列对应的特征拼接成一行，加上标签 y。
    保持与原始 pack() 完全一致的输出格式（仅输入来源变了）。
    comp_feat / prot_feat 可以是：
      - 预训练特征: {SMILES/seq: vector} 字典，pack_kiba 按字符串查
      - 手工特征:   {index: vector} 字典，pack_kiba_by_idx 按 index 查
    """
    vecs = []
    for i in range(len(data)):
        smi, seq = data.iloc[i]["SMILES"], data.iloc[i]["Protein"]
        vecs.append(list(comp_feat[smi]) + list(prot_feat[seq]))
    vecs_df = pd.DataFrame(vecs)
    vecs_df["y"] = data["Y"].values
    return vecs_df


def pack_kiba_by_idx(data: pd.DataFrame, comp_feat: Dict, prot_feat: Dict) -> pd.DataFrame:
    """
    使用 CSV 中的 SMILES_index / Protein_index 从 {index: vector} 字典取特征。
    """
    vecs = []
    for i in range(len(data)):
        c_idx = int(data.iloc[i]["SMILES_index"])
        p_idx = int(data.iloc[i]["Protein_index"])
        vecs.append(list(comp_feat[c_idx]) + list(prot_feat[p_idx]))
    vecs_df = pd.DataFrame(vecs)
    vecs_df["y"] = data["Y"].values
    return vecs_df


def load_kiba_data_mix(data_dir: str, comp_feat, prot_feat,
                       comp_by_idx: bool, prot_by_idx: bool):
    """
    混合加载：comp_feat / prot_feat 可各自独立选择按字符串查还是按 index 查。
    comp_by_idx=True  表示 comp_feat 是 {index: vector} 手工特征
    comp_by_idx=False 表示 comp_feat 是 {SMILES: vector} 预训练特征
    prot_by_idx  同理
    """
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    val   = pd.read_csv(os.path.join(data_dir, "val.csv"))
    test  = pd.read_csv(os.path.join(data_dir, "test.csv"))

    def _pack(df):
        if comp_by_idx and prot_by_idx:
            return pack_kiba_by_idx(df, comp_feat, prot_feat)
        elif comp_by_idx and not prot_by_idx:
            vecs = []
            for i in range(len(df)):
                c_idx = int(df.iloc[i]["SMILES_index"])
                seq = df.iloc[i]["Protein"]
                vecs.append(list(comp_feat[c_idx]) + list(prot_feat[seq]))
            vdf = pd.DataFrame(vecs); vdf["y"] = df["Y"].values
            return vdf
        elif not comp_by_idx and prot_by_idx:
            vecs = []
            for i in range(len(df)):
                smi = df.iloc[i]["SMILES"]
                p_idx = int(df.iloc[i]["Protein_index"])
                vecs.append(list(comp_feat[smi]) + list(prot_feat[p_idx]))
            vdf = pd.DataFrame(vecs); vdf["y"] = df["Y"].values
            return vdf
        else:
            return pack_kiba(df, comp_feat, prot_feat)

    return _pack(train), _pack(val), _pack(test)


# ============================================================
# 以下为原始指标计算函数，保持不变
# ============================================================

def load_data(data_path: str, fold_idx: int, comp_feat: Dict, prot_feat: Dict) -> Tuple:
    """Load training and testing data."""
    print("Loading data ...")
    train = pd.read_csv(data_path + "train_fold_" + str(fold_idx) + ".csv")
    test = pd.read_csv(data_path + "test_fold_" + str(fold_idx) + ".csv")
    train.columns = ["cid", "pid", "label"]
    test.columns = ["cid", "pid", "label"]
    return pack(train, comp_feat, prot_feat), pack(test, comp_feat, prot_feat)


def pack(data: pd.DataFrame, comp_feat: Dict, prot_feat: Dict) -> pd.DataFrame:
    """Pack compound and protein features into a dataframe."""
    vecs = []
    for i in range(len(data)):
        cid, pid = data.iloc[i, :2]
        vecs.append(list(comp_feat[str(cid)]) + list(prot_feat[pid]))
    vecs_df = pd.DataFrame(vecs)
    vecs_df["y"] = data["label"]
    return vecs_df


def roc_auc(y: np.ndarray, pred: np.ndarray) -> float:
    """Compute the ROC AUC score."""
    fpr, tpr, _ = metrics.roc_curve(y, pred)
    roc_auc = metrics.auc(fpr, tpr)
    return roc_auc


def pr_auc(y: np.ndarray, pred: np.ndarray) -> float:
    """Compute the Precision-Recall AUC score."""
    precision, recall, _ = metrics.precision_recall_curve(y, pred)
    pr_auc = metrics.auc(recall, precision)
    return pr_auc


def rmse(y: np.ndarray, f: np.ndarray) -> float:
    """Compute the Root Mean Squared Error."""
    rmse = sqrt(((y - f) ** 2).mean(axis=0))
    return rmse


def mse(y: np.ndarray, f: np.ndarray) -> float:
    """Compute the Mean Squared Error."""
    mse = ((y - f) ** 2).mean(axis=0)
    return mse


def pearson(y: np.ndarray, f: np.ndarray) -> float:
    """Compute the Pearson correlation coefficient."""
    rp = np.corrcoef(y, f)[0, 1]
    return rp


def spearman(y: np.ndarray, f: np.ndarray) -> float:
    """Compute the Spearman correlation coefficient."""
    rs = stats.spearmanr(y, f)[0]
    return rs


def ci(y: np.ndarray, f: np.ndarray) -> float:
    """Compute the Concordance Index."""
    ind = np.argsort(y)
    y = y[ind]
    f = f[ind]
    i = len(y) - 1
    j = i - 1
    z = 0.0
    S = 0.0
    while i > 0:
        while j >= 0:
            if y[i] > y[j]:
                z = z + 1
                u = f[i] - f[j]
                if u > 0:
                    S = S + 1
                elif u == 0:
                    S = S + 0.5
            j = j - 1
        i = i - 1
        j = i - 1
    ci = S / z
    return ci
