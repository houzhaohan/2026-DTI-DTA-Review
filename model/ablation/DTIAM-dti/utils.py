import os
import pickle
from typing import Tuple, Dict
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics


# ---------------------------------------------------------------------------
# feature_mode 说明：
#   'pretrained'    —— 默认，使用预训练模型 (BerMol + ESM2)
#   'protein_hand'  —— protein 用 biosnap_embedding/interpro_array，drug 仍用 BerMol
#   'drug_hand'     —— drug    用 biosnap_embedding/morgan，drug 仍用 ESM2
#   'both_hand'     —— 两个都用手工特征
# ---------------------------------------------------------------------------

BIOSNAP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "biosnap_embedding"))
INTERPRO_DIR = os.path.join(BIOSNAP_ROOT, "interpro_array")
MORGAN_DIR = os.path.join(BIOSNAP_ROOT, "morgan")


def _mode_aware_cache_path(cache_path: str, feature_mode: str) -> str:
    """给缓存路径加 feature_mode 后缀，避免不同模式冲突。"""
    base, ext = os.path.splitext(cache_path)
    return f"{base}.{feature_mode}{ext}"


def _load_npy_from_dir(npy_dir: str, ids) -> Dict[str, np.ndarray]:
    """
    从目录批量加载 .npy 特征文件，键为 ID（不带后缀）。
    若某个 ID 找不到，填零向量（取第一个存在文件的维度）。
    """
    npy_dir = os.path.abspath(npy_dir)
    if not os.path.isdir(npy_dir):
        raise FileNotFoundError(f"npy directory not found: {npy_dir}")

    # 一次性把目录里所有 npy 载入，避免反复 IO
    npy_map: Dict[str, np.ndarray] = {}
    for fname in os.listdir(npy_dir):
        if fname.endswith(".npy"):
            key = fname[:-4]
            npy_map[key] = np.load(os.path.join(npy_dir, fname)).reshape(-1)

    if not npy_map:
        raise RuntimeError(f"No .npy files found in {npy_dir}")

    vec_dim = next(iter(npy_map.values())).shape[0]

    result: Dict[str, np.ndarray] = {}
    missing = 0
    for uid in ids:
        key = str(uid)
        if key in npy_map:
            result[key] = npy_map[key]
        else:
            missing += 1
            result[key] = np.zeros(vec_dim, dtype=np.float32)

    if missing > 0:
        print(f"Warning: {missing}/{len(ids)} ids not found in {npy_dir}, filled with zeros.")
    return result


# ---------------------------------------------------------------------------
# 特征提取：化合物 (BerMol) + 蛋白质 (ESM)
# ---------------------------------------------------------------------------

def _load_bermol_predictor(model_path: str):
    """
    加载 BerMol 预训练模型（直接 dill.load，绕开 BerMolPreTrainer.load 里对
    不存在的 best_model.pth 的二次加载）。

    pkl 文件里 dump 的就是整个 predictor 对象（含 self.model），
    trainer.py 里的 load_model 只是额外用外部 checkpoint 覆盖 —— 我们不需要。
    """
    import dill as pickle_dill   # 注册 Python 2 __builtin__ 兼容
    import torch
    from bermol.trainer import BerMolPreTrainer  # noqa: F401  (触发模块注册)

    model_path = os.path.abspath(model_path)
    with open(model_path, "rb") as f:
        predictor = pickle_dill.load(f)

    predictor.model.eval()
    return predictor


def _load_esm_model():
    """加载 ESM2 预训练模型，用于蛋白质序列 -> 向量。"""
    import esm

    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval()
    repr_layer = model.num_layers
    return model, alphabet, repr_layer


def extract_or_load_compound_features(
    smiles_series: pd.Series,
    ids_series: pd.Series,
    cache_path: str,
    bermol_model_path: str = "../models/BerMolModel.pkl",
    device: str = "cuda",
    feature_mode: str = "pretrained",
) -> Dict[str, np.ndarray]:
    """
    提取（或从缓存加载）化合物特征。

    Args:
        smiles_series: SMILES 字符串序列
        ids_series:     对应的化合物 ID（如 DrugBank ID）
        cache_path:     特征缓存 pickle 路径
        bermol_model_path: BerMol 预训练模型路径
        device:         'cuda' 或 'cpu'
        feature_mode:   'pretrained' | 'drug_hand' | 'both_hand'

    Returns:
        {compound_id: np.ndarray} 字典
    """
    unique_ids = ids_series.dropna().unique().tolist()

    # ---- 手工特征模式：直接从 morgan npy 目录加载 ----
    if feature_mode in ("drug_hand", "both_hand"):
        print(f"Loading compound morgan features from {MORGAN_DIR} ...")
        return _load_npy_from_dir(MORGAN_DIR, unique_ids)

    # ---- 预训练模式 ----
    # cache_path 里拼上 feature_mode 后缀，避免不同模式共享同一缓存
    _cache = _mode_aware_cache_path(cache_path, feature_mode)
    if os.path.exists(_cache):
        print(f"Loading cached compound features from {_cache} ...")
        with open(_cache, "rb") as f:
            return pickle.load(f)

    # 去重
    unique = pd.DataFrame({"id": ids_series.values, "smi": smiles_series.values})
    unique = unique.drop_duplicates(subset=["id"]).reset_index(drop=True)

    print(f"Extracting compound features for {len(unique)} unique compounds ...")
    predictor = _load_bermol_predictor(bermol_model_path)
    predictor.model.to(device)

    comp_feat = {}
    for _, row in unique.iterrows():
        cid, smi = row["id"], row["smi"]
        try:
            _, pooled = predictor.transform(smi, device)
            comp_feat[str(cid)] = pooled.cpu().detach().numpy().reshape(-1)
        except Exception as e:
            print(f"Warning: failed to encode SMILES for {cid}: {e}")
            comp_feat[str(cid)] = np.zeros(768)

    os.makedirs(os.path.dirname(_cache) or ".", exist_ok=True)
    with open(_cache, "wb") as f:
        pickle.dump(comp_feat, f)
    print(f"Compound features cached to {_cache}")

    return comp_feat


def extract_or_load_protein_features(
    seq_series: pd.Series,
    ids_series: pd.Series,
    cache_path: str,
    max_length: int = 1022,
    feature_mode: str = "pretrained",
) -> Dict[str, np.ndarray]:
    """
    提取（或从缓存加载）蛋白质特征。

    Args:
        seq_series:  蛋白质氨基酸序列
        ids_series:  对应的蛋白质 ID（如 Gene / UniProt ID）
        cache_path:  特征缓存 pickle 路径
        max_length:  ESM 输入最大长度
        feature_mode: 'pretrained' | 'protein_hand' | 'both_hand'

    Returns:
        {protein_id: np.ndarray} 字典
    """
    unique_ids = ids_series.dropna().unique().tolist()

    # ---- 手工特征模式：直接从 interpro_array npy 目录加载 ----
    if feature_mode in ("protein_hand", "both_hand"):
        print(f"Loading protein interpro features from {INTERPRO_DIR} ...")
        return _load_npy_from_dir(INTERPRO_DIR, unique_ids)

    # ---- 预训练模式 ----
    _cache = _mode_aware_cache_path(cache_path, feature_mode)
    if os.path.exists(_cache):
        print(f"Loading cached protein features from {_cache} ...")
        with open(_cache, "rb") as f:
            return pickle.load(f)

    # 去重
    unique = pd.DataFrame({"id": ids_series.values, "seq": seq_series.values})
    unique = unique.drop_duplicates(subset=["id"]).reset_index(drop=True)

    print(f"Extracting protein features for {len(unique)} unique proteins ...")
    model, alphabet, repr_layer = _load_esm_model()
    batch_converter = alphabet.get_batch_converter()

    device = "cuda" if torch_available_cuda() else "cpu"
    model = model.to(device)

    prot_feat = {}
    for _, row in unique.iterrows():
        pid, seq = row["id"], row["seq"]
        try:
            data = [(str(pid), str(seq)[:max_length])]
            _, _, batch_tokens = batch_converter(data)
            batch_tokens = batch_tokens.to(device, non_blocking=True)

            import torch
            with torch.no_grad():
                results = model(batch_tokens, repr_layers=[repr_layer])
            token_repr = results["representations"][repr_layer]
            seq_repr = token_repr[0, 1:].mean(0)
            prot_feat[str(pid)] = seq_repr.cpu().detach().numpy().reshape(-1)
        except Exception as e:
            print(f"Warning: failed to encode protein {pid}: {e}")
            prot_feat[str(pid)] = np.zeros(1280)

    os.makedirs(os.path.dirname(_cache) or ".", exist_ok=True)
    with open(_cache, "wb") as f:
        pickle.dump(prot_feat, f)
    print(f"Protein features cached to {_cache}")

    return prot_feat


def torch_available_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# 数据加载 & 打包
# ---------------------------------------------------------------------------

def load_data_from_csv(
    csv_path: str,
    comp_feat: Dict[str, np.ndarray],
    prot_feat: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    从 CSV 读取药物-靶点互作数据，并打包成 AutoGluon 可训练的 DataFrame。

    CSV 列要求: ['DrugBank ID', 'Gene', 'Label'] （SMILES / Target Sequence 可选）
    """
    df = pd.read_csv(csv_path)
    # 去掉可能存在的 unnamed 索引列
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    # 只保留需要的列
    id_cols = [c for c in ["DrugBank ID", "Gene", "Label"] if c in df.columns]
    df = df[id_cols].copy()
    df.columns = ["cid", "pid", "label"]

    return pack(df, comp_feat, prot_feat)


def pack(
    data: pd.DataFrame,
    comp_feat: Dict[str, np.ndarray],
    prot_feat: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    将化合物 + 蛋白质特征拼接成单一向量，附加标签列 'y'。

    用 numpy 连续数组直接构造 DataFrame，避免 Python list of lists 导致
    超宽特征（如 interpro 45899 维）时内存爆炸 / swap。
    """
    if not comp_feat or not prot_feat:
        raise ValueError("comp_feat 和 prot_feat 不能为空")

    comp_dim = next(iter(comp_feat.values())).shape[0]
    prot_dim = next(iter(prot_feat.values())).shape[0]
    n = len(data)
    dim = comp_dim + prot_dim

    cids = data.iloc[:, 0].astype(str).values
    pids = data.iloc[:, 1].astype(str).values

    # float32 比默认 float64 省一半内存，AutoGluon 训练精度够
    matrix = np.empty((n, dim), dtype=np.float32)
    missing = 0
    comp_zero = np.zeros(comp_dim, dtype=np.float32)
    prot_zero = np.zeros(prot_dim, dtype=np.float32)

    for i in range(n):
        cid, pid = cids[i], pids[i]
        cv = comp_feat.get(cid)
        if cv is None:
            missing += 1
            matrix[i, :comp_dim] = comp_zero
        else:
            matrix[i, :comp_dim] = cv[:comp_dim] if len(cv) >= comp_dim else np.pad(cv, (0, comp_dim - len(cv)))

        pv = prot_feat.get(pid)
        if pv is None:
            missing += 1
            matrix[i, comp_dim:] = prot_zero
        else:
            matrix[i, comp_dim:] = pv[:prot_dim] if len(pv) >= prot_dim else np.pad(pv, (0, prot_dim - len(pv)))

    if missing > 0:
        print(f"Warning: {missing} out of {n} samples have missing features (filled with zeros).")

    vecs_df = pd.DataFrame(matrix, dtype=np.float32)
    vecs_df["y"] = data["label"].values.astype(np.int64)
    return vecs_df


# ---------------------------------------------------------------------------
# 原始 pack 函数兼容（从旧的 load_data 调用）
# ---------------------------------------------------------------------------

def load_data_kfold(
    data_path: str,
    fold_idx: int,
    comp_feat: Dict,
    prot_feat: Dict,
) -> Tuple:
    """保留旧的 k-fold 数据加载逻辑，兼容历史调用。"""
    train = pd.read_csv(data_path + "train_fold_" + str(fold_idx) + ".csv")
    test = pd.read_csv(data_path + "test_fold_" + str(fold_idx) + ".csv")
    train.columns = ["cid", "pid", "label"]
    test.columns = ["cid", "pid", "label"]
    return pack(train, comp_feat, prot_feat), pack(test, comp_feat, prot_feat)


# ---------------------------------------------------------------------------
# 评估指标
# ---------------------------------------------------------------------------

def roc_auc(y: np.ndarray, pred: np.ndarray) -> float:
    fpr, tpr, _ = metrics.roc_curve(y, pred)
    return metrics.auc(fpr, tpr)


def pr_auc(y: np.ndarray, pred: np.ndarray) -> float:
    precision, recall, _ = metrics.precision_recall_curve(y, pred)
    return metrics.auc(recall, precision)


def rmse(y: np.ndarray, f: np.ndarray) -> float:
    return sqrt(((y - f) ** 2).mean(axis=0))


def mse(y: np.ndarray, f: np.ndarray) -> float:
    return ((y - f) ** 2).mean(axis=0)


def pearson(y: np.ndarray, f: np.ndarray) -> float:
    return np.corrcoef(y, f)[0, 1]


def spearman(y: np.ndarray, f: np.ndarray) -> float:
    return stats.spearmanr(y, f)[0]


def ci(y: np.ndarray, f: np.ndarray) -> float:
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
    return S / z
