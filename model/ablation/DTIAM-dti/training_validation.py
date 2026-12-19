import os
import sys

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from utils import (
    load_data_from_csv,
    extract_or_load_compound_features,
    extract_or_load_protein_features,
    roc_auc,
    pr_auc,
    rmse,
    mse,
    pearson,
    spearman,
    ci,
)


# ---------------------------------------------------------------------------
# setting -> data 子文件夹映射
# ---------------------------------------------------------------------------
SETTING_TO_FOLDER = {
    "random": "full_data",
    "warm_start": "full_data",
    "full_data": "full_data",
    "unseen_drug": "unseen_drug",
    "drug_coldstart": "unseen_drug",
    "unseen_protein": "unseen_protein",
    "protein_coldstart": "unseen_protein",
}


def _is_classification(label_series: pd.Series) -> bool:
    """根据 Label 的唯一值数量判断是分类还是回归任务。"""
    unique_vals = label_series.dropna().unique()
    # 只有 2 个唯一值 -> 分类；否则视为回归
    return len(unique_vals) <= 2


FEATURE_MODES = ("pretrained", "protein_hand", "drug_hand", "both_hand")


def run_experiment(
    setting: str,
    data_root: str = "../data",
    model_cache_root: str = "../.feature_cache",
    bermol_model_path: str = "../models/BerMolModel.pkl",
    preset=None,
    ex_model=[],
    feature_mode: str = "pretrained",
) -> None:
    """
    使用 data/{setting_folder} 下已经划分好的 train.csv / val.csv / test.csv
    完成一次完整的训练 + 评估。

    Args:
        setting:         'random'/'warm_start'/'full_data' | 'unseen_drug' | 'unseen_protein'
        data_root:       数据根目录，默认 '../data'
        model_cache_root: 特征缓存根目录
        bermol_model_path: BerMol 预训练模型路径（用于 SMILES 编码）
        preset:          AutoGluon presets（如 'high_quality'）
        ex_model:        AutoGluon excluded_model_types 列表
        feature_mode:    'pretrained'（默认） | 'protein_hand' | 'drug_hand' | 'both_hand'
    """
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"Unknown feature_mode '{feature_mode}'. Supported: {FEATURE_MODES}")

    setting_folder = SETTING_TO_FOLDER.get(setting)
    if setting_folder is None:
        raise ValueError(
            f"Unknown setting '{setting}'. "
            f"Supported: {list(SETTING_TO_FOLDER.keys())}"
        )

    data_dir = os.path.join(data_root, setting_folder)
    assert os.path.isdir(data_dir), f"Data directory not found: {data_dir}"

    train_csv = os.path.join(data_dir, "train.csv")
    val_csv = os.path.join(data_dir, "val.csv")
    test_csv = os.path.join(data_dir, "test.csv")
    for p in [train_csv, test_csv]:
        assert os.path.exists(p), f"Missing file: {p}"

    print("=" * 60)
    print(f"Setting:      {setting}  ->  folder: {setting_folder}")
    print(f"Feature mode: {feature_mode}")
    print(f"Data dir:     {data_dir}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. 读取所有 CSV，合并后统一提取特征
    # ------------------------------------------------------------------
    df_train_raw = pd.read_csv(train_csv)
    df_test_raw = pd.read_csv(test_csv)
    df_val_raw = pd.read_csv(val_csv) if os.path.exists(val_csv) else None

    # 去掉 unnamed 索引列
    for df in [df_train_raw, df_test_raw] + ([df_val_raw] if df_val_raw is not None else []):
        df.drop(columns=[c for c in df.columns if "Unnamed" in c], inplace=True, errors="ignore")

    # 合并所有 split，保证所有出现过的 ID 都被编码
    all_frames = [df_train_raw, df_test_raw]
    if df_val_raw is not None:
        all_frames.append(df_val_raw)
    df_all = pd.concat(all_frames, ignore_index=True)

    # 判断任务类型
    is_cls = _is_classification(df_all["Label"])
    task_type = "classification" if is_cls else "regression"
    print(f"Task type (auto-detected): {task_type}")

    # ------------------------------------------------------------------
    # 2. 特征提取 / 加载缓存
    # ------------------------------------------------------------------
    cache_dir = os.path.join(model_cache_root, setting_folder)
    comp_cache = os.path.join(cache_dir, "compound_features.pkl")
    prot_cache = os.path.join(cache_dir, "protein_features.pkl")

    comp_feat = extract_or_load_compound_features(
        smiles_series=df_all["SMILES"],
        ids_series=df_all["DrugBank ID"],
        cache_path=comp_cache,
        bermol_model_path=bermol_model_path,
        feature_mode=feature_mode,
    )

    prot_feat = extract_or_load_protein_features(
        seq_series=df_all["Target Sequence"],
        ids_series=df_all["Gene"],
        cache_path=prot_cache,
        feature_mode=feature_mode,
    )

    # ------------------------------------------------------------------
    # 3. 打包训练 / 验证 / 测试 DataFrame
    # ------------------------------------------------------------------
    print("Packing features ...")
    train_data = load_data_from_csv(train_csv, comp_feat, prot_feat)
    test_data = load_data_from_csv(test_csv, comp_feat, prot_feat)
    val_data = load_data_from_csv(val_csv, comp_feat, prot_feat) if df_val_raw is not None else None

    print(f"Train shape: {train_data.shape}")
    print(f"Test  shape: {test_data.shape}")
    if val_data is not None:
        print(f"Val   shape: {val_data.shape}")

    # ------------------------------------------------------------------
    # 4. 训练 AutoGluon 模型
    # ------------------------------------------------------------------
    eval_metric = None  # AutoGluon 默认根据 label 类型选择
    if is_cls:
        # 二分类用 AUROC
        eval_metric = "roc_auc"

    predictor = TabularPredictor(
        label="y",
        eval_metric=eval_metric,
        path=f"../models/{setting_folder}.{feature_mode}",
    ).fit(
        train_data=train_data,
        tuning_data=val_data,          # 有验证集就传 tuning_data
        excluded_model_types=ex_model,
        presets=preset,
    )

    # ------------------------------------------------------------------
    # 5. 在测试集上评估
    # ------------------------------------------------------------------
    test_data_nolab = test_data.drop(columns=["y"])

    if is_cls:
        # 分类任务 —— Prediction 列为正类概率
        pred_probs = predictor.predict_proba(test_data_nolab)
        pos_col = pred_probs.columns[-1]
        pred_scores = np.array(pred_probs[pos_col]).flatten()

        auroc = roc_auc(np.array(test_data["y"]), pred_scores)
        aupr = pr_auc(np.array(test_data["y"]), pred_scores)

        print("\n" + "=" * 60)
        print(f"[{setting_folder}] Test AUROC: {auroc:.6f}")
        print(f"[{setting_folder}] Test AUPR:  {aupr:.6f}")
        print("=" * 60)

        res = pd.DataFrame([{"Setting": setting_folder, "AUROC": auroc, "AUPR": aupr}])

    else:
        # 回归任务 —— Prediction 列为回归值
        pred_scores = np.array(predictor.predict(test_data_nolab)).flatten()

        G = np.array(test_data["y"])
        P = pred_scores

        ret = [rmse(G, P), mse(G, P), pearson(G, P), spearman(G, P), ci(G, P)]

        print("\n" + "=" * 60)
        print(f"[{setting_folder}] RMSE:    {ret[0]:.6f}")
        print(f"[{setting_folder}] MSE:     {ret[1]:.6f}")
        print(f"[{setting_folder}] Pearson: {ret[2]:.6f}")
        print(f"[{setting_folder}] Spearman:{ret[3]:.6f}")
        print(f"[{setting_folder}] CI:      {ret[4]:.6f}")
        print("=" * 60)

        res = pd.DataFrame([{
            "Setting": setting_folder,
            "RMSE": ret[0], "MSE": ret[1],
            "Pearson": ret[2], "Spearman": ret[3], "CI": ret[4],
        }])

    # ------------------------------------------------------------------
    # 6. 保存评估指标
    # ------------------------------------------------------------------
    os.makedirs("../results", exist_ok=True)
    out_path = f"../results/{setting_folder}.{feature_mode}.csv"
    res.to_csv(out_path, index=False, sep="\t")
    print(f"Results saved to {out_path}")

    # ------------------------------------------------------------------
    # 7. 输出 test_p.csv：原始 test.csv + Prediction 列
    # ------------------------------------------------------------------
    test_p_df = df_test_raw.copy()
    test_p_df["Prediction"] = pred_scores
    test_p_path = os.path.join(data_dir, f"test_p.{feature_mode}.csv")
    test_p_df.to_csv(test_p_path, index=False)
    print(f"Predictions saved to {test_p_path}  (shape: {test_p_df.shape})")


if __name__ == "__main__":
    # 用法: python training_validation.py <setting> [feature_mode]
    # 例如: python training_validation.py random
    #       python training_validation.py random protein_hand
    #       python training_validation.py unseen_drug drug_hand
    #       python training_validation.py unseen_protein both_hand
    setting = sys.argv[1] if len(sys.argv) > 1 else "random"
    feature_mode = sys.argv[2] if len(sys.argv) > 2 else "pretrained"
    run_experiment(setting, feature_mode=feature_mode)
