import os
import sys
import argparse

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from utils import (
    cal_comp_feat, cal_prot_feat, load_kiba_data, load_kiba_data_mix,
    load_interpro_feat, load_morgan_feat,
    rmse, mse, pearson, spearman, ci, roc_auc, pr_auc,
)


# setting 名称 → kiba_data 子目录名
SETTING_MAP = {
    "warm_start":        "random",
    "drug_coldstart":    "unseen_drug",
    "protein_coldstart": "unseen_protein",
}

# 项目根目录（无论从哪里执行都能正确定位）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_dta(dataset: str, setting: str, preset=None, ex_model=None,
            bermol_model_path: str = None,
            device: str = "cuda",
            feature_mode: int = 0) -> None:
    """
    使用 kiba_data/{setting}/ 下已划分好的 train / val / test CSV 训练并评估 DTA 模型。

    feature_mode:
      0 (默认): protein=ESM2 预训练, drug=BerMol 预训练
      1:        protein=interpro_array 手工, drug=BerMol 预训练
      2:        protein=ESM2 预训练, drug=morgan 手工
      3:        protein=interpro_array 手工, drug=morgan 手工
    """
    if ex_model is None:
        ex_model = ["XGB"]  # AutoGluon 内部短名是 XGB，不是 XGBoost
    assert dataset == "kiba", "当前仅支持 kiba 数据集"
    assert setting in SETTING_MAP, \
        f"setting 应在 {list(SETTING_MAP.keys())} 中"
    assert feature_mode in (0, 1, 2, 3), "feature_mode 应为 0/1/2/3"

    if bermol_model_path is None:
        bermol_model_path = os.path.join(PROJECT_ROOT, "models", "BerMolModel_base.pkl")

    subdir = SETTING_MAP[setting]
    data_dir = os.path.join(PROJECT_ROOT, "kiba_data", subdir)
    assert os.path.isdir(data_dir), f"目录不存在: {data_dir}"

    # ── 1. 收集所有唯一的 SMILES 和 Protein 序列 ──────────────────
    print(f"读取 {data_dir} 下的 train / val / test ...")
    dfs = [pd.read_csv(os.path.join(data_dir, f"{split}.csv"))
           for split in ("train", "val", "test")]
    all_data = pd.concat(dfs, ignore_index=True)

    unique_smiles = sorted(all_data["SMILES"].unique().tolist())
    unique_proteins = sorted(all_data["Protein"].unique().tolist())
    print(f"唯一药物数: {len(unique_smiles)}, 唯一蛋白数: {len(unique_proteins)}")

    # ── 2. 根据 feature_mode 选择特征来源 ─────────────────────────
    comp_by_idx = feature_mode in (2, 3)   # drug 用手工
    prot_by_idx = feature_mode in (1, 3)   # protein 用手工

    if comp_by_idx:
        print("加载 morgan 手工药物特征 ...")
        comp_feat = load_morgan_feat(data_dir)
    else:
        print("计算 BerMol 药物特征 ...")
        comp_feat = cal_comp_feat(unique_smiles, bermol_model_path, device)

    if prot_by_idx:
        print("加载 interpro_array 手工蛋白特征 ...")
        prot_feat = load_interpro_feat(data_dir)
    else:
        print("计算 ESM2 蛋白特征 ...")
        prot_feat = cal_prot_feat(unique_proteins, device)

    # ── 3. 打包 train / val / test ─────────────────────────────────
    train_data, val_data, test_data = load_kiba_data_mix(
        data_dir, comp_feat, prot_feat,
        comp_by_idx=comp_by_idx, prot_by_idx=prot_by_idx)
    print(f"train: {train_data.shape}, val: {val_data.shape}, test: {test_data.shape}")

    # ── 4. 训练 AutoGluon TabularPredictor ─────────────────────────
    print(f"训练 TabularPredictor ...")
    predictor = TabularPredictor(
        label="y",
        eval_metric=None,  # DTA 回归任务，使用默认 RMSE
    ).fit(
        train_data=train_data,
        tuning_data=val_data,         # 显式传入验证集
        excluded_model_types=ex_model,
        presets=preset,
    )

    # ── 5. 在 test 上评估 ──────────────────────────────────────────
    test_data_nolab = test_data.drop(columns=["y"])
    pred_scores = predictor.predict(test_data_nolab)

    G, P = np.array(test_data["y"]), np.array(pred_scores)
    ret = [rmse(G, P), mse(G, P), pearson(G, P), spearman(G, P), ci(G, P)]

    mode_desc = {0: "ESM2+BerMol",
                 1: "interpro_array+BerMol",
                 2: "ESM2+morgan",
                 3: "interpro_array+morgan"}[feature_mode]
    print(f"\n=== 测试集结果 ({dataset} / {setting} / mode={mode_desc}) ===")
    print(f"RMSE: {ret[0]:.4f},  MSE: {ret[1]:.4f},  "
          f"Pearson: {ret[2]:.4f},  Spearman: {ret[3]:.4f},  CI: {ret[4]:.4f}")

    # ── 6. 保存结果（文件名带 mode 后缀）───────────────────────────
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    res_df = pd.DataFrame([ret], columns=["RMSE", "MSE", "Pearson", "Spearman", "CI"])
    out_path = os.path.join(results_dir, f"{dataset}_{setting}_mode{feature_mode}.csv")
    res_df.to_csv(out_path, index=False)
    print(f"指标结果已保存到 {out_path}")

    # ── 7. 输出 test_p.csv（原始 test.csv + Prediction 列）────────
    test_p = pd.read_csv(os.path.join(data_dir, "test.csv"))
    test_p["Prediction"] = np.array(pred_scores)
    test_p_path = os.path.join(data_dir, f"test_p_mode{feature_mode}.csv")
    test_p.to_csv(test_p_path, index=False)
    print(f"预测值已保存到 {test_p_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",  type=str, default="kiba")
    parser.add_argument("--setting",  type=str, required=True,
                        choices=list(SETTING_MAP.keys()))
    parser.add_argument("--preset",   type=str, default=None)
    parser.add_argument("--device",   type=str, default="cuda")
    parser.add_argument("--bermol_model_path", type=str,
                        default=os.path.join(PROJECT_ROOT, "models", "BerMolModel_base.pkl"))
    parser.add_argument("--feature_mode", type=int, default=0,
                        choices=[0, 1, 2, 3],
                        help="0:ESM2+BerMol  1:interpro+BerMol  "
                             "2:ESM2+morgan  3:interpro+morgan")
    args = parser.parse_args()

    run_dta(args.dataset, args.setting, preset=args.preset,
            bermol_model_path=args.bermol_model_path,
            device=args.device,
            feature_mode=args.feature_mode)
