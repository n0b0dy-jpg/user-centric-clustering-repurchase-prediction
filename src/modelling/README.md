# Member B · 三阶段建模代码（新数据集）

数据：A 的 UCI Online Retail II 客户级表（1902 / 408 / 408，25 列，正例率约 0.71）。

## 运行

```bash
pip install pandas numpy scikit-learn matplotlib imbalanced-learn scipy
pip install torch --index-url https://download.pytorch.org/whl/cpu   # 可选

cd 新/B_实验
python 01_audit.py            # 数据审计与信号检查（先看这一步的结论）
python 02_recluster.py        # 聚类 + 聚类特征导出
python 03_experiment_matrix.py  # 主实验矩阵
```

- 数据自动定位：脚本在 `B_实验/` 下运行时去上级目录找 `train_70.csv`，不用复制数据。
- 没装 torch 会自动跳过 MLP；`$env:FAST="1"` 快速跑；`$env:B_MODELS="lr,rf"` 只跑传统模型。
- `.py` 与 `.ipynb` 内容一致；改完代码运行 `python build_notebooks.py` 同步 notebook。

## 协议

1. 划分沿用 A 的 1902 / 408 / 408，客户零重叠（代码里会 assert）。
2. 符号 log1p + 标准化、SMOTE、超参搜索、KMeans 全部只在训练集（或训练折）内 fit。
3. 超参在训练集 5 折 CV 筛一次后固定；验证集选配置；测试集只用一次。
4. 每个测试结果给 bootstrap 95% 置信区间；增量用 McNemar 检验；置换检验给出随机水平。

## 本数据的两个坑

- **F1 不能直接比**：正例率 0.71，全判正类的 F1 已有 0.83。所以配置选择用 AUC，F1 只作参考，
  表里永远附一条 `trivial_all_positive` 基线。报告里必须解释这一点，否则会被问"为什么 F1 低于全判正类"。
- **重尾**：Monetary / 金额 / 价格类特征是长尾，管线里先做符号 log1p 再标准化；树模型不受影响。

## 产出（`outputs/`）

`audit_summary.csv`、`cluster_assignments_rfm.csv`、`cluster_assignments_behav.csv`、
`cv_matrix.csv`、`val_matrix.csv`、`test_results.csv`、`feature_importance_rf.csv`、
`B_results_tables.md`（可直接改成报告表格）、`figures/*.png`。
