# %% [markdown]
# # 01 · 数据审计与信号检查
#
# 换数据之后第一件事不是建模，而是确认三件事：
#
# 1. 划分是否干净（客户零重叠、无缺失、标签口径一致）；
# 2. 特征里到底有没有信号（单变量 AUC / 相关系数）；
# 3. RFM 和 20 个行为特征分别能到什么水平，加入新特征是否有增量。
#
# 这一步的结论决定后面 02、03 值不值得做，也决定报告的主线。

# %%
import os
import numpy as np
import pandas as pd

import common as C

FAST = os.environ.get("FAST", "0") == "1"
PLT = C.setup_matplotlib()
OUT = C.output_dir()
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

splits = C.load_splits()
train, val, test = splits["train"], splits["val"], splits["test"]

FEATS = C.RFM + C.BEHAV
X, y = train[FEATS].copy(), train[C.TARGET].astype(int)

print(f"\n训练集 {X.shape[0]} 行 × {X.shape[1]} 特征，正例率 {y.mean():.4f}")
print(f"三份数据合计客户 {sum(len(v) for v in splits.values())} 人")

# %% [markdown]
# ## 1. 标签与划分口径

# %%
stats = pd.DataFrame([{
    "split": n,
    "rows": len(df),
    "positives": int(df[C.TARGET].sum()),
    "pos_rate": df[C.TARGET].mean(),
    "id_min": int(df[C.ID].min()),
    "id_max": int(df[C.ID].max()),
} for n, df in splits.items()])
print(stats.to_string(index=False))
stats.to_csv(OUT / "split_stats.csv", index=False, float_format="%.4f")

# 标签口径核对：A 的定义应是「预测窗（2011-06-01 之后）内是否再次下单」
print("\n标签分布（训练集）:")
print(train[C.TARGET].value_counts().rename(index={0: "未复购", 1: "复购"}).to_string())

# %% [markdown]
# ## 2. 单变量信号：每个特征单独能预测到什么程度
#
# AUC 与点二列相关系数一起看，避免只依赖一个指标。

# %%
from sklearn.metrics import roc_auc_score
from scipy.stats import pointbiserialr, mannwhitneyu
from sklearn.feature_selection import mutual_info_classif

mi = mutual_info_classif(X, y, random_state=C.SEED)
rows = []
for col, m in zip(X.columns, mi):
    x = X[col].astype(float)
    auc = float(roc_auc_score(y, x)) if x.nunique() > 1 else 0.5
    r, _ = pointbiserialr(y, x) if x.nunique() > 1 else (0.0, 1.0)
    p_mw = float(mannwhitneyu(x[y == 1], x[y == 0]).pvalue) if x.nunique() > 1 else 1.0
    rows.append({
        "feature": col,
        "AUC_raw": auc,
        "AUC_strength": max(auc, 1 - auc),
        "direction": "+" if auc >= 0.5 else "-",
        "r_label": float(r),
        "MI": float(m),
        "mean_pos": float(x[y == 1].mean()),
        "mean_neg": float(x[y == 0].mean()),
        "MWU_p": p_mw,
    })

uni = pd.DataFrame(rows).sort_values("AUC_strength", ascending=False)
uni.to_csv(OUT / "univariate_signal.csv", index=False, float_format="%.4f")
print(uni.head(14).to_string(index=False))
print(f"\n最强单特征: {uni.iloc[0]['feature']}（AUC={uni.iloc[0]['AUC_raw']:.4f}）")

fig, ax = PLT.subplots(figsize=(7.5, 6))
order = uni.sort_values("AUC_raw")
colors = ["#4C72B0" if v >= 0.5 else "#C44E52" for v in order["AUC_raw"]]
ax.barh(order["feature"], order["AUC_raw"], color=colors)
ax.axvline(0.5, color="grey", ls="--", lw=1)
ax.set_xlim(min(0.4, order["AUC_raw"].min() - 0.02), max(0.8, order["AUC_raw"].max() + 0.02))
ax.set_xlabel("Univariate AUC")
ax.set_title("Signal of each feature against the repurchase label (train)")
fig.savefig(FIG / "univariate_auc.png")
PLT.close(fig)

# %% [markdown]
# ## 3. 联合信号：RFM vs RFM+20 特征
#
# 同一套 5 折 CV、同一套预处理，只改特征集，看增量是否真实存在。

# %%
cv_rfm = C.cv_evaluate("lr", {"C": 1.0}, "class_weight", train[C.RFM], y, n_splits=5, n_repeats=2)
cv_all = C.cv_evaluate("lr", {"C": 1.0}, "class_weight", train[FEATS], y, n_splits=5, n_repeats=2)

for name, fold in [("RFM", cv_rfm), ("RFM+BEHAV", cv_all)]:
    s = C.summarise_cv(fold)
    print(f"{name:10s} CV AUC={s['AUC_mean']:.4f}±{s['AUC_std']:.4f}  F1={s['F1_mean']:.4f}±{s['F1_std']:.4f}")

delta_auc = cv_all["AUC"].mean() - cv_rfm["AUC"].mean()
print(f"\n加入 20 个行为特征后 AUC 变化: {delta_auc:+.4f}（逐折配对比较见下）")
paired = pd.DataFrame({"rfm": cv_rfm["AUC"].values, "all": cv_all["AUC"].values})
print(paired.assign(diff=paired["all"] - paired["rfm"]).to_string(index=False))

# %% [markdown]
# ## 4. 置换检验：确认「有信号」不是调参调出来的
#
# 打乱标签重跑同样的 CV，随机水平应当围绕 0.5；实测若明显高于随机，才说明信号真实存在。

# %%
n_perm = 30 if FAST else 100
rng = np.random.default_rng(C.SEED)
null_rows = []
for i in range(n_perm):
    y_perm = pd.Series(rng.permutation(y.values), index=y.index)
    s = C.cv_evaluate("lr", {"C": 1.0}, "class_weight", train[FEATS], y_perm,
                      n_splits=5, n_repeats=1, seed=C.SEED + i)
    null_rows.append({"perm": i, "AUC": s["AUC"].mean(), "F1": s["F1"].mean()})

null = pd.DataFrame(null_rows)
null.to_csv(OUT / "permutation_null.csv", index=False, float_format="%.4f")
obs_auc = cv_all["AUC"].mean()
p_auc = (1 + int((null["AUC"] >= obs_auc).sum())) / (1 + n_perm)
print(f"置换检验（{n_perm} 次）：随机 AUC 均值={null['AUC'].mean():.4f}，"
      f"95% 分位={null['AUC'].quantile(0.95):.4f}")
print(f"实测 AUC={obs_auc:.4f} → p = {p_auc:.4f}")

fig, ax = PLT.subplots(figsize=(7, 4))
ax.hist(null["AUC"], bins=25, color="#B0B0B0", edgecolor="white")
ax.axvline(obs_auc, color="#C44E52", lw=2, label=f"observed = {obs_auc:.3f}")
ax.set_xlabel("CV AUC under shuffled labels")
ax.set_ylabel("count")
ax.set_title(f"Permutation test (n={n_perm}, p={p_auc:.3f})")
ax.legend()
fig.savefig(FIG / "permutation_auc.png")
PLT.close(fig)

# %% [markdown]
# ## 5. 共线性：20 个新特征里有多少是重复信息

# %%
corr = train[FEATS].corr(method="spearman")
corr.to_csv(OUT / "feature_corr_spearman.csv", float_format="%.3f")

pairs = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
         .stack().rename("rho").reset_index())
pairs["abs"] = pairs["rho"].abs()
strong = pairs[pairs["abs"] >= 0.8].sort_values("abs", ascending=False)
strong.to_csv(OUT / "high_corr_pairs.csv", index=False, float_format="%.3f")
print(f"|ρ| ≥ 0.8 的特征对：{len(strong)}")
print(strong.head(12).to_string(index=False) if len(strong) else "  无")

fig, ax = PLT.subplots(figsize=(10, 9))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Spearman correlation among features (train)")
fig.savefig(FIG / "feature_corr.png")
PLT.close(fig)

# %% [markdown]
# ## 6. 审计结论

# %%
summary = {
    "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
    "pos_rate_train": round(float(y.mean()), 4),
    "cv_auc_rfm": round(float(cv_rfm["AUC"].mean()), 4),
    "cv_auc_full": round(float(obs_auc), 4),
    "delta_auc": round(float(delta_auc), 4),
    "perm_p_auc": round(float(p_auc), 4),
    "best_single_feature": uni.iloc[0]["feature"],
    "best_single_auc": round(float(uni.iloc[0]["AUC_raw"]), 4),
    "n_strong_corr_pairs": len(strong),
}
pd.Series(summary).to_csv(OUT / "audit_summary.csv", header=["value"])
print(pd.Series(summary).to_string())

if p_auc < 0.01 and obs_auc > 0.6:
    print("\n判定：特征存在真实信号（AUC 明显高于置换分布），可以进入聚类与模型对比。")
else:
    print("\n判定：信号不足或与随机不可区分，先核查标签口径与特征构造，再决定是否建模。")

# %% [markdown]
# ### 产出
# - `split_stats.csv`、`univariate_signal.csv`、`permutation_null.csv`、`audit_summary.csv`
# - `high_corr_pairs.csv`、`feature_corr_spearman.csv`
# - `figures/univariate_auc.png`、`permutation_auc.png`、`feature_corr.png`
