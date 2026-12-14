# %% [markdown]
# # 03 · 实验矩阵：特征集 × 模型 × 不平衡处理
#
# 主实验，回答三个问题：
#
# 1. 20 个行为特征相对 RFM 有没有增量（Q1）；
# 2. 聚类派生特征（簇标签 / 质心距离）有没有增量，在 RFM 空间还是行为空间（Q2）；
# 3. 模型复杂度（LR → RF → MLP）与不平衡处理值不值得（Q3）。
#
# **协议**：scaler / SMOTE / 超参 / KMeans 只在训练集内 fit；验证集选自配置；测试集只用一次。
#
# **本数据的特殊处理（重要）**：正例率约 0.71，全部判为正类的 F1 就有 0.83，
# F1 在这个数据上无法区分模型优劣。因此**配置选择用 AUC**，F1 只作为业务阈值下的报告指标，
# 并且表里永远附一条"全判正类"的平凡基线做参照。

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

MODELS = os.environ.get("B_MODELS", "lr,rf,mlp").split(",")
MODELS = [m.strip() for m in MODELS if m.strip()]
IMBALANCES = ["none", "class_weight", "smote"]
PREP, SCALER = "log", "standard"

if "mlp" in MODELS:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[提示] 未安装 torch，MLP 自动跳过")
        MODELS = [m for m in MODELS if m != "mlp"]

splits = C.load_splits()
train, val, test = splits["train"], splits["val"], splits["test"]

# %% [markdown]
# ## 1. 合并聚类特征，组装特征集

# %%
def load_clusters():
    res = {}
    for space in ["rfm", "behav"]:
        p = OUT / f"cluster_assignments_{space}.csv"
        if not p.exists():
            print(f"[跳过] 未找到 {p.name}，先运行 02_recluster.py")
            continue
        df = pd.read_csv(p, encoding="utf-8-sig").drop(columns=["split", C.TARGET])
        df = df.rename(columns={c: f"{space}_cl_{c}" for c in df.columns if c != C.ID})
        res[space] = df
        print(f"载入 {space:5s} 聚类特征：{df.shape[1] - 1} 列")
    return res


clusters = load_clusters()

merged = {}
for name, df in splits.items():
    d = df.copy()
    for space, cdf in clusters.items():
        d = d.merge(cdf, on=C.ID, how="left", validate="one_to_one")
        if d[[c for c in cdf.columns if c != C.ID]].isna().any().any():
            raise ValueError(f"{name}: 合并聚类特征后存在缺失")
    merged[name] = d

FS = C.build_feature_sets(merged["train"], list(clusters))
print("\n特征集:")
for k, v in FS.items():
    print(f"  {k:22s} {len(v):3d} 维")

y_train = merged["train"][C.TARGET].astype(int)
y_val = merged["val"][C.TARGET].astype(int)
y_test = merged["test"][C.TARGET].astype(int)

# %% [markdown]
# ## 2. 超参筛选（只在训练集内，5 折 CV）

# %%
GRIDS = {
    "lr": [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "rf": [{"max_depth": 4}, {"max_depth": 8}, {"max_depth": None}],
    "mlp": [{}],
}

screening, best_params = [], {}
X_screen = merged["train"][FS["RFM+BEHAV"]]

for model in MODELS:
    for imb in IMBALANCES:
        cands = []
        for params in GRIDS[model]:
            folds = C.cv_evaluate(model, params, imb, X_screen, y_train, n_splits=5, n_repeats=1,
                                  prep=PREP, scaler=SCALER)
            s = C.summarise_cv(folds)
            cands.append({"model": model, "imbalance": imb, "params": str(params),
                          "params_dict": params, **s})
        best = max(cands, key=lambda r: r["AUC_mean"])
        best_params[(model, imb)] = best["params_dict"]
        screening.extend([{k: v for k, v in r.items() if k != "params_dict"} for r in cands])
        print(f"{model:4s} {imb:12s} → {best['params']:18s} "
              f"CV AUC={best['AUC_mean']:.4f}  F1={best['F1_mean']:.4f}")

pd.DataFrame(screening).to_csv(OUT / "hyperparam_screening.csv", index=False, float_format="%.4f")

# %% [markdown]
# ## 3. 主线：训练集重复交叉验证

# %%
cv_rows = []
for fs_name, feats in FS.items():
    X_fs = merged["train"][feats]
    for model in MODELS:
        for imb in IMBALANCES:
            n_rep = 1 if (model == "mlp" or FAST) else 2
            folds = C.cv_evaluate(model, best_params[(model, imb)], imb, X_fs, y_train,
                                  n_splits=5, n_repeats=n_rep, prep=PREP, scaler=SCALER)
            s = C.summarise_cv(folds)
            cv_rows.append({"feature_set": fs_name, "n_features": len(feats),
                            "model": model, "imbalance": imb, **s})
            print(f"  {fs_name:22s} {model:4s} {imb:12s} "
                  f"AUC={s['AUC_mean']:.4f}±{s['AUC_std']:.4f}  F1={s['F1_mean']:.4f}")

cv = pd.DataFrame(cv_rows)
cv.to_csv(OUT / "cv_matrix.csv", index=False, float_format="%.4f")

# %% [markdown]
# ## 4. 全训练集重训 → 验证集选配置（按 AUC）

# %%
val_rows, val_preds, fitted_full = [], {}, {}
for fs_name, feats in FS.items():
    for model in MODELS:
        for imb in IMBALANCES:
            pipe = C.build_pipeline(model, best_params[(model, imb)], imb,
                                    seed=C.SEED, prep=PREP, scaler=SCALER)
            pipe.fit(merged["train"][feats], y_train)
            p = pipe.predict_proba(merged["val"][feats])[:, 1]
            s = C.scores(y_val, p)
            key = (fs_name, model, imb)
            val_preds[key], fitted_full[key] = p, pipe
            val_rows.append({"feature_set": fs_name, "n_features": len(feats),
                             "model": model, "imbalance": imb, **s})

val_df = pd.DataFrame(val_rows)
val_df.to_csv(OUT / "val_matrix.csv", index=False, float_format="%.4f")
print(val_df.sort_values("AUC", ascending=False).head(10).round(4).to_string(index=False))

# 平凡基线：全部判为正类
base_rate_val = float(y_val.mean())
trivial_f1 = 2 * base_rate_val / (1 + base_rate_val)
print(f"\n平凡基线（全判正类）：Val F1 = {trivial_f1:.4f}，AUC = 0.5000")

winner = val_df.sort_values(["AUC", "F1"], ascending=False).iloc[0]
WKEY = (winner["feature_set"], winner["model"], winner["imbalance"])
f1_best = val_df.sort_values(["F1", "AUC"], ascending=False).iloc[0]
print(f"\n按 AUC 选定：{WKEY}  Val AUC={winner['AUC']:.4f}  F1={winner['F1']:.4f}")

# %% [markdown]
# ## 5. 测试集评估（一次性）+ 不确定性

# %%
def eval_key(key, threshold=0.5):
    proba = fitted_full[key].predict_proba(merged["test"][FS[key[0]]])[:, 1]
    s = C.scores(y_test, proba, threshold=threshold)
    lo_f1, hi_f1 = C.bootstrap_ci(y_test, proba, threshold=threshold, metric="F1")
    lo_auc, hi_auc = C.bootstrap_ci(y_test, proba, threshold=threshold, metric="AUC")
    rate = float((proba >= threshold).mean())
    val_s = C.scores(y_val, val_preds[key], threshold=threshold)
    return proba, s, (lo_f1, hi_f1), (lo_auc, hi_auc), rate, val_s


REF_KEYS = [("RFM", "lr", "none"), ("RFM", "lr", "class_weight"), ("RFM+BEHAV", "lr", "none")]
test_rows, proba_store = [], {}

for key, role in [(WKEY, "winner")] + [(k, "reference") for k in REF_KEYS if k != WKEY]:
    if key[0] not in FS or key not in fitted_full:
        continue
    proba, s, ci_f1, ci_auc, rate, val_s = eval_key(key)
    test_rows.append({"feature_set": key[0], "model": key[1], "imbalance": key[2],
                      "threshold": 0.5, "pred_pos_rate": rate,
                      "val_AUC": val_s["AUC"], "val_F1": val_s["F1"],
                      "F1": s["F1"], "F1_lo": ci_f1[0], "F1_hi": ci_f1[1],
                      "AUC": s["AUC"], "AUC_lo": ci_auc[0], "AUC_hi": ci_auc[1],
                      "Acc": s["Acc"], "Prec": s["Prec"], "Rec": s["Rec"],
                      "role": role})
    proba_store[key] = proba
    print(f"{key}  Val(AUC={val_s['AUC']:.3f}) → Test AUC={s['AUC']:.4f} "
          f"[{ci_auc[0]:.3f},{ci_auc[1]:.3f}]  F1={s['F1']:.4f}  判正率={rate:.3f}")

# F1 最高的配置也拿到测试集上，方便对比"按 F1 选"会选出什么
FKEY = (f1_best["feature_set"], f1_best["model"], f1_best["imbalance"])
if FKEY != WKEY and FKEY in fitted_full:
    proba, s, ci_f1, ci_auc, rate, val_s = eval_key(FKEY)
    test_rows.append({"feature_set": FKEY[0], "model": FKEY[1], "imbalance": FKEY[2],
                      "threshold": 0.5, "pred_pos_rate": rate,
                      "val_AUC": val_s["AUC"], "val_F1": val_s["F1"],
                      "F1": s["F1"], "F1_lo": ci_f1[0], "F1_hi": ci_f1[1],
                      "AUC": s["AUC"], "AUC_lo": ci_auc[0], "AUC_hi": ci_auc[1],
                      "Acc": s["Acc"], "Prec": s["Prec"], "Rec": s["Rec"],
                      "role": "f1_best"})
    proba_store[FKEY] = proba
    print(f"[按 F1 选] {FKEY}  Test AUC={s['AUC']:.3f}  F1={s['F1']:.4f}  判正率={rate:.3f}")

# winner 在验证集上选阈值，再原样用于测试集
thr, _ = C.best_threshold(y_val, val_preds[WKEY])
proba_w = proba_store[WKEY]
s_thr = C.scores(y_test, proba_w, threshold=thr)
lo_t, hi_t = C.bootstrap_ci(y_test, proba_w, threshold=thr, metric="F1")
test_rows.append({"feature_set": WKEY[0], "model": WKEY[1], "imbalance": WKEY[2],
                  "threshold": round(thr, 3), "pred_pos_rate": float((proba_w >= thr).mean()),
                  "val_AUC": winner["AUC"], "val_F1": winner["F1"],
                  "F1": s_thr["F1"], "F1_lo": lo_t, "F1_hi": hi_t,
                  "AUC": s_thr["AUC"], "AUC_lo": np.nan, "AUC_hi": np.nan,
                  "Acc": s_thr["Acc"], "Prec": s_thr["Prec"], "Rec": s_thr["Rec"],
                  "role": "winner_val_threshold"})
print(f"winner + val 阈值 {thr:.3f}: Test F1={s_thr['F1']:.4f} [{lo_t:.4f},{hi_t:.4f}]")

# 平凡基线（全判正类）
test_rows.append({"feature_set": "-", "model": "trivial", "imbalance": "-", "threshold": 0.5,
                  "pred_pos_rate": 1.0, "val_AUC": 0.5, "val_F1": trivial_f1,
                  "F1": 2 * float(y_test.mean()) / (1 + float(y_test.mean())),
                  "F1_lo": np.nan, "F1_hi": np.nan, "AUC": 0.5,
                  "AUC_lo": np.nan, "AUC_hi": np.nan,
                  "Acc": float(y_test.mean()), "Prec": float(y_test.mean()), "Rec": 1.0,
                  "role": "trivial_all_positive"})

# McNemar：winner vs RFM 逻辑回归基线
base_key = ("RFM", "lr", "none")
pred_w = (proba_store[WKEY] >= 0.5).astype(int)
pred_b = (proba_store[base_key] >= 0.5).astype(int)
mc = C.mcnemar(y_test, pred_w, pred_b)
print(f"McNemar(winner vs RFM-LR): n01={mc['n01']} n10={mc['n10']} p={mc['p_value']:.4f}")

test_df = pd.DataFrame(test_rows)
test_df["mcnemar_p_vs_rfm_lr"] = np.where(test_df["role"].str.startswith("winner"),
                                          mc["p_value"], np.nan)
test_df.to_csv(OUT / "test_results.csv", index=False, float_format="%.4f")
print("\n" + test_df.round(4).to_string(index=False))

# %% [markdown]
# ## 6. 可视化

# %%
# 6.1 验证集 AUC：按特征集分组
fig, ax = PLT.subplots(figsize=(10, 5))
models_lbl = {"lr": "LogReg", "rf": "RandomForest", "mlp": "MLP"}
x = np.arange(len(FS))
width = 0.8 / (len(MODELS) * len(IMBALANCES))
alpha = {"none": 0.35, "class_weight": 0.65, "smote": 0.95}
for mi, model in enumerate(MODELS):
    for ii, imb in enumerate(IMBALANCES):
        sub = val_df[(val_df["model"] == model) & (val_df["imbalance"] == imb)]
        sub = sub.set_index("feature_set").reindex(FS)
        off = (mi * len(IMBALANCES) + ii - (len(MODELS) * len(IMBALANCES) - 1) / 2) * width
        ax.bar(x + off, sub["AUC"], width=width, label=f"{models_lbl[model]} / {imb}",
               color=PLT.cm.viridis(alpha[imb]))
ax.axhline(0.5, color="grey", ls="--", lw=1, label="random (0.5)")
ax.set_xticks(x, [f.replace("RFM+BEHAV", "RFM+BEHAV\n(23d)") for f in FS], fontsize=8)
ax.set_ylabel("Validation AUC")
ax.set_title("Validation AUC across feature sets, models and imbalance handling")
ax.legend(fontsize=7, ncol=2)
fig.savefig(FIG / "val_auc_matrix.png")
PLT.close(fig)

# 6.2 热力图
pivot = val_df.pivot_table(index="feature_set", columns=["model", "imbalance"], values="AUC").reindex(FS)
fig, ax = PLT.subplots(figsize=(9, 4.5))
im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
ax.set_xticks(range(len(pivot.columns)), [f"{m}/{i}" for m, i in pivot.columns], rotation=45,
              ha="right", fontsize=8)
ax.set_yticks(range(len(pivot.index)), pivot.index, fontsize=9)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        v = pivot.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, shrink=0.7, label="Val AUC")
ax.set_title("Validation AUC heatmap")
fig.savefig(FIG / "val_auc_heatmap.png")
PLT.close(fig)

# 6.3 测试集：ROC + 混淆矩阵
from sklearn.metrics import confusion_matrix, roc_curve, auc

fig, ax = PLT.subplots(figsize=(5.2, 4.2))
for key, proba in proba_store.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, label=f"{key[0]}/{key[1]}/{key[2]} (AUC={auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC on test set")
ax.legend(fontsize=7)
fig.savefig(FIG / "roc_test.png")
PLT.close(fig)

cm = confusion_matrix(y_test, pred_w)
fig, ax = PLT.subplots(figsize=(4, 3.5))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12)
ax.set_xticks([0, 1], ["pred 0", "pred 1"])
ax.set_yticks([0, 1], ["true 0", "true 1"])
ax.set_title(f"Confusion matrix on test\n{WKEY}")
fig.savefig(FIG / "cm_winner_test.png")
PLT.close(fig)

# 6.4 特征重要性（RF，若在模型列表里）
if "rf" in MODELS:
    from sklearn.ensemble import RandomForestClassifier
    imp_model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                       class_weight="balanced", random_state=C.SEED, n_jobs=-1)
    imp_model.fit(merged["train"][FS["RFM+BEHAV"]], y_train)
    imp = pd.Series(imp_model.feature_importances_, index=FS["RFM+BEHAV"]).sort_values(ascending=False)
    imp.to_csv(OUT / "feature_importance_rf.csv", header=["importance"], float_format="%.4f")
    fig, ax = PLT.subplots(figsize=(7, 6))
    imp.head(18).sort_values().plot.barh(ax=ax, color="#4C72B0")
    ax.set_xlabel("Gini importance")
    ax.set_title("Random Forest feature importance (RFM+BEHAV)")
    fig.savefig(FIG / "feature_importance_rf.png")
    PLT.close(fig)
    print("\nTop 8 重要特征:")
    print(imp.head(8).round(4).to_string())

# %% [markdown]
# ## 7. 自动生成报告表格

# %%
lines = ["# 三阶段 · 实验结果（自动生成）\n",
         "协议：scaler/SMOTE/超参/KMeans 只在训练集内 fit；验证集选配置（按 AUC）；测试集只用一次。\n",
         f"选定配置：`{WKEY[0]}` / `{WKEY[1]}` / `{WKEY[2]}`，"
         f"验证集 AUC = {winner['AUC']:.4f}。\n",
         f"平凡基线（全判正类）验证集 F1 = {trivial_f1:.4f} —— F1 低于它说明模型不如'全说会复购'。\n",
         "\n## 验证集 Top 8（按 AUC）\n",
         C.md_table(val_df.sort_values("AUC", ascending=False).head(8)),
         "\n## 测试集结果\n",
         C.md_table(test_df[["feature_set", "model", "imbalance", "threshold", "pred_pos_rate",
                             "val_AUC", "F1", "F1_lo", "F1_hi", "AUC", "AUC_lo", "AUC_hi",
                             "Acc", "Prec", "Rec", "role"]]),
         f"\nMcNemar（winner vs RFM-LR，阈值 0.5）：n01={mc['n01']}，n10={mc['n10']}，p={mc['p_value']:.4f}\n",
         "\n## 特征集维度\n", "| 特征集 | 维度 |", "|---|---|"]
lines += [f"| {k} | {len(v)} |" for k, v in FS.items()]

auc_val_max = val_df["AUC"].max()
lines.append("\n## 判读\n")
lines.append(f"- 验证集 AUC 最高 {auc_val_max:.4f}，全判正类基线为 0.5000。")
if auc_val_max >= 0.70:
    lines.append("- 模型具备实际判别力（AUC ≥ 0.70）；重点看 `+CL_*` 与 `RFM+BEHAV` 之间是否有稳定增量。")
else:
    lines.append("- 判别力偏弱，需检查特征口径或标签定义，再讨论模型复杂度。")
lines.append("- F1 在本数据上受正例率支配（全判正类即可得高 F1），因此结论以 AUC 为主、F1 为业务阈值下的参考。")

md = "\n".join(lines)
(OUT / "B_results_tables.md").write_text(md, encoding="utf-8")
print("\n" + md)

# %% [markdown]
# ### 产出
# - `cv_matrix.csv`、`val_matrix.csv`、`test_results.csv`、`hyperparam_screening.csv`
# - `feature_importance_rf.csv`、`B_results_tables.md`
# - `figures/val_auc_matrix.png`、`val_auc_heatmap.png`、`roc_test.png`、`cm_winner_test.png`、
#   `feature_importance_rf.png`
#
# ### 给 C 的接口
# `B_results_tables.md` 可直接改写进报告；`cluster_assignments_*.csv` 是项目要求的那份聚类结果。
