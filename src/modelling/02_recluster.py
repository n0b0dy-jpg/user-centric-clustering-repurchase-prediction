# %% [markdown]
# # 02 · 聚类：RFM 空间 + 行为空间
#
# 项目的第一个任务是无监督客户分群，第二个任务是检验「聚类派生特征是否能提升复购预测」。
# 这一步负责把聚类做出来，并回答一个前置问题：**分出来的簇和复购标签到底有没有关系？**
#
# 协议：Scaler 与 KMeans 只在训练集上 fit，再 transform 验证/测试集。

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
train = splits["train"]

SPACES = {"rfm": C.RFM, "behav": C.BEHAV, "rfm+behav": C.RFM + C.BEHAV}
K_GRID = range(2, 9)

# %% [markdown]
# ## 1. 选 k（每个空间内部选，不跨空间比较）
#
# 两条约束必须同时满足，否则 KMeans 会给出"假的高轮廓系数"：
#
# - **先做符号 log1p 再标准化**：Monetary / 数量类特征是长尾，一个年消费 7 万的鲸鱼客户
#   会独占一个簇，k=2 时轮廓系数能虚高到 0.95，但那个簇只有 1 个人；
# - **每个簇至少 15 人且占 3%**：低于这个规模的解不纳入候选。

# %%
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sil_rows, fitted = [], {}
MIN_SHARE, MIN_COUNT = 0.03, 15   # 任一群落少于 15 人或 3% 就不接受这个 k

for space, feats in SPACES.items():
    prep = C.SignedLog1p()                       # 金额类长尾先取 log，否则一个鲸鱼客户会独占一簇
    scaler = StandardScaler()
    Xs = scaler.fit_transform(prep.fit_transform(train[feats]))
    best = {"sil": -1.0, "k": None}
    for k in K_GRID:
        km = KMeans(n_clusters=k, n_init=20, random_state=C.SEED).fit(Xs)
        sizes = np.bincount(km.labels_, minlength=k)
        min_size = int(sizes.min())
        valid = min_size >= max(MIN_COUNT, int(MIN_SHARE * len(Xs)))
        sil = float(silhouette_score(Xs, km.labels_, sample_size=min(1500, len(Xs)),
                                     random_state=C.SEED)) if valid else np.nan
        sil_rows.append({"space": space, "k": k, "silhouette": sil,
                         "min_cluster": min_size, "valid": valid})
        if valid and sil > best["sil"]:
            best = {"sil": sil, "k": k}
    if best["k"] is None:
        best = {"sil": float("nan"), "k": 3}
        print(f"{space}: 所有 k 都出现极小球，退回 k=3（检查长尾或调小 MIN_SHARE）")
    fitted[space] = {"prep": prep, "scaler": scaler, "X": Xs, **best}
    sizes = np.bincount(KMeans(n_clusters=best["k"], n_init=20, random_state=C.SEED)
                        .fit(Xs).labels_, minlength=best["k"])
    print(f"{space:10s} 最佳 k={best['k']}  轮廓系数={best['sil']:.4f}  簇大小={sizes.tolist()}")

sil = pd.DataFrame(sil_rows)
sil.to_csv(OUT / "silhouette_by_space.csv", index=False, float_format="%.4f")

fig, ax = PLT.subplots(figsize=(7, 4))
for space, g in sil.groupby("space"):
    ax.plot(g["k"], g["silhouette"], marker="o", label=space)
ax.set_xlabel("k")
ax.set_ylabel("Silhouette (train)")
ax.set_title("Cluster quality by feature space\n(silhouette is dimension-dependent — compare within a space only)")
ax.legend()
fig.savefig(FIG / "silhouette_by_space.png")
PLT.close(fig)

# %% [markdown]
# ## 2. 拟合最终聚类并回填三个划分

# %%
def assign(space: str, feats: list[str]) -> pd.DataFrame:
    info = fitted[space]
    km = KMeans(n_clusters=info["k"], n_init=50, random_state=C.SEED).fit(info["X"])
    info["km"] = km
    frames = []
    for name in C.SPLITS:
        df = splits[name]
        Xs = info["scaler"].transform(info["prep"].transform(df[feats]))
        labels = km.predict(Xs)
        dists = km.transform(Xs)
        part = pd.DataFrame({C.ID: df[C.ID].values, "split": name,
                             "cluster_label": labels, C.TARGET: df[C.TARGET].values})
        for j in range(info["k"]):
            part[f"cluster_onehot_{j}"] = (labels == j).astype(int)
            part[f"dist_{j}"] = dists[:, j]
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


assignments = {}
for space in ["rfm", "behav"]:
    assignments[space] = assign(space, SPACES[space])
    path = OUT / f"cluster_assignments_{space}.csv"
    assignments[space].to_csv(path, index=False, float_format="%.4f")
    print(f"{space:6s} k={fitted[space]['k']} → {path.name}（{len(assignments[space])} 位客户）")

# %% [markdown]
# ## 3. 簇和复购有没有关系（卡方 + 复购率极差）

# %%
from scipy.stats import chi2_contingency

def profile(space: str) -> pd.DataFrame:
    cl = assignments[space].drop(columns=["split", C.TARGET])
    df = train.merge(cl, on=C.ID, how="left")
    g = df.groupby("cluster_label")
    tab = pd.DataFrame({
        "clients": g.size(),
        "share": g.size() / len(df),
        "repurchase_rate": g[C.TARGET].mean(),
        "avg_recency": g["Recency"].mean(),
        "avg_frequency": g["Frequency"].mean(),
        "avg_monetary": g["Monetary"].mean(),
        "avg_order_value": g["AvgOrderValue"].mean(),
        "avg_unique_products": g["UniqueProducts"].mean(),
        "avg_days_between": g["AvgDaysBetweenOrders"].mean(),
    })
    ct = pd.crosstab(df["cluster_label"], df[C.TARGET])
    chi2, p, dof, _ = chi2_contingency(ct)
    tab.attrs["p"] = float(p)
    tab.attrs["range"] = float(tab["repurchase_rate"].max() - tab["repurchase_rate"].min())
    return tab


for space in ["rfm", "behav"]:
    tab = profile(space)
    tab.to_csv(OUT / f"cluster_profile_{space}.csv", float_format="%.3f")
    print(f"\n=== {space} 空间（k={fitted[space]['k']}）===")
    print(tab.round(3).to_string())
    print(f"  复购率极差 = {tab.attrs['range']:.4f} | 卡方 p = {tab.attrs['p']:.4f}")

# 两种空间的划分是否一致（ARI）：一致说明行为特征没有提供新的分群信息
from sklearn.metrics import adjusted_rand_score

m = assignments["rfm"][[C.ID, "cluster_label"]].merge(
    assignments["behav"][[C.ID, "cluster_label"]], on=C.ID, suffixes=("_rfm", "_behav"))
ari = adjusted_rand_score(m["cluster_label_rfm"], m["cluster_label_behav"])
print(f"\nRFM 聚类与行为聚类的调整兰德指数 ARI = {ari:.4f}（1 完全一致，0 随机）")
pd.Series({"ari_rfm_vs_behav": ari}).to_csv(OUT / "cluster_agreement.csv")

# %% [markdown]
# ## 4. 可视化：行为空间聚类的二维投影

# %%
from sklearn.decomposition import PCA

info = fitted["behav"]
pca = PCA(n_components=2, random_state=C.SEED).fit(info["X"])
Z = pca.transform(info["X"])
labels = info["km"].labels_

fig, ax = PLT.subplots(figsize=(6, 5))
sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=18, alpha=0.85)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
ax.set_title(f"Behavioural clusters (k={info['k']}) in PCA space")
fig.colorbar(sc, ax=ax, ticks=range(info["k"]), shrink=0.8)
fig.savefig(FIG / "clusters_pca2d.png")
PLT.close(fig)

# %% [markdown]
# ### 产出
# - `cluster_assignments_rfm.csv` / `cluster_assignments_behav.csv`
#   （`CustomerID, split, cluster_label, cluster_onehot_*, dist_*, Repurchase_Label`）
# - `silhouette_by_space.csv`、`cluster_profile_*.csv`、`cluster_agreement.csv`
# - `figures/silhouette_by_space.png`、`clusters_pca2d.png`
#
# 这两个 assignments 文件就是二阶段缺的那份「cluster_assignments」，03 直接读它们。
