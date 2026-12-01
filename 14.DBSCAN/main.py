import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles, make_blobs
from sklearn.cluster import DBSCAN
from sklearn.cluster import KMeans

# ── Datasets ───────────────────────────────────────────────────
datasets = {
    'moons':   make_moons(n_samples=200, noise=0.08, random_state=42),
    'circles': make_circles(n_samples=200, noise=0.06, factor=0.4, random_state=42),
    'blobs':   make_blobs(n_samples=200, centers=3, cluster_std=0.5, random_state=42),
}

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
fig.suptitle('KMeans vs DBSCAN — Three Datasets', fontsize=13)

COLORS = ['#5470c6', '#91cc75', '#fac858', '#ee6666', '#73c0de']

for col, (name, (X, y)) in enumerate(datasets.items()):
    # KMeans
    km = KMeans(n_clusters=len(set(y)), random_state=42, n_init=10)
    km_labels = km.fit_predict(X)
    ax = axes[0, col]
    for cid in set(km_labels):
        ax.scatter(X[km_labels == cid, 0], X[km_labels == cid, 1],
                   c=COLORS[cid], s=15, label=f'Cluster {cid+1}')
    ax.set_title(f'KMeans — {name}')
    ax.set_xticks([]); ax.set_yticks([])

    # DBSCAN
    eps_map   = {'moons': 0.2, 'circles': 0.15, 'blobs': 0.6}
    minpt_map = {'moons': 5,   'circles': 5,     'blobs': 5}
    db = DBSCAN(eps=eps_map[name], min_samples=minpt_map[name])
    db_labels = db.fit_predict(X)
    ax = axes[1, col]
    for cid in set(db_labels):
        c = '#aaa' if cid == -1 else COLORS[cid % len(COLORS)]
        lbl = 'Noise' if cid == -1 else f'Cluster {cid+1}'
        ax.scatter(X[db_labels == cid, 0], X[db_labels == cid, 1],
                   c=c, s=15, label=lbl)
    n_clusters = len(set(db_labels) - {-1})
    n_noise    = (db_labels == -1).sum()
    ax.set_title(f'DBSCAN — {name}\n({n_clusters} clusters, {n_noise} noise points)')
    ax.set_xticks([]); ax.set_yticks([])

plt.tight_layout()
fig.savefig('kmeans_vs_dbscan.png', dpi=180, bbox_inches='tight')
plt.show()

# ── Hand-written DBSCAN ────────────────────────────────────────
def dbscan_hand(X, eps, min_samples):
    n = len(X)
    labels = np.full(n, -1)
    dists  = np.sqrt(((X[:, None] - X[None, :]) ** 2).sum(axis=-1))
    nbrs   = [np.where((dists[i] <= eps) & (dists[i] > 0))[0] for i in range(n)]

    cid = 0
    for i in range(n):
        if labels[i] != -1:
            continue
        if len(nbrs[i]) < min_samples:
            labels[i] = -2  # Temporarily mark as noise
            continue
        labels[i] = cid
        queue = list(nbrs[i])
        while queue:
            j = queue.pop()
            if labels[j] == -2:
                labels[j] = cid
            if labels[j] != -1:
                continue
            labels[j] = cid
            if len(nbrs[j]) >= min_samples:
                queue.extend(nbrs[j])
        cid += 1

    labels[labels == -2] = -1
    return labels

X, _ = make_moons(n_samples=200, noise=0.08, random_state=42)
hand_labels = dbscan_hand(X, eps=0.2, min_samples=5)
n_clusters = len(set(hand_labels) - {-1})
print(f'Hand-written DBSCAN moons: {n_clusters} clusters, {(hand_labels==-1).sum()} noise points')

hand_fig, hand_ax = plt.subplots(figsize=(7, 5))
for cid in set(hand_labels):
    if cid == -1:
        color, label = '#aaa', 'Noise'
    else:
        color, label = COLORS[cid % len(COLORS)], f'Cluster {cid+1}'
    hand_ax.scatter(X[hand_labels == cid, 0], X[hand_labels == cid, 1],
                    c=color, s=20, label=label)
hand_ax.set_title(
    f'Hand-written DBSCAN — Moons\n'
    f'({n_clusters} clusters, {(hand_labels == -1).sum()} noise points)'
)
hand_ax.set_xticks([])
hand_ax.set_yticks([])
hand_ax.legend(loc='best', frameon=True)
hand_fig.tight_layout()
hand_fig.savefig('hand_written_dbscan.png', dpi=180, bbox_inches='tight')
plt.show()
