import numpy as np
from sklearn.manifold import TSNE
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

iris = load_iris()
X = iris.data       # (150, 4)
y = iris.target
names = iris.target_names

# ── sklearn t-SNE ─────────────────────────────────────────────
tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
Y = tsne.fit_transform(X)

colors = ['#5470c6', '#91cc75', '#ee6666']
plt.figure(figsize=(8, 5))
for i, name in enumerate(names):
    mask = y == i
    plt.scatter(Y[mask, 0], Y[mask, 1], c=colors[i], label=name, s=25)
plt.title('t-SNE: Iris 4D → 2D  (perplexity=30)')
plt.legend()
plt.tight_layout()
plt.savefig('tsne_iris.png', dpi=180, bbox_inches='tight')
plt.show()

# ── 对比 PCA ─────────────────────────────────────────────────
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
Z = pca.fit_transform(X)
print(f'PCA explained variance ratio: {pca.explained_variance_ratio_.sum():.1%}')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
for i, name in enumerate(names):
    mask = y == i
    ax1.scatter(Z[mask, 0], Z[mask, 1], c=colors[i], label=name, s=25)
    ax2.scatter(Y[mask, 0], Y[mask, 1], c=colors[i], label=name, s=25)
ax1.set_title('PCA (Linear)')
ax2.set_title('t-SNE (Nonlinear)')
for ax in (ax1, ax2):
    ax.legend()
plt.tight_layout()
fig.savefig('pca_vs_tsne.png', dpi=180, bbox_inches='tight')
plt.show()

# ── 手写 t-SNE（简化版，无 perplexity 二分搜索）─────────────────
def compute_p(X, sigma=1.0):
    n = len(X)
    dists = np.sum((X[:, None] - X[None, :]) ** 2, axis=-1)
    P = np.exp(-dists / (2 * sigma ** 2))
    np.fill_diagonal(P, 0)
    P /= P.sum(axis=1, keepdims=True) + 1e-12
    return (P + P.T) / (2 * n)

def tsne_hand(X, steps=500, lr=200, perp=30):
    n = len(X)
    # 简化：用固定 sigma
    sigma = np.sqrt(np.median(np.sum((X[:, None] - X[None, :]) ** 2, axis=-1)) / (2 * np.log(perp)))
    P = compute_p(X, sigma)
    rng = np.random.default_rng(42)
    Y = rng.standard_normal((n, 2)) * 0.01
    vel = np.zeros_like(Y)
    for s in range(steps):
        dists = np.sum((Y[:, None] - Y[None, :]) ** 2, axis=-1)
        num = 1 / (1 + dists)
        np.fill_diagonal(num, 0)
        Q = num / (num.sum() + 1e-12)
        Q = np.maximum(Q, 1e-12)
        PQ = (P - Q)[:, :, None]
        diff = (Y[:, None] - Y[None, :])
        w = (4 * PQ / (1 + dists[:, :, None])) * diff
        grad = w.sum(axis=1)
        vel = 0.8 * vel - lr * grad
        Y += vel
    return Y

Y_hand = tsne_hand(X)
plt.figure(figsize=(6, 5))
for i, name in enumerate(names):
    mask = y == i
    plt.scatter(Y_hand[mask, 0], Y_hand[mask, 1], c=colors[i], label=name, s=25)
plt.title('Handwritten t-SNE')
plt.legend()
plt.tight_layout()
plt.savefig('handwritten_tsne.png', dpi=180, bbox_inches='tight')
plt.show()
