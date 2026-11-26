# t-SNE: Preserving Local Structure for 2D Visualization

**t-distributed Stochastic Neighbor Embedding (t-SNE)** is a nonlinear dimensionality-reduction technique for visualizing high-dimensional data. It converts distances in the original feature space into probabilities and searches for two- or three-dimensional coordinates whose neighborhood probabilities are as similar as possible.

The central intuition is:

> t-SNE keeps nearby observations together, so local clusters and patterns become easier to see in a low-dimensional plot.

This project uses the Iris dataset, compares t-SNE with PCA, and includes a simplified implementation of t-SNE. The executable example is in [`main.py`](./main.py).

## The Iris example

The dataset contains 150 flowers described by four features:

- Sepal length
- Sepal width
- Petal length
- Petal width

Each flower belongs to one of three species:

- Setosa
- Versicolor
- Virginica

The implementation loads the data from scikit-learn:

```python
iris = load_iris()
X = iris.data
y = iris.target
names = iris.target_names
```

Here, `X` has shape `(150, 4)` and `y` contains the integer species label for every row.

## Scikit-learn t-SNE

The implementation creates a two-dimensional t-SNE embedding with perplexity 30:

```python
tsne = TSNE(
    n_components=2,
    perplexity=30,
    random_state=42,
    max_iter=1000,
)
Y = tsne.fit_transform(X)
```

The result `Y` has shape `(150, 2)`. Each row is the 2D coordinate assigned to one flower.

![Scikit-learn t-SNE projection of the Iris dataset](./tsne_iris.png)

The figure uses species labels as colors. Visually separate groups in this plot suggest that nearby observations in the original four-dimensional space have remained nearby in the 2D embedding.

## Perplexity

Perplexity controls the effective number of nearby observations considered for each point. It is not a cluster count and has no universally correct value.

The project uses:

```text
perplexity = 30
```

With 150 observations, 30 means that each point is influenced primarily by a neighborhood of that scale. Lower perplexity emphasizes very local relationships; higher perplexity considers a broader neighborhood.

Different perplexity values can change cluster spacing and shape. t-SNE is therefore primarily useful for exploration rather than preserving exact global geometry.

## PCA comparison

PCA provides a linear comparison for the nonlinear t-SNE result:

```python
pca = PCA(n_components=2)
Z = pca.fit_transform(X)
```

The script reports the first two PCA components' combined explained-variance ratio. In a representative run, it is approximately:

```text
97.8%
```

![PCA and t-SNE projections side by side](./pca_vs_tsne.png)

PCA finds orthogonal directions that maximize variance in the original feature space. t-SNE instead optimizes a neighborhood-based probability distribution. PCA is deterministic for a fixed implementation and preserves linear global structure; t-SNE is better suited to revealing nonlinear local neighborhoods, but cluster distances and overall layout should not be interpreted as exact quantitative geometry.

## How t-SNE defines neighborhoods

For every pair of observations \(i\) and \(j\), t-SNE calculates a high-dimensional conditional probability:

\[
p_{j|i} =
\frac{
\exp\left(-d_{ij}^{2}/(2\sigma_i^{2})\right)
}{
\sum_{k \ne i}
\exp\left(-d_{ik}^{2}/(2\sigma_i^{2})\right)
}
\]

where \(d_{ij}\) is a distance in the original space. The bandwidth \(\sigma_i\) is chosen separately for each point according to the desired perplexity.

The script's simplified implementation uses a fixed shared sigma and defines symmetric probabilities as:

\[
P = \frac{P + P^T}{2n}
\]

This is a simplification. A full t-SNE implementation performs a binary search for a suitable \(\sigma_i\) for every point so that its neighborhood has the requested perplexity.

## Similarity in low dimensions

The low-dimensional embedding uses a Student t-distribution:

\[
q_{ij} =
\frac{(1 + \|y_i-y_j\|^2)^{-1}}
{\sum_{k \ne l}(1 + \|y_k-y_l\|^2)^{-1}}
\]

The heavy-tailed t-distribution is important because it prevents points from collapsing too strongly around a central cluster. It also reduces the crowding problem, where many high-dimensional neighbors cannot be represented accurately in a small 2D area.

## The optimization

t-SNE minimizes the Kullback-Leibler divergence between the high-dimensional probability matrix \(P\) and the low-dimensional probability matrix \(Q\):

\[
KL(P||Q)=\sum_i\sum_j p_{ij}\log\frac{p_{ij}}{q_{ij}}
\]

The simplified gradient moves each embedded point to reduce this divergence. Points that are close in the original space pull toward one another, while points that should not be neighbors produce a separate repulsive effect.

```mermaid
flowchart TD
    A["Load 4D Iris observations"] --> B["Standardize neighborhood distances"]
    B --> C["Convert high-dimensional distances to P probabilities"]
    C --> D["Initialize 2D points randomly"]
    D --> E["Convert 2D distances to Q probabilities"]
    E --> F["Compute P minus Q interaction"]
    F --> G["Update coordinates with momentum"]
    G --> H{"Maximum iterations reached?"}
    H -- "No" --> E
    H -- "Yes" --> I["Return 2D embedding"]
```

## Handwritten implementation

The file also provides a simplified t-SNE implementation:

```python
Y_hand = tsne_hand(X)
```

It calculates pairwise squared distances, creates a fixed-sigma neighborhood matrix, initializes 2D points near the origin, and iteratively updates them using momentum.

![Simplified handwritten t-SNE implementation](./handwritten_tsne.png)

The implementation is educational. It omits:

- Perplexity-based binary search for per-point sigma values
- Perplexity-calibrated row probabilities
- Early exaggeration
- The exact scikit-learn optimization strategy
- Advanced numerical stabilization and learning-rate scheduling

The output is reproducible because the handwritten implementation uses NumPy's seeded `default_rng(42)`.

## Interpreting t-SNE plots

Useful observations include:

- **Nearby points:** likely share similar features.
- **Separated clusters:** may represent distinct groups in the input data.
- **Cluster density:** not directly comparable across a t-SNE plot.
- **Axis values:** arbitrary; t-SNE coordinates have no fixed units or directions.
- **Distance between clusters:** should not be interpreted as an exact measure of dissimilarity.
- **Random initialization:** can affect the final layout, although scikit-learn's `random_state` makes this example reproducible.

Testing several perplexities and random seeds is safer than interpreting one t-SNE result as a definitive structure in the data.

## Summary

This project demonstrates two uses of dimensionality reduction:

1. PCA provides a linear, variance-based projection.
2. t-SNE provides a nonlinear, neighborhood-based projection.

For the Iris dataset, both methods expose structure across three species, while t-SNE is designed specifically to make local group relationships visually prominent.