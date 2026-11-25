# Principal Component Analysis: Finding the Main Direction of Variation

**Principal Component Analysis (PCA)** is an unsupervised dimensionality-reduction technique. It finds directions that capture the largest amount of variation in the data and creates new coordinates along those directions.

The central intuition is:

> When features are correlated, a few carefully chosen directions can describe most of the information without keeping every original feature.

This project implements a plain-Python PCA example that reduces two features to one principal component. The implementation is in [`main.py`](./main.py).

## The example: five 2D points

The script starts with five two-dimensional observations:

```text
(8, 5)
(9, 6)
(7, 4)
(10, 5)
(6, 3)
```

Each point has two features:

- `x`
- `y`

The values increase together: larger x-values tend to have larger y-values. PCA uses that correlation to find a new axis that follows the main direction of the data.

A representative run returns:

```text
PC1: (0.8280672304692729, 0.5606288093051838)
Variance explained: 92.5%
Projected values: ['0.22', '1.61', '-1.16', '1.88', '-2.55']
```

The first principal component therefore explains about 92.5% of the variance in this dataset.

## Why PCA is useful

PCA can help with:

- **Dimensionality reduction:** represent high-dimensional data with fewer features.
- **Visualization:** project many features into 2D or 3D.
- **Noise reduction:** discard components that explain little variance.
- **Feature compression:** store or process a smaller set of derived coordinates.
- **Removing correlated structure:** principal components are uncorrelated with each other.

PCA is not a classification method. It does not use class labels while finding the components.

## Centering the data

PCA begins by subtracting the mean of each feature:

```text
centered_x = x - mean(x)
centered_y = y - mean(y)
```

Centering moves the dataset to the origin but does not change its shape or relative variation.

For this data:

```text
mean_x = 8
mean_y = 4.6
```

The first point `(8, 5)` becomes `(0, 0.4)` after centering.

The implementation calculates these values with:

```python
mean_x = mean(xs)
mean_y = mean(ys)
centered = [
    (p[0] - mean_x, p[1] - mean_y)
    for p in data
]
```

Centering is important because principal components describe variation around the feature means.

## The covariance matrix

PCA uses covariance to measure how features vary together. The covariance matrix for 2D data is:

```text
covariance matrix =
[
    cov(x, x)  cov(x, y)
    cov(y, x)  cov(y, y)
]
```

The diagonal values are variances:

```text
cov(x, x) = variance(x)
cov(y, y) = variance(y)
```

The off-diagonal value is:

```text
cov(x, y) = sum((xᵢ - mean(x)) × (yᵢ - mean(y))) / n
```

The implementation divides by `n`, so it calculates population covariance and variance. A sample covariance implementation would usually divide by `n - 1`.

## Finding the principal component

A principal component is a unit vector that points along a direction of maximum variance.

For a covariance matrix \(C\), principal directions are eigenvectors of \(C\). Their eigenvalues describe how much variance occurs along each direction.

For a 2 × 2 covariance matrix:

```text
C = [[cov_xx, cov_xy],
     [cov_xy, cov_yy]]
```

the larger eigenvalue is:

```text
lambda1 =
(
    cov_xx + cov_yy
    + sqrt((cov_xx + cov_yy)² - 4 × det(C))
) / 2
```

where:

```text
trace = cov_xx + cov_yy
det = cov_xx × cov_yy - cov_xy²
```

The code computes these values directly with the quadratic eigenvalue formula.

After selecting the eigenvalue, it obtains a corresponding eigenvector and normalizes it to unit length:

```text
pc1 = (pc1_x, pc1_y)
length = sqrt(pc1_x² + pc1_y²)
pc1 = (pc1_x / length, pc1_y / length)
```

The returned first principal component is:

```text
(0.8281, 0.5606)
```

This unit vector has positive x and y components, so it follows the upward-right direction in the 2D data.

```mermaid
flowchart TD
    A["Original 2D observations"] --> B["Calculate feature means"]
    B --> C["Subtract means to center the data"]
    C --> D["Calculate covariance matrix"]
    D --> E["Find covariance eigenvalues"]
    E --> F["Select the largest eigenvalue"]
    F --> G["Find and normalize its eigenvector"]
    G --> H["Project centered points onto PC1"]
    H --> I["Return PC1, projections, and explained variance"]
```

## Projecting the data

Once PCA finds a unit principal-component direction, every centered point is projected onto that direction using a dot product:

```text
projection =
    centered_x × pc1_x
    + centered_y × pc1_y
```

The projection is a scalar. It changes a 2D coordinate into a 1D coordinate while preserving as much variance as possible along PC1.

The five projected values are:

```text
0.22
1.61
-1.16
1.88
-2.55
```

A positive value means the point lies in the positive direction of PC1. A negative value means it lies in the negative direction.

## Explained variance

The variance explained by PC1 is the fraction of total variance captured by its eigenvalue:

```text
explained variance =
    lambda1 / (cov_xx + cov_yy)
```

For this implementation:

```text
lambda1 / trace = 92.5%
```

This means the single principal component preserves 92.5% of the dataset's 2D variance. The remaining 7.5% lies along the perpendicular direction and is discarded when the data is reduced to 1D.

In a larger PCA, components are ordered from the largest eigenvalue to the smallest:

```text
PC1: largest variance
PC2: second-largest variance
PC3: third-largest variance
...
```

## The sign of a principal component

A principal component is a direction, not a directed arrow.

The vector:

```text
(0.8281, 0.5606)
```

is equivalent in direction to:

```text
(-0.8281, -0.5606)
```

PCA implementations may reverse the sign of PC1, and that reversal can change the sign of the projected values. It does not usually change the distance structure or the amount of variance explained.

## How this maps to the code

| Code | Purpose |
| --- | --- |
| `mean(arr)` | Calculates the arithmetic mean of a feature. |
| `variance(arr)` | Calculates population variance by dividing by `n`. |
| `covariance(arr1, arr2)` | Calculates population covariance between two features. |
| `xs`, `ys` | Separates the 2D data into two feature arrays. |
| `centered` | Removes the feature means from every observation. |
| `cov_xx`, `cov_yy` | Stores the variance of the x and y features. |
| `cov_xy` | Stores the covariance between x and y. |
| `trace`, `det`, `disc` | Builds the covariance eigenvalue calculation. |
| `lambda1` | Stores the largest covariance eigenvalue. |
| `pc1` | Stores the first principal-component direction. |
| `projected` | Stores each point's 1D scalar projection. |
| `explained` | Calculates the fraction of variance explained by PC1. |

## PCA and feature scaling

PCA is sensitive to the units and scales of features.

For example, a feature measured in kilometers and another measured in millimeters may produce different covariance magnitudes and principal directions. A feature with larger numeric variance can dominate PCA even if it is not more important.

Before applying PCA to real data, scaling is often useful:

```text
z = (x - mean(x)) / standard_deviation(x)
```

Standardization gives every feature unit variance. This implementation does not scale features; it operates directly on the covariance of the supplied numbers.

## Limitations

- PCA finds linear directions; it cannot represent every nonlinear structure.
- The principal components can be difficult to interpret.
- PCA is sensitive to outliers.
- PCA is sensitive to feature scale unless the data is standardized.
- It does not use class labels and is not optimized for classification accuracy.
- The sign of a principal component may differ between implementations.
- The current implementation only reduces 2D data to 1D.
- Population variance and covariance are used, rather than sample corrections based on `n - 1`.
- It does not calculate PC2 or the full principal-component basis.
- A high explained variance does not prove that the remaining component contains no useful information.

## Run it

From this folder, run:

```powershell
python main.py
```

The script uses only Python's built-in `math` module.

## In one sentence

**PCA centers the data, finds covariance eigenvectors, and projects observations onto directions that capture the largest possible variance.**

## Contact

- GitHub: [@iam-dev-Adarsh](https://github.com/iam-dev-Adarsh)
- Email: [iamvoid03@gmail.com](mailto:iamvoid03@gmail.com)