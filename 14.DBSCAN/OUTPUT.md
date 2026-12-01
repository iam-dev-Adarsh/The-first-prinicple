# DBSCAN Experiment Results

## 1. K-Means versus DBSCAN

![K-Means and DBSCAN comparison](kmeans_vs_dbscan.png)

The comparison compares K-Means and DBSCAN on three synthetic datasets. It uses 200 samples for every dataset and applies a fixed random seed of `42` for reproducibility.

### Results

| Dataset | K-Means result | DBSCAN result |
|---|---:|---:|
| Moons | 2 clusters | 2 clusters, 2 noise points |
| Circles | 2 forced clusters | 10 clusters, 37 noise points |
| Blobs | 3 clusters | 3 clusters, 3 noise points |

### Interpretation

#### Moons

K-Means only partially follows the curved shapes. It partitions the two moons, but the boundary is affected by their non-spherical geometry.

DBSCAN separates both curves more naturally and reports only two noise points under `eps = 0.2` and `min_samples = 5`.

#### Circles

K-Means is given two clusters, so it divides the circular structure along a geometric boundary rather than distinguishing the true inner and outer rings.

The configured DBSCAN value of `eps = 0.15` is sensitive to the local spacing in this dataset. It produces 10 dense components and identifies 37 points as noise. This result demonstrates that DBSCAN parameter tuning is important, especially when density varies around a shape.

#### Blobs

Both algorithms produce three clusters. This dataset consists of compact and well-separated groups, making it suitable for K-Means while remaining compatible with DBSCAN.

DBSCAN reports three noise points for the selected parameters.

## 2. Hand-written DBSCAN

![Hand-written DBSCAN result](hand_written_dbscan.png)

The hand-written implementation applies DBSCAN to the moon dataset with:

- `eps = 0.2`
- `min_samples = 5`
- 200 generated samples

It discovers:

- **2 clusters**
- **5 noise points**

The additional noise count differs slightly from the scikit-learn result because the hand-written implementation is a simplified expansion algorithm. Its neighborhoods and border/noise expansion handling follow the implementation in `main.py`, while the library implementation applies the DBSCAN specification with the same inputs.

## 3. Practical Conclusion

- Use **K-Means** when the expected clusters are compact and approximately spherical.
- Use **DBSCAN** when clusters may have irregular shapes or when noise/outlier detection is required.
- Tune `eps` carefully: too small creates excessive noise and fragmented clusters; too large may merge separate clusters.
- Always scale the input features when dimensions use different units or ranges.