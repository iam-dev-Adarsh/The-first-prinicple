# DBSCAN: Finding Clusters by Density

**DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** identifies clusters as dense regions separated by sparse regions. Unlike partition-based methods such as K-Means, DBSCAN does not require the number of clusters in advance and can identify points that do not belong to any cluster.

The central intuition is:

> Points that have enough close neighbors belong together; points left in sparse regions are noise.

This project compares DBSCAN with K-Means on three synthetic datasets and includes a hand-written DBSCAN implementation. The executable example is in [`main.py`](./main.py).

## 1. Core Concepts

### 1.1 Required Parameters

| Parameter | Meaning | Effect |
|---|---|---|
| `eps` | Maximum distance between neighboring points | A larger value can merge nearby clusters |
| `min_samples` | Minimum number of points required to form a dense region | A larger value requires stronger local density |

### 1.2 Point Types

- **Core point:** Has at least `min_samples - 1` neighbors within `eps`, excluding itself.
- **Border point:** Falls within `eps` of a core point but is not dense enough to be a core point itself.
- **Noise point:** Is neither a core point nor a border point.

### 1.3 Algorithm Procedure

1. Choose an unvisited point.
2. Find all points within its `eps` neighborhood.
3. If the neighborhood has fewer than `min_samples` points, mark the point as noise.
4. Otherwise, start a cluster and recursively add dense or directly reachable neighboring points.
5. Repeat until every point has been visited or assigned.

## 2. DBSCAN versus K-Means

| Characteristic | K-Means | DBSCAN |
|---|---|---|
| Number of clusters | Must be specified | Discovered from density |
| Cluster shape | Mostly assumes compact, spherical clusters | Supports arbitrary shapes |
| Outliers | Assigns every point to a cluster | Labels sparse points as noise |
| Parameter selection | Number of clusters `k` | `eps` and `min_samples` |
| Sensitivity | Sensitive to outliers and scale | Sensitive to density variation and parameter choice |

## 3. Dataset Interpretation

The demonstration uses:

- `make_moons`: Two curved, non-spherical clusters.
- `make_circles`: A dense outer ring and inner ring.
- `make_blobs`: Three compact, approximately spherical clusters.

DBSCAN is usually strongest on `moons` and `circles`, while K-Means is a natural fit for the blob dataset.

## 4. Hand-written Implementation

The hand-written implementation uses pairwise Euclidean distances and maintains three internal states:

| State | Value |
|---|---|
| Unvisited | `-1` |
| Temporarily noise | `-2` |
| Cluster | Non-negative integer |

A queue is used to expand from each core point. If a temporary noise point is reached during expansion, it is reassigned to the current cluster. This is then followed by removing the temporary marker and assigning all remaining temporary points to noise.

## In one sentence

**DBSCAN groups points by local density and identifies sparse points as noise without requiring the number of clusters beforehand.**

## Contact

- GitHub: [@iam-dev-Adarsh](https://github.com/iam-dev-Adarsh)
- Email: [iamvoid03@gmail.com](mailto:iamvoid03@gmail.com)