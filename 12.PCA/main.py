# PCA - Pure python implementation (2d -> 1d)
import math

def mean(arr): return sum(arr) / len(arr)
def variance(arr):
    n = mean(arr)
    return sum((v-n) ** 2 for v in arr) / len(arr)

def covariance(arr1,arr2):
    n1 , n2 = mean(arr1), mean(arr2)
    return sum((v - n1) * (arr2[i] - n2) for i, v in enumerate(arr1)) / len(arr1)

def pca_2d_to_1d(data):
    xs , ys = [p[0] for p in data], [p[1] for p in data]
    mean_x , mean_y = mean(xs), mean(ys)
    centered = [(p[0] - mean_x, p[1] - mean_y) for p in data]
    cov_xx = variance([p[0] for p in centered])
    cov_yy = variance([p[1] for p in centered])
    cov_xy = covariance([p[0] for p in centered], [p[1] for p in centered])
    trace = cov_xx + cov_yy
    det = cov_xx * cov_yy - cov_xy ** 2
    disc = math.sqrt(max(0, trace ** 2 - 4 * det))
    lambda1 = (trace + disc) / 2
    pc1 = (1, -(cov_xx - lambda1) / cov_xy) if abs(cov_xy) > 1e-10 else (1, 0)
    length = math.sqrt(pc1[0]**2 + pc1[1]**2)
    pc1 = (pc1[0]/length, pc1[1]/length)
    projected = [p[0] * pc1[0] + p[1] * pc1[1] for p in centered]
    explained = lambda1 / trace if trace > 0 else 0
    return {'pc1': pc1, 'explained': explained, 'projected': projected}

data = [(8, 5), (9, 6), (7, 4), (10, 5), (6, 3)]
result = pca_2d_to_1d(data)
print('PC1:', result['pc1'])
print('Variance explained:', f"{result['explained']*100:.1f}%")
print('Projected values:', [f'{v:.2f}' for v in result['projected']])
