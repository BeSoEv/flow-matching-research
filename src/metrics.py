import torch

# !!! bandwidth выбирать адаптивно

def rbf_kernel(x, y, bandwidth):
    x_norm = (x ** 2).sum(dim=1, keepdim=True)
    y_norm = (y ** 2).sum(dim=1, keepdim=True)
    distances = x_norm + y_norm.T - 2 * x @ y.T
    distances = distances.clamp(min=0)

    return torch.exp(-distances / (2 * bandwidth ** 2))


def mmd_squared(x, y, bandwidth):
    k_xx = rbf_kernel(x, x, bandwidth)
    k_yy = rbf_kernel(y, y, bandwidth)
    k_xy = rbf_kernel(x, y, bandwidth)
    n = x.shape[0]
    m = y.shape[0]
    term_xx = (k_xx.sum() - k_xx.diagonal().sum()) / (n * (n - 1))
    term_yy = (k_yy.sum() - k_yy.diagonal().sum()) / (m * (m - 1))
    term_xy = k_xy.mean()

    return term_xx + term_yy - 2 * term_xy
