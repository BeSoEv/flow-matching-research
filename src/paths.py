import torch


def ot_cond_flow(x0, x1, t, sigma_min):
    """ОТ условный поток, формула 22"""
    return (1 - (1 - sigma_min) * t) * x0 + t * x1

def ot_cond_vf(x0, x1, sigma_min):
    """ОТ условный векторный поток, формула 21 при x=x0"""
    return x1 - (1 - sigma_min) * x0

def vp_params(t, beta_min, beta_max):
    """VP диффузионный поток, формулы 18-19"""
    s = 1 - t
    beta = beta_min + s * (beta_max - beta_min)
    T = s * beta_min + 0.5 * (s ** 2) * (beta_max - beta_min)
    alpha = torch.exp(-0.5 * T)
    sigma = torch.sqrt(1 - alpha ** 2)
    return beta, T, alpha, sigma

def vp_cond_flow(x0, x1, t, beta_min, beta_max):
    beta, T, alpha, sigma = vp_params(t, beta_min, beta_max)
    shape = (x1.shape[0],) + (1,) * (x1.ndim - 1)
    alpha = alpha.reshape(shape)
    sigma = sigma.reshape(shape)
    return alpha * x1 + sigma * x0

def vp_cond_vf(xt, x1, t, beta_min, beta_max):
    beta, T, alpha, _ = vp_params(t, beta_min, beta_max)
    shape = (x1.shape[0],) + (1,) * (x1.ndim - 1)
    beta = beta.reshape(shape)
    T = T.reshape(shape)
    alpha = alpha.reshape(shape)
    ut = -beta * (torch.exp(-T) * xt - alpha * x1) / (2 * (1 - torch.exp(-T)))
    return ut

