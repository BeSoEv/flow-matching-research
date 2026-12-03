import torch
from src.paths import ot_cond_flow, ot_cond_vf, vp_cond_flow, vp_cond_vf


def sample_ot_batch(x1, sigma_min):
    batch_size = x1.shape[0]
    x0 = torch.randn_like(x1)
    t = torch.rand(batch_size, device=x1.device, dtype=x1.dtype)
    t_broadcast = t.reshape(batch_size, *([1] * (x1.ndim - 1)))
    xt = ot_cond_flow(x0, x1, t_broadcast, sigma_min)
    ut = ot_cond_vf(x0, x1, sigma_min)
    return t, xt, ut

def sample_vp_batch(x1, beta_min, beta_max, eps=1e-5):
    batch_size = x1.shape[0]
    x0 = torch.randn_like(x1)
    t = torch.rand(batch_size, device=x1.device, dtype=x1.dtype) * (1 - eps)
    xt = vp_cond_flow(x0, x1, t, beta_min, beta_max)
    ut = vp_cond_vf(xt, x1, t, beta_min, beta_max)
    return t, xt, ut

def train(
        model,
        optimizer,
        data_iterator,
        batch_sampler,
        loss_fn,
        num_iterations,
        device,
        scheduler=None,
        **kwargs
):
    loss_history = []
    model.train()

    for itr in range(num_iterations):
        x1 = next(data_iterator).to(device)
        t, xt, ut = batch_sampler(x1, **kwargs)
        optimizer.zero_grad()
        loss = loss_fn(model, t, xt, ut)
        loss.backward()
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        loss_history.append(loss.item())

        if (itr + 1) % 100 == 0 or itr == 0:
            print(f"itr {itr + 1} / {num_iterations}: loss = {loss.item()}")

    return loss_history
