def cfm_loss(model, t, x_t, u_t):
    """CFM loss, формула 23"""
    v_t = model(t, x_t)
    err = (v_t - u_t) ** 2
    loss = err.flatten(start_dim=1).sum(dim=1).mean()
    return loss