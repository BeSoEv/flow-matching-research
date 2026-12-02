import torch
from torchdiffeq import odeint


def generate_samples(
        model,
        num_samples,
        sample_shape,
        device,
        method="dopri5",
        num_time_points=2,
        rtol=1e-5,
        atol=1e-5
):
    model.eval()
    x0 = torch.randn(
        num_samples,
        *sample_shape,
        device=device,
        dtype=torch.float32
    )
    time_points = torch.linspace(
        0.0,
        1.0,
        num_time_points,
        device=device,
        dtype=x0.dtype
    )

    def vector_field(t, x):
        t_batch = t.expand(x.shape[0])
        return model(t_batch, x)

    with torch.no_grad():
        solution = odeint(
            vector_field,
            x0,
            time_points,
            rtol=rtol,
            atol=atol,
            method=method,
            options={"dtype": torch.float32},
        )
    return solution[-1]
