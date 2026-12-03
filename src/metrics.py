import torch
import tensorflow as tf
import tensorflow_gan as tfgan
import math
from torchdiffeq import odeint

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


def calculate_fid(real_images, generated_images):
    """
    Вычисляет FID между реальными и сгенерированными изображениями.

    Вход: PyTorch-тензоры [N, C, H, W] в диапазоне [-1, 1].
    """

    def prepare(images):
        images = images.detach().cpu()
        images = images.permute(0, 2, 3, 1)
        images = tf.convert_to_tensor(images.numpy())

        if images.shape[-1] == 1:
            images = tf.image.grayscale_to_rgb(images)

        images = (images + 1.0) / 2.0

        return tf.image.resize(
            images,
            [tfgan.eval.INCEPTION_DEFAULT_IMAGE_SIZE] * 2
        )

    real_images = prepare(real_images)
    generated_images = prepare(generated_images)

    fid = tfgan.eval.frechet_inception_distance(
        real_images,
        generated_images
    )

    return float(fid.numpy())


def calculate_bpd(
        model,
        data_loader,
        device,
        method="dopri5",
        rtol=1e-5,
        atol=1e-5,
        num_probes=1,
        max_batches=None
):
    """
    Вычисляет Bits-Per-Dimension (BPD) на тестовой выборке.

    Использует обратную ODE и оценку следа Якоби
    методом Hutchinson.

    Args:
        model: обученная модель векторного поля v_theta(t, x).
        data_loader: DataLoader с изображениями в диапазоне [-1, 1].
        device: устройство вычислений.
        method: метод решения ODE.
        rtol: относительная точность ODE solver.
        atol: абсолютная точность ODE solver.
        num_probes: количество Hutchinson-проекций.
        max_batches: максимальное количество батчей (None — вся выборка).

    Returns:
        float: среднее значение BPD.
    """

    if num_probes < 1:
        raise ValueError("num_probes must be positive")

    was_training = model.training
    model.eval()

    total_bpd = 0.0
    total_samples = 0

    try:
        for batch_idx, batch in enumerate(data_loader):

            if max_batches is not None and batch_idx >= max_batches:
                break

            x1 = batch[0] if isinstance(batch, (tuple, list)) else batch
            x1 = x1.to(device=device, dtype=torch.float32)

            batch_size = x1.shape[0]
            data_dim = x1[0].numel()

            # Фиксируем Hutchinson-проекции на всю ODE-интеграцию.
            z = torch.randint(
                0,
                2,
                (num_probes,) + tuple(x1.shape),
                device=device
            ).to(x1.dtype) * 2 - 1

            def reverse_ode(s, state):
                x, delta_logp = state

                # Обратное время: t = 1 - s.
                t = (1.0 - s).expand(batch_size)

                with torch.enable_grad():
                    x = x.detach().requires_grad_(True)

                    v = model(t, x)

                    divergence = torch.zeros(
                        batch_size,
                        device=device,
                        dtype=x.dtype
                    )

                    for k in range(num_probes):
                        jtz = torch.autograd.grad(
                            outputs=v,
                            inputs=x,
                            grad_outputs=z[k],
                            retain_graph=(k < num_probes - 1),
                            create_graph=False
                        )[0]

                        divergence += (
                            jtz * z[k]
                        ).flatten(start_dim=1).sum(dim=1)

                    divergence = divergence / num_probes

                return -v.detach(), divergence.detach()

            time_points = torch.tensor(
                [0.0, 1.0],
                device=device,
                dtype=x1.dtype
            )

            with torch.enable_grad():
                solution_x, solution_delta = odeint(
                    reverse_ode,
                    (x1, torch.zeros(batch_size, device=device)),
                    time_points,
                    method=method,
                    rtol=rtol,
                    atol=atol,
                    options={"dtype": torch.float32}
                )

            x0 = solution_x[-1]
            delta_logp = solution_delta[-1]

            # Log-density стандартного нормального prior.
            log_p0 = -0.5 * (
                x0.pow(2) + math.log(2 * math.pi)
            ).flatten(start_dim=1).sum(dim=1)

            # Log-likelihood по формуле (35).
            log_p1 = log_p0 - delta_logp

            # BPD с поправкой за преобразование пикселей (36)-(37).
            bpd = -log_p1 / (data_dim * math.log(2)) + 7.0

            total_bpd += bpd.sum().item()
            total_samples += batch_size

    finally:
        model.train(was_training)

    if total_samples == 0:
        raise ValueError("DataLoader produced no samples")

    return total_bpd / total_samples
