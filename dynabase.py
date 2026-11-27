from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
from torch import nn

ArrayLike = Union[np.ndarray, torch.Tensor]
Trajectories = Union[ArrayLike, Sequence[ArrayLike]]
Covariates = tuple[Trajectories, ArrayLike]

########################################################################################
# Helper functions
########################################################################################

def _as_torch(x):
    """``(T, N)`` float tensor. A 1D series becomes ``(T, 1)``."""
    if isinstance(x, torch.Tensor):
        out = x.detach().float()
    else:
        out = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    if out.ndim == 1:
        out = out.reshape(-1, 1)
    if out.ndim != 2:
        raise ValueError(f"expected shape (T, N); got {tuple(out.shape)}")
    return out

def _as_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _trajectories(
    trajectories: Trajectories,
    name: str = "context",
) -> list[torch.Tensor]:
    """One ``(T,)`` or ``(T, N)`` array, or a list of them, as float32 tensors."""
    if isinstance(trajectories, (list, tuple)):
        items = list(trajectories)
    else:
        items = [trajectories]
    if not items:
        raise ValueError(f"{name} must contain at least one trajectory")

    out: list[torch.Tensor] = []
    for i, item in enumerate(items):
        traj = torch.as_tensor(item, dtype=torch.float32)
        if traj.ndim == 1:
            traj = traj.reshape(-1, 1)
        if traj.ndim != 2:
            raise ValueError(
                f"{name} entry {i} must have shape (T, N); got {tuple(traj.shape)}"
            )
        if traj.shape[0] < 2:
            raise ValueError(
                f"{name} entry {i} needs at least 2 frames; got {traj.shape[0]}"
            )
        out.append(traj.contiguous())

    widths = {int(traj.shape[1]) for traj in out}
    if len(widths) > 1:
        raise ValueError(
            f"all {name} trajectories must share state dimension N; got {sorted(widths)}"
        )
    return out

def _successor_pairs(trajs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool ``(C0, C1)`` pairs. The last frame of each trajectory is omitted from ``C0``."""
    return (
        torch.cat([traj[:-1] for traj in trajs]),
        torch.cat([traj[1:] for traj in trajs]),
    )

def _zscore(
    trajs: list[torch.Tensor],
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    pooled = torch.cat(trajs, dim=0)
    mean = pooled.mean(0)
    std = pooled.std(0).clamp_min(1e-8)
    return [(traj - mean) / std for traj in trajs], mean, std

def _unpack_covariates(covariates: Covariates) -> tuple[Trajectories, ArrayLike]:
    try:
        context_cov, future_cov = covariates
    except (TypeError, ValueError):
        raise ValueError(
            "covariates must be (context_cov, future_cov), with shapes "
            "(L or L_i, N_cov) and (horizon, N_cov)"
        ) from None
    return context_cov, future_cov

def _attach_covariates(
    trajs: list[torch.Tensor],
    covariates: Covariates,
    horizon: int,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Append context covariates and check that future covariates cover the horizon."""
    context_cov, future_cov = _unpack_covariates(covariates)
    cov_trajs = _trajectories(context_cov, name="context covariates")
    if len(cov_trajs) != len(trajs):
        raise ValueError(
            f"context covariates need {len(trajs)} trajectory(ies); got {len(cov_trajs)}"
        )
    for i, (traj, cov) in enumerate(zip(trajs, cov_trajs)):
        if cov.shape[0] != traj.shape[0]:
            raise ValueError(
                f"context covariates entry {i} has length {cov.shape[0]}; "
                f"expected {traj.shape[0]}"
            )

    n_cov = cov_trajs[0].shape[1]
    future = torch.as_tensor(future_cov, dtype=torch.float32)
    if future.ndim != 2 or future.shape != (horizon, n_cov):
        raise ValueError(
            f"future covariates must have shape ({horizon}, {n_cov}); "
            f"got {tuple(future.shape)}"
        )
    return [torch.cat([traj, cov], dim=-1) for traj, cov in zip(trajs, cov_trajs)], future

def _delay_embed(x, dim, tau, causal=True):
    x = np.asarray(x, dtype=float).ravel()
    n = x.size - (dim - 1) * tau
    if n < 2:
        raise ValueError(f"series too short for dim={dim}, tau={tau}")
    cols = [x[i * tau : i * tau + n] for i in range(dim)]
    if causal:
        cols.reverse()
    return np.column_stack(cols)

def _acf_delay(x, max_tau, threshold=1.0 / np.e):
    x = np.asarray(x, dtype=float).ravel()
    x = x - x.mean()
    nlags = x.size // 2
    acorr = np.correlate(x, x, mode="full")[x.size - 1 : x.size + nlags]
    acorr = acorr / (acorr[0] + 1e-12)
    below = np.where(acorr[1:] < threshold)[0]
    tau = int(below[0] + 1) if len(below) else 1
    return max(1, min(tau, int(max_tau)))

def _fnn_dim(x, tau, max_dim, rtol=15.0, atol=2.0, tol=0.1):
    from scipy.spatial import cKDTree
    x = np.asarray(x, dtype=float).ravel()
    ra = float(np.std(x) + 1e-12)
    fracs = []
    for dim in range(1, max_dim + 1):
        if dim * tau >= x.size:
            break
        y = _delay_embed(x, dim, tau, causal=False)
        y1 = _delay_embed(x, dim + 1, tau, causal=False)
        n = min(len(y), len(y1))
        y, y1 = y[:n], y1[:n]
        dist, nn = cKDTree(y).query(y, k=2)
        extra = np.abs(y1[:, -1] - y1[nn[:, 1], -1])
        d_m = dist[:, 1]
        d_mp1 = np.sqrt(d_m**2 + extra**2)
        false_neighbor = (extra / (d_m + 1e-12) > rtol) | (d_mp1 / ra > atol)
        fracs.append(float(np.mean(false_neighbor)))
        if fracs[-1] < tol:
            return dim
    return int(np.argmin(fracs) + 1) if fracs else 1

def delay_embedding(x, dim=None, tau=None, max_dim=10, max_tau=50, covariates=None):
    """Takens delay embedding of a 1D series, estimating ``tau`` and ``dim`` if omitted.

    ``tau`` is the first autocorrelation lag below ``1/e``.
    ``dim`` is the smallest embedding dimension whose false-nearest-neighbor
    fraction drops below 10%. Pass ``dim`` or ``tau`` to skip that estimate.
    Each row is ``[x(t), x(t-τ), ...]``, so ``embedded[-1, 0]`` is the last
    sample of ``x``.

    If ``covariates`` has length ``T`` (or shape ``(T, N_cov)``), its first
    ``(dim - 1) * tau`` samples are dropped so it lines up with ``embedded``.

    Returns:
        ``(embedded, dim, tau)``. With ``covariates``, ``(embedded, covariates)``
        trimmed to the embedded length.
    """
    x = _as_numpy(x).astype(float).ravel()
    if tau is None:
        tau = _acf_delay(x, max_tau)
    if dim is None:
        dim = _fnn_dim(x, tau, max_dim)
    embedded = _delay_embed(x, dim, tau)
    dim, tau = int(dim), int(tau)
    if covariates is None:
        return embedded, dim, tau
    cov = _as_numpy(covariates)
    if cov.shape[0] != x.size:
        raise ValueError(
            f"covariates length {cov.shape[0]} must match series length {x.size}"
        )
    return embedded, cov[-len(embedded):]

def _embed_forecast_context(
    trajs: list[torch.Tensor],
    covariates: Optional[Covariates],
) -> tuple[list[torch.Tensor], Optional[Covariates]]:
    """Delay-embed univariate context. Context covariates are trimmed to match."""
    if any(int(traj.shape[1]) != 1 for traj in trajs):
        raise ValueError(
            "embed=True requires univariate context of shape (L, 1) or (L_i, 1)"
        )

    cov_trajs = None
    future_cov: Optional[ArrayLike] = None
    if covariates is not None:
        context_cov, future_cov = _unpack_covariates(covariates)
        cov_trajs = _trajectories(context_cov, name="context covariates")

    series = [traj[:, 0].detach().numpy() for traj in trajs]
    _, dim, tau = delay_embedding(series[-1])
    embedded: list[torch.Tensor] = []
    trimmed: list[torch.Tensor] = []
    for i, x in enumerate(series):
        if cov_trajs is None:
            emb, _, _ = delay_embedding(x, dim=dim, tau=tau)
        else:
            emb, cov = delay_embedding(
                x, dim=dim, tau=tau, covariates=cov_trajs[i].detach().numpy()
            )
            trimmed.append(torch.as_tensor(np.asarray(cov), dtype=torch.float32))
        embedded.append(torch.as_tensor(emb, dtype=torch.float32))
    if cov_trajs is None:
        return embedded, None
    return embedded, (trimmed, future_cov)

########################################################################################
# DynaBase model
########################################################################################

class DynaBase(nn.Module):
    """One-step map ``z -> alpha * z + beta * C0 + gamma * C1``,
    with ``gamma = 1 - alpha - beta``.

    ``(C0, C1)`` is the context pair whose ``C0`` is nearest to ``z`` in L1 distance.
    ``alpha`` and ``beta`` are optional. Default ``alpha = 1.01``, ``beta = -1.01``.
    Passing only one sets the other to its negative.
    """

    def __init__(self, alpha: Optional[float] = None, beta: Optional[float] = None) -> None:
        super().__init__()
        if alpha is None and beta is None:
            alpha, beta = 1.01, -1.01
        elif beta is None:
            beta = -alpha
        elif alpha is None:
            alpha = -beta
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.beta = nn.Parameter(torch.tensor(float(beta)))

    def _step_pairs(
        self,
        z: torch.Tensor,
        c0s: torch.Tensor,
        c1s: torch.Tensor,
        exclude: Sequence[int] = (),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if z.ndim != 1:
            raise ValueError(f"z must have shape (N,); got {tuple(z.shape)}")
        distance = torch.linalg.vector_norm(c0s - z, ord=1, dim=-1)
        if exclude:
            distance[list(exclude)] = torch.inf
        index = distance.argmin()
        gamma = 1.0 - self.alpha - self.beta
        nxt = self.alpha * z + self.beta * c0s[index] + gamma * c1s[index]
        return nxt, index

    def step(self, z: torch.Tensor, context: Trajectories) -> torch.Tensor:
        """Advance ``z`` by one step against ``context``. Returns ``(N,)``."""
        c0s, c1s = _successor_pairs(_trajectories(context))
        return self._step_pairs(z, c0s, c1s)[0]

    def forward(self, z: torch.Tensor, context: Trajectories) -> torch.Tensor:
        return self.step(z, context)

    @torch.no_grad()
    def forecast(
        self,
        context: Trajectories,
        horizon: int,
        z0: Optional[ArrayLike] = None,
        covariates: Optional[Covariates] = None,
        standardize: bool = False,
        embed: Optional[bool] = None,
        exclude_NN: int = 0,
    ) -> torch.Tensor:
        """Roll ``horizon`` steps against a fixed context.

        Args:
            context: ``(L, N)``, or a list of ``(L_i, N)``. Each series needs ``L >= 2``.
            horizon: number of forecasting steps.
            z0: initial condition ``(N,)``, or ``(N + N_cov,)`` when covariates
                are passed. Default: last frame of the last context trajectory.
            covariates: ``(context_cov, future_cov)``. ``context_cov`` is ``(L, N_cov)``
                or a list of ``(L_i, N_cov)``, matching ``context``. ``future_cov``
                is ``(horizon, N_cov)``.
            standardize: z-score the context, then rescale the forecast.
                Default ``False``. ``z0`` and ``future_cov`` use the same mean
                and standard deviation.
            embed: delay-embed a univariate context ``(L, 1)`` or ``(L_i, 1)``.
                Default ``None`` embeds a 1D series and leaves ``N > 1`` unchanged.
                The forecast keeps only the original coordinate.
            exclude_NN: skip the ``n`` neighbors most recently used in this rollout.
                Default ``0`` uses every pair.

        Returns:
            ``(horizon, N)``. With covariates, ``(horizon, N + N_cov)``.
            With embedding, ``(horizon, 1)``.
        """
        trajs = _trajectories(context)
        n_out = trajs[0].shape[1]
        if embed is None:
            embed = n_out == 1
        if embed:
            trajs, covariates = _embed_forecast_context(trajs, covariates)
        n_raw = trajs[0].shape[1]

        future_cov = None
        if covariates is not None:
            trajs, future_cov = _attach_covariates(trajs, covariates, horizon)
        n_state = trajs[0].shape[1]

        mean = std = None
        if standardize:
            trajs, mean, std = _zscore(trajs)
            if future_cov is not None:
                future_cov = (future_cov - mean[n_raw:]) / std[n_raw:]
        c0s, c1s = _successor_pairs(trajs)

        if z0 is None:
            z = trajs[-1][-1].clone()
        else:
            z = torch.as_tensor(z0, dtype=torch.float32).reshape(-1)
            if z.numel() != n_state:
                raise ValueError(f"z0 must have {n_state} entries; got {z.numel()}")
            if standardize:
                z = (z - mean) / std

        history = torch.empty(horizon, n_state, dtype=torch.float32)
        recent: list[int] = []
        for t in range(horizon):
            z, index = self._step_pairs(z, c0s, c1s, exclude=recent)
            if exclude_NN:
                recent = (recent + [int(index)])[-exclude_NN:]
            if future_cov is not None:
                z[n_raw:] = future_cov[t]
            history[t] = z
        if standardize:
            history = history * std + mean
        return history[:, :n_out] if embed else history

@dataclass

class Dataset:
    """Training targets and the context they all share.

    Attributes:
        targets: target trajectories, each ``(T_i, N)``.
        context: context trajectories, each ``(L_i, N)``.
    """

    targets: tuple[torch.Tensor, ...]
    context: tuple[torch.Tensor, ...]

    @classmethod
    def from_arrays(cls, data: Trajectories, context: Trajectories) -> "Dataset":
        targets = tuple(_trajectories(data, name="data"))
        contexts = tuple(_trajectories(context, name="context"))
        if targets[0].shape[1] != contexts[0].shape[1]:
            raise ValueError(
                "data and context must share state dimension N; "
                f"got {targets[0].shape[1]} and {contexts[0].shape[1]}"
            )
        return cls(targets=targets, context=contexts)

    @property
    def N(self) -> int:
        return int(self.targets[0].shape[1])

def _builtin_alpha_grid() -> np.ndarray:
    """Alphas packed near 1, then filled in over ``[0, 1]``. Unique and sorted."""
    return np.unique(
        np.concatenate(
            [
                np.linspace(0.98, 1.02, 15),
                np.linspace(0.9, 0.98, 10),
                np.linspace(0.0, 0.9, 10),
            ]
        )
    )

DEFAULT_TRAINING_CONFIG: dict[str, Any] = {
    "metric": "geometrical_misalignment",
    "forecast_horizon": 10000,
    "temporal_smoothing": 20,
    "alpha_grid": None,
}

def _merge_training_config(training_config: Optional[dict[str, Any]]) -> dict[str, Any]:
    merged = dict(DEFAULT_TRAINING_CONFIG)
    if training_config is not None:
        merged.update(training_config)
    return merged

def train(
    data: Trajectories,
    context: Trajectories,
    fit_method: str = "linear_regression",
    training_config: Optional[dict[str, Any]] = None,
    verbose: bool = True,
) -> DynaBase:
    """Fit DynaBase on one or more target trajectories.

    Fitting uses the self-consistent case ``beta = -alpha``.

    Args:
        data: ``(T, N)``, or a list of ``(T_i, N)``. Each series needs ``T >= 2``.
        context: ``(L, N)``, or a list of ``(L_i, N)``. Each series needs ``L >= 2``.
        fit_method: ``"linear_regression"`` or ``"grid_search"``. Default
            ``"linear_regression"``.
        training_config: dict used by ``"grid_search"``. Keys are ``metric``
            (``"geometrical_misalignment"`` or ``"temporal_misalignment"``),
            ``forecast_horizon`` (int), ``temporal_smoothing`` (int),
            ``scaling``, and ``alpha_grid`` (1D array or ``None``). 
            Default ``None`` uses ``DEFAULT_TRAINING_CONFIG``.
        verbose: print the fitted parameters. Default ``True``.
    """
    if fit_method not in {"linear_regression", "grid_search"}:
        raise ValueError(
            "fit_method must be 'linear_regression' or 'grid_search'; "
            f"got '{fit_method}'"
        )

    contexts = _trajectories(context)
    if fit_method == "linear_regression" and contexts[0].shape[1] == 1:
        _, dim, tau = delay_embedding(contexts[-1])
        embed = lambda x: delay_embedding(x, dim=dim, tau=tau)[0]
        data = [embed(x) for x in _trajectories(data, name="data")]
        context = [embed(x) for x in contexts]
    dataset = Dataset.from_arrays(data, context)
    if fit_method == "linear_regression":
        model, score = _train_linear_regression(dataset)
    else:
        model, score = _train_grid_search(
            dataset, _merge_training_config(training_config)
        )
    if verbose:
        _print_fit_summary(model, fit_method, score)
    return model

def _train_linear_regression(dataset: Dataset) -> tuple[DynaBase, float]:
    """Least squares for ``z_{t+1} - C1 = alpha * (z_t - C0)`` (self-consistent case)."""
    c0s, c1s = _successor_pairs(list(dataset.context))
    rows_a: list[torch.Tensor] = []
    rows_b: list[torch.Tensor] = []
    for target in dataset.targets:
        z_t, z_tp1 = target[:-1], target[1:]
        index = torch.cdist(z_t, c0s, p=1).argmin(dim=1)
        rows_a.append((z_t - c0s[index]).reshape(-1, 1))
        rows_b.append((z_tp1 - c1s[index]).reshape(-1, 1))

    design = torch.cat(rows_a)
    target_values = torch.cat(rows_b)
    solution = torch.linalg.lstsq(design, target_values).solution
    alpha = float(solution[0, 0])
    mse = float(((design @ solution - target_values) ** 2).mean())
    return DynaBase(alpha=alpha), mse

def _metric_score(
    pred: torch.Tensor,
    truth: torch.Tensor,
    metric_name: str,
    temporal_smoothing: int,
    scaling: Optional[float] = None,
) -> float:
    """Score a forecast ``pred`` against ``truth``."""
    if metric_name == "geometrical_misalignment":
        return geometrical_misalignment(pred, truth, scaling=scaling)
    if metric_name == "temporal_misalignment":
        n = min(pred.shape[0], truth.shape[0])
        return temporal_misalignment(pred[:n], truth[:n], smoothing=temporal_smoothing)
    raise ValueError(
        "metric must be 'geometrical_misalignment' or 'temporal_misalignment'; "
        f"got '{metric_name}'"
    )

@torch.no_grad()

def _train_grid_search(
    dataset: Dataset,
    training_config: dict[str, Any],
) -> tuple[DynaBase, float]:
    """Grid search for the ``alpha`` minimizing the mean forecast error
    (self-consistent case)."""
    metric_name = str(training_config["metric"])
    if metric_name not in {"geometrical_misalignment", "temporal_misalignment"}:
        raise ValueError(
            "metric must be 'geometrical_misalignment' or 'temporal_misalignment'; "
            f"got '{metric_name}'"
        )
    horizon = int(training_config["forecast_horizon"])
    scaling = training_config.get("scaling")
    temporal_smoothing = int(training_config["temporal_smoothing"])
    alpha_grid = training_config.get("alpha_grid")
    alphas = (
        _builtin_alpha_grid()
        if alpha_grid is None
        else np.asarray(alpha_grid, dtype=np.float64).ravel()
    )
    if alphas.size == 0:
        raise ValueError("alpha_grid must contain at least one alpha")

    best_alpha = float("nan")
    best_score = float("inf")
    for alpha in alphas:
        pred = DynaBase(alpha=float(alpha)).forecast(dataset.context, horizon)
        score = float(np.nanmean([
            _metric_score(
                pred, target, metric_name, temporal_smoothing, scaling=scaling
            )
            for target in dataset.targets
        ]))
        if score < best_score:
            best_alpha, best_score = float(alpha), score
    return DynaBase(alpha=best_alpha), best_score

def _print_fit_summary(model: DynaBase, fit_method: str, score: float) -> None:
    alpha = model.alpha.item()
    beta = model.beta.item()
    gamma = 1.0 - alpha - beta
    print(
        f"Fitted DynaBase | fit={fit_method} | alpha={alpha:.6f} | "
        f"beta={beta:.6f} | gamma={gamma:.6f} | score={score:.6f}"
    )

########################################################################################
# Measures
########################################################################################

def _bins_per_dim(dim):
    """Bins per axis for a histogram whose cell count stays near ``30**3``.

    Dimensions 1-3 use 30 bins. Dimensions 4-8 use fewer bins per axis,
    down to 4 at dimension 8.
    """
    if dim <= 3:
        return 30
    return max(4, round(30 ** (3 / dim)))

def calc_histogram(x, n_bins, min_, max_):
    """Histogram of ``x`` on the box ``[min_, max_]``, with ``n_bins`` per axis."""
    dim_x = x.shape[1]
    denom = torch.where((max_ - min_) == 0.0, torch.ones_like(max_ - min_), max_ - min_)
    coordinates = (n_bins * (x - min_) / denom).long()

    in_box = (coordinates >= 0).all(1) & (coordinates <= n_bins).all(1)
    coordinates = coordinates[in_box]
    if coordinates.numel() > 0:
        coordinates = torch.clamp(coordinates, min=0, max=n_bins - 1)

    size = tuple(n_bins for _ in range(dim_x))
    weights = torch.ones(coordinates.shape[0], device=coordinates.device)
    return torch.sparse_coo_tensor(coordinates.t(), weights, size=size).to_dense()

def normalize_to_pdf_with_laplace_smoothing(histogram, n_bins, smoothing_alpha=1e-5):
    """Turn a histogram into a probability, with a small count added to every bin."""
    if histogram.sum() == 0:
        return None
    dim_x = len(histogram.shape)
    return (histogram + smoothing_alpha) / (
        histogram.sum() + smoothing_alpha * n_bins ** dim_x
    )

def kullback_leibler_divergence(p1, p2):
    """KL divergence of ``p2`` from ``p1``. Missing distributions return NaN."""
    if p1 is None or p2 is None:
        return torch.tensor(float("nan"))
    return (p1 * torch.log(p1 / p2)).sum()

def geometrical_misalignment(x_gen, x_true, scaling=None):
    """KL divergence between a generated point cloud and the true one.

    Dimensions 1-8 use a histogram. Higher dimensions use a Gaussian mixture.
    ``scaling`` below 1 is the mixture sigma, default ``0.3``. Above 1 it is
    the bins per axis; the default follows the dimension. A value that does
    not apply to the chosen method is ignored.
    """
    if scaling is not None and scaling <= 0:
        raise ValueError(f"scaling must be positive; got {scaling}")
    generated = _as_torch(x_gen)
    truth = _as_torch(x_true)
    if generated.shape[1] != truth.shape[1]:
        raise ValueError(
            "generated and true series must share the state dimension; "
            f"got {generated.shape[1]} and {truth.shape[1]}"
        )
    dim = int(truth.shape[1])
    if dim > 8:
        from dysts.metrics import estimate_kl_divergence
        sigma = float(scaling) if scaling is not None and scaling < 1 else 0.3
        return float(estimate_kl_divergence(
            truth.numpy(), generated.numpy(), sigma_scale=sigma
        ))

    bins = _bins_per_dim(dim)
    if scaling is not None and scaling > 1:
        bins = int(round(scaling))
    lower, upper = truth.min(0).values, truth.max(0).values
    generated = torch.as_tensor(
        np.clip(generated.numpy(), lower.numpy(), upper.numpy())
    )
    hist_gen = calc_histogram(generated, n_bins=bins, min_=lower, max_=upper)
    hist_true = calc_histogram(truth, n_bins=bins, min_=lower, max_=upper)
    p_gen = normalize_to_pdf_with_laplace_smoothing(hist_gen, n_bins=bins)
    p_true = normalize_to_pdf_with_laplace_smoothing(hist_true, n_bins=bins)
    return kullback_leibler_divergence(p_true, p_gen).item()

def compute_and_smooth_power_spectrum(x, smoothing):
    """Smoothed, normalized power spectrum of one series."""
    from scipy.ndimage import gaussian_filter1d
    x_ = (x - x.mean()) / (x.std() + 1e-8)
    spectrum = np.abs(np.fft.rfft(x_)) ** 2 * 2 / len(x_)
    smoothed = gaussian_filter1d(spectrum, smoothing)
    return smoothed / (smoothed.sum() + 1e-8)

def hellinger_distance(p, q):
    """Hellinger distance between two discrete distributions."""
    return np.sqrt(1 - np.sum(np.sqrt(p * q)))

def temporal_misalignment(X_gen, X, smoothing=20):
    """Mean Hellinger distance between power spectra, one per state dimension."""
    dists = []
    for i in range(X.shape[1]):
        ps = compute_and_smooth_power_spectrum(X[:, i], smoothing)
        ps_gen = compute_and_smooth_power_spectrum(X_gen[:, i], smoothing)
        dists.append(hellinger_distance(ps, ps_gen))
    return np.mean(dists)

def MASE(X_gen, X, steps=10, naive_lag=1, average=True):
    """Mean absolute scaled error over the first ``steps`` of the forecast."""
    if X.shape != X_gen.shape:
        raise ValueError(
            f"X and X_gen must have the same shape; got {tuple(X.shape)} "
            f"and {tuple(X_gen.shape)}"
        )
    steps = min(steps, X.shape[0])
    scale = torch.mean(torch.abs(X[naive_lag:] - X[:-naive_lag]), dim=0)
    error = torch.mean(torch.abs(X[:steps] - X_gen[:steps]), dim=0)
    scaled = error / (scale + 1e-8)
    return scaled.mean() if average else scaled

__all__ = [
    "DEFAULT_TRAINING_CONFIG",
    "Dataset",
    "DynaBase",
    "MASE",
    "delay_embedding",
    "geometrical_misalignment",
    "temporal_misalignment",
    "train",
]
