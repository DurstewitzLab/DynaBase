import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from dynabase import compute_and_smooth_power_spectrum


def _as_plot_array(series):
    if isinstance(series, np.ndarray):
        return series
    return series.detach().cpu().numpy()


def plot_3D_attractor(
    context,
    prediction,
    ground_truth=None,
    lim_gen=2000,
    lim_pse=1000,
    smoothing_sigma=2.0,
    alpha=1.0,
):
    """Plot the attractor, the time series, and the power spectra."""
    context = _as_plot_array(context)
    prediction = _as_plot_array(prediction)
    if ground_truth is not None:
        ground_truth = _as_plot_array(ground_truth)

    plt.style.use("seaborn-v0_8-whitegrid")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Helvetica"]
    plt.rcParams.update({"font.size": 14})

    context_length = context.shape[0]
    fig = plt.figure(figsize=(18, 4))
    width_ratios = [1.5, 2.5, 1.2]
    widths = [ratio / sum(width_ratios) for ratio in width_ratios]
    left_positions = [0.0]
    for i in range(2):
        left_positions.append(left_positions[-1] + widths[i])

    ax3d = fig.add_axes(
        [left_positions[0], 0.1, widths[0], 0.8], projection="3d"
    )
    if ground_truth is not None:
        ax3d.plot(
            ground_truth[:, 0], ground_truth[:, 1], ground_truth[:, 2],
            label="Ground truth", linewidth=2, color="#2C3E50", alpha=0.5,
        )
    ax3d.plot(
        context[:, 0], context[:, 1], context[:, 2],
        label="Context", linewidth=2, color="#2C3E50", alpha=0.9,
    )
    ax3d.plot(
        prediction[:, 0], prediction[:, 1], prediction[:, 2],
        label=f"DynaBase $\\alpha={alpha:0.4f}$",
        linewidth=2, color="#FF4242", alpha=0.9,
    )
    ax3d.set_xlabel("X", fontsize=16)
    ax3d.set_ylabel("Y", fontsize=16)
    ax3d.set_zlabel("Z", fontsize=16)
    ax3d.legend(fontsize=14, loc="upper center", bbox_to_anchor=(0.3, 1.25))
    ax3d.tick_params(axis="both", which="major", labelsize=12)

    labels = ["X", "Y", "Z"]
    height = 0.25
    forecast_time = np.arange(context_length, context_length + lim_gen)
    for i in range(3):
        y_pos = (2 - i) * (height + 0.15)
        ax_ts = fig.add_axes([
            left_positions[1] + 0.02, y_pos, widths[1] - 0.05, height,
        ])
        if ground_truth is not None:
            ax_ts.plot(
                forecast_time, ground_truth[:lim_gen, i],
                label="Ground truth", linewidth=2.5, color="#2C3E50", alpha=0.5,
            )
        ax_ts.plot(
            np.arange(1, context_length + 1), context[:, i],
            label="Context", linewidth=2.5, color="#2C3E50", alpha=0.9,
        )
        ax_ts.plot(
            forecast_time, prediction[:lim_gen, i],
            label="DynaBase", linewidth=2.5, color="#FF4242", alpha=0.9,
        )
        ax_ts.set_ylabel(labels[i], fontsize=16)
        if i == 2:
            ax_ts.set_xlabel("Time", fontsize=16)
        ax_ts.set_yticks([-2, 0, 2])
        ax_ts.grid(True, alpha=0.3)
        ax_ts.tick_params(axis="both", which="major", labelsize=12)

    for i in range(3):
        y_pos = (2 - i) * (height + 0.15)
        ax_ps = fig.add_axes([
            left_positions[2] + 0.02, y_pos, widths[2] - 0.05, height,
        ])
        if ground_truth is not None:
            spectrum = compute_and_smooth_power_spectrum(
                ground_truth[:, i], smoothing_sigma
            )
            ax_ps.plot(
                spectrum[:lim_pse], label="Ground truth",
                linewidth=2.5, color="#2C3E50", alpha=0.5,
            )
        generated = compute_and_smooth_power_spectrum(
            prediction[:, i], smoothing_sigma
        )
        ax_ps.plot(
            generated[:lim_pse], label="DynaBase",
            linewidth=2.5, color="#FF4242", alpha=0.9,
        )
        if i == 2:
            ax_ps.set_xlabel("Frequency", fontsize=16)
        ax_ps.set_yscale("log")
        ax_ps.grid(True, alpha=0.3)
        ax_ps.tick_params(axis="both", which="major", labelsize=12)

    plt.tight_layout()
    return fig


def plot_2D_attractor(context, prediction, alpha=None):
    """Plot a 2D attractor. ``context`` and ``prediction`` each have shape ``(T, 2)``."""
    context = _as_plot_array(context)
    prediction = _as_plot_array(prediction)

    plt.style.use("seaborn-v0_8-whitegrid")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Helvetica"]
    plt.rcParams.update({"font.size": 14})

    fig = plt.figure(figsize=(6, 6))
    plt.plot(
        context[:, 0], context[:, 1],
        linewidth=4, color="#2C3E50", alpha=0.9, label="Context",
    )
    label = "DynaBase" if alpha is None else f"DynaBase $\\alpha={float(alpha):0.4f}$"
    plt.plot(
        prediction[:, 0], prediction[:, 1],
        linewidth=4, color="#FF4242", alpha=0.9, label=label,
    )
    plt.xlabel("X", fontsize=16)
    plt.ylabel("Y", fontsize=16)
    plt.legend(fontsize=12, loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tick_params(axis="both", which="major", labelsize=12)
    plt.tight_layout()
    return fig


def _series_column(series):
    series = np.asarray(series)
    return np.ravel(series[:, 0] if series.ndim > 1 else series)


def _draw_series(ax, context, forecast, truth, horizon, lw):
    context = _series_column(_as_plot_array(context))
    forecast = _series_column(_as_plot_array(forecast))
    if horizon is not None:
        forecast = forecast[:int(horizon)]
    if truth is not None:
        truth = _series_column(_as_plot_array(truth))
    ax.axvline(0, color="0.8", lw=1, zorder=1)
    ax.plot(np.arange(-context.size, 0), context, color="#2C3E50", lw=lw, zorder=2)
    if truth is not None:
        shown = min(forecast.size, truth.size)
        ax.plot(
            np.arange(shown), truth[:shown],
            color="#2C3E50", lw=lw, alpha=0.45, zorder=2,
        )
    ax.plot(np.arange(forecast.size), forecast, color="#FF4242", lw=lw, zorder=5)
    return truth is not None


def _forecast_legend(drawn_truth):
    handles = [plt.Line2D([0], [0], color="#2C3E50", lw=2, label="Context")]
    if drawn_truth:
        handles.append(plt.Line2D(
            [0], [0], color="#2C3E50", lw=2, alpha=0.45, label="Ground truth",
        ))
    handles.append(plt.Line2D([0], [0], color="#FF4242", lw=2, label="DynaBase"))
    return handles


def plot_time_series(context, forecast, ground_truth=None, horizon=None, name=None):
    """Plot one context and forecast.

    ``context`` and ``forecast`` are ``(T,)`` or ``(T, N)``. Optional
    ``ground_truth`` matches that shape. ``horizon`` is the plotted forecast
    length. Default ``None`` keeps the full horizon. ``name`` labels the y-axis.
    """
    plt.style.use("seaborn-v0_8-whitegrid")
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Helvetica"]
    plt.rcParams.update({"font.size": 14})

    fig, ax = plt.subplots(figsize=(10, 2.5), dpi=300)
    drawn_truth = _draw_series(ax, context, forecast, ground_truth, horizon, 2.2)
    ax.tick_params(axis="both", labelsize=12, pad=2)
    if name is not None:
        ax.set_ylabel(name, fontsize=14)
    ax.set_xlabel("Time", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(
        handles=_forecast_legend(drawn_truth), loc="upper center",
        ncol=3 if drawn_truth else 2, frameon=False, fontsize=12,
        bbox_to_anchor=(0.5, 1.5),
    )
    fig.tight_layout()
    return fig


def plot_time_series_multiple(
    contexts, forecasts, ground_truths=None, horizons=None, names=None,
):
    """Plot contexts and forecasts in one column of narrow panels.

    ``contexts`` and ``forecasts`` are lists of ``(T,)`` or ``(T, N)``.
    Optional ``ground_truths`` and ``names`` are lists of the same length.
    ``horizons`` is the plotted length of each forecast. Default ``None``
    keeps the full horizon.
    """
    n = len(contexts)
    if len(forecasts) != n:
        raise ValueError("contexts and forecasts must have the same length")
    if horizons is None:
        horizons = [None] * n
    elif len(horizons) != n:
        raise ValueError("horizons must have one entry per series")
    if ground_truths is None:
        truths = [None] * n
    else:
        if len(ground_truths) != n:
            raise ValueError("ground_truths must have one entry per series")
        truths = list(ground_truths)
    names = [None] * n if names is None else list(names)

    fig, axes = plt.subplots(n, 1, figsize=(10, 0.8 * n), squeeze=False, dpi=300)
    drawn_truth = False
    rows = zip(axes[:, 0], contexts, forecasts, truths, horizons, names)
    for ax, context, forecast, truth, horizon, name in rows:
        drawn_truth |= _draw_series(ax, context, forecast, truth, horizon, 1.6)
        ax.tick_params(axis="both", labelsize=7, pad=1)
        if name is not None:
            for before, after in (
                (" (Press.)", "\n(Press.)"),
                (" (Temp.)", "\n(Temp.)"),
                ("Cloud Requests", "Cloud\nRequests"),
                ("Human fMRI", "Human\nfMRI"),
                ("Human EEG", "Human\nEEG"),
            ):
                name = name.replace(before, after)
            ax.set_ylabel(name, fontweight="bold", fontsize=10)
    handles = _forecast_legend(drawn_truth)
    fig.legend(
        handles=handles, loc="upper center", ncol=len(handles),
        frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.03),
    )
    fig.supxlabel("Time", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.subplots_adjust(hspace=0.3, bottom=0.08)
    fig.align_ylabels(axes[:, 0])
    return fig


def plot_time_series_covariates(
    context,
    prediction,
    ground_truth=None,
    covariates=None,
    lim=1000,
    target_name=None,
    covariate_names=None,
    samples_per_day=None,
):
    """Plot a forecast above the covariates that drive it.

    ``context`` is ``(L, N)`` and ``prediction`` is ``(horizon, N)``.
    ``covariates`` covers both, ``(L + horizon, N_cov)``. ``lim`` is the
    number of forecast steps drawn. ``samples_per_day`` labels the axis in
    days; the default labels it in time steps.
    """
    def _np(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    context, prediction = _np(context), _np(prediction)
    if ground_truth is not None:
        ground_truth = _np(ground_truth)
    if covariates is not None:
        covariates = _np(covariates)
        if covariates.ndim == 1:
            covariates = covariates[:, None]

    plt.style.use("seaborn-v0_8-whitegrid")
    matplotlib.rcParams.update({"font.size": 14})
    n_context = context.shape[0]
    lim = min(lim, prediction.shape[0])
    if samples_per_day is None:
        context_time = np.arange(n_context)
        forecast_time = n_context + np.arange(lim)
        split_time = n_context
        cov_time = np.arange(n_context + lim)
    else:
        context_time = 1 + np.arange(n_context) / samples_per_day
        forecast_time = 1 + (n_context + np.arange(lim)) / samples_per_day
        split_time = 1 + n_context / samples_per_day
        cov_time = 1 + np.arange(n_context + lim) / samples_per_day

    fig, axs = plt.subplots(
        2, 1, figsize=(8, 3), sharex=True, height_ratios=[1.5, 1],
        gridspec_kw={"hspace": 0.2}, dpi=200,
    )
    for ax in axs:
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_yticks([])

    ax = axs[0]
    if ground_truth is not None:
        ax.plot(
            forecast_time, ground_truth[:lim, 0], color="#2C3E50",
            linewidth=1.5, alpha=0.5, label="Ground Truth",
        )
    ax.plot(
        context_time, context[:, 0], color="#2C3E50",
        linewidth=1.5, alpha=0.9, label="Context",
    )
    ax.plot(
        forecast_time, prediction[:lim, 0], color="#FF4242",
        linewidth=1.5, alpha=0.9, label="DynaBase",
    )
    ax.axvline(split_time, color="k", linewidth=2, linestyle="--", alpha=0.7, zorder=10)
    ax.set_ylabel(target_name or "Value", fontsize=12)
    ax.grid(True, alpha=0.3)

    ax_cov = axs[1]
    cov_colors = ["#2E8B57", "#9370DB", "#C71585", "#8B4513"]
    if covariates is not None:
        for i in range(covariates.shape[1]):
            if covariate_names is not None and i < len(covariate_names):
                label = covariate_names[i]
            elif covariates.shape[1] == 1:
                label = "Covariate"
            else:
                label = f"Covariate {i + 1}"
            ax_cov.plot(
                cov_time, covariates[:n_context + lim, i],
                color=cov_colors[i % len(cov_colors)], linewidth=2.0, alpha=0.9,
                label=label,
            )
    ax_cov.axvline(split_time, color="k", linewidth=2, linestyle="--", alpha=0.7, zorder=10)
    if covariate_names:
        if len(covariate_names) > 1:
            name = "\n".join(covariate_names)
        else:
            name = covariate_names[0]
        ax_cov.set_ylabel(name, fontsize=12)
    else:
        ax_cov.set_ylabel("Covariate", fontsize=10)
    if samples_per_day is None:
        ax_cov.set_xlabel("Time", fontsize=12)
    else:
        span_days = (n_context + lim - 1) / samples_per_day
        day_step = 1
        for candidate in (1, 2, 5, 7, 10, 14, 30):
            if span_days / candidate <= 9:
                day_step = candidate
                break
        day_ticks = np.arange(1, 1 + span_days + 1e-9, day_step)
        ax_cov.set_xticks(day_ticks)
        ax_cov.set_xticklabels([str(int(round(day))) for day in day_ticks])
        ax_cov.set_xlabel("Day", fontsize=12)
    ax_cov.tick_params(axis="x", labelsize=11, length=3, colors="#333333")
    axs[0].tick_params(axis="x", labelbottom=False)
    ax_cov.grid(True, alpha=0.3)

    handles, labels, seen = [], [], set()
    for panel in axs:
        for handle, label in zip(*panel.get_legend_handles_labels()):
            if label not in seen:
                seen.add(label)
                handles.append(handle)
                labels.append(label)
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
        ncol=len(handles), frameon=False, fontsize=9,
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.16, top=0.86, hspace=0.2)
    return fig
