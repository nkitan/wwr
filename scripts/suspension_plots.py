"""Optional matplotlib geometry plots for the suspension force solvers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def plot_reaction_geometry(
    hardpoints: Mapping[str, Sequence[float]] | None = None,
    *,
    output_path: str | None = None,
    show: bool = False,
) -> None:
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError("matplotlib is required for plotting; install it or omit --plot/--output") from exc

    if output_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from wwr_core.suspension import DEFAULT_HARDPOINTS

    points = DEFAULT_HARDPOINTS if hardpoints is None else hardpoints
    fig, axes = plt.subplots(ncols=3, figsize=(15, 5))
    ax0, ax1, ax2 = axes
    segments = (
        ("K", "A", "r", "$R_K$"),
        ("G", "A", "r", "$R_G$"),
        ("D", "B", "b", "$R_D$"),
        ("E", "B", "b", "$R_E$"),
        ("H", "Q", "g", "$R_H$"),
        ("J", "I", "purple", "$R_J$"),
    )

    for start_name, end_name, color, label in segments:
        p1 = points[start_name]
        p2 = points[end_name]
        x = [p1[0], p2[0]]
        y = [p1[1], p2[1]]
        z = [p1[2], p2[2]]
        ax0.plot(x, [-v for v in y], color=color, label=label)
        ax1.plot(x, z, color=color, label=label)
        ax2.plot(y, z, color=color, label=label)
        ax0.scatter(x, [-v for v in y], color="k")
        ax1.scatter(x, z, color="k")
        ax2.scatter(y, z, color="k")

    ax0.set_title("upper view")
    ax1.set_title("lateral view")
    ax2.set_title("front view")
    for ax in axes:
        ax.set_aspect("equal")
    ax2.legend()
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
    if show:
        plt.show()
