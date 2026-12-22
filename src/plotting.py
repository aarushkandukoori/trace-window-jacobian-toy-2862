"""Figure for the toy demo (synthetic data).

Toy illustration on synthetic data. Uses matplotlib (Agg backend) when it is
installed. If matplotlib is missing or fails, a tiny standard-library PNG
writer draws a plainer version of the same two panels, so the demo always
produces results/figure.png.
"""

from tinypng import draw_fallback

TITLE = "Synthetic data (toy): trace window length vs local Jacobian quality"


def _draw_matplotlib(path, windows, curves, refs, d):
    """Two log-log panels, black and white friendly, 900 x 576 px at dpi 120."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    styles = [dict(color="black", linestyle="-", marker="s",
                   markerfacecolor="black"),
              dict(color="0.45", linestyle="--", marker="o",
                   markerfacecolor="white")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.8), dpi=120)
    for (label, errs, ratios), st, ref in zip(curves, styles, refs):
        ax1.plot(windows, errs, label=label, **st)
        ax2.plot(windows, ratios, label=label, **st)
        ax2.axhline(ref, color=st["color"], linestyle=":", linewidth=1.2)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axvline(d + 1, color="0.6", linestyle=":", linewidth=1)
        ax.set_xticks(windows)
        ax.set_xticklabels([str(w) for w in windows], fontsize=8)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("window W (last W evaluations of the trace)", fontsize=8)
    ax1.set_ylabel("median relative Jacobian error", fontsize=8)
    ax2.set_ylabel("median f(after step) / f(before)", fontsize=8)
    ax1.set_title("Jacobian fit quality (dotted vertical: W = d+1)",
                  fontsize=8)
    ax2.set_title("Damped Gauss-Newton step from the fit\n"
                  "(dotted horizontal: same step with exact Jacobian)",
                  fontsize=8)
    ax1.legend(fontsize=8)
    fig.suptitle(TITLE, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figure(path, windows, curves, refs, d):
    """Write the figure. Returns a short string naming the backend used."""
    try:
        _draw_matplotlib(path, windows, curves, refs, d)
        return "matplotlib"
    except Exception:
        draw_fallback(path, windows, curves, refs, d, TITLE)
        return "built-in PNG fallback (matplotlib not available)"
