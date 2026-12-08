"""Publication exports from saved data, without modifying global plot settings.

The displayed R range is always 0–6 Å. Shading denotes the actual objective
window; displaying a curve outside that window never extends the fit.
"""

from contextlib import contextmanager
from pathlib import Path
import json
import numpy as np

from .options import PlotOptions
from .results import FitResult, load_result

DATA_COLOR = "#222222"
MODEL_COLOR = "#C54431"
WINDOW_COLOR = "#DFEAF3"
K_LABEL = r"$k$ (Å$^{-1}$)"
R_LABEL = r"$R$ (Å)"


@contextmanager
def publication_style(options=None):
    import matplotlib as mpl

    options = options or PlotOptions()
    options.validate()
    with mpl.rc_context(
        {
            "font.family": options.font_family,
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.titleweight": "normal",
            "figure.labelweight": "normal",
            "figure.titleweight": "normal",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "axes.formatter.use_mathtext": True,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "legend.handlelength": 1.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "lines.linewidth": 1.15,
            "mathtext.fontset": "custom",
            "mathtext.rm": options.font_family,
            "mathtext.it": options.font_family + ":italic",
            "mathtext.bf": options.font_family,
            "mathtext.bfit": options.font_family + ":italic",
            "mathtext.fallback": None,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.use14corefonts": False,
            "svg.fonttype": "none",
            "text.usetex": False,
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "path.simplify": False,
        }
    ):
        yield options


def _figure(width, height, nrows=1, ncols=2):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(nrows, ncols, squeeze=False)


def _save(fig, folder, name, options):
    from matplotlib.text import Text

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for text in fig.findobj(match=Text):
        text.set_fontweight("normal")
    paths = []
    # HTML reports always have a PNG preview, even for a vector-only request.
    for fmt in dict.fromkeys((*options.formats, "png")):
        path = folder / f"{name}.{fmt}"
        fig.savefig(path, dpi=options.dpi, format=fmt)
        paths.append(path)
    fig.clear()
    return paths


def _pair(ax, x, data, model, window, xlim, xlabel, ylabel, panel=None):
    from matplotlib.patches import Patch

    ax.axvspan(*window, facecolor=WINDOW_COLOR, edgecolor="none", zorder=0)
    (exp_line,) = ax.plot(x, data, color=DATA_COLOR, label="Exp", zorder=2)
    (fit_line,) = ax.plot(
        x, model, color=MODEL_COLOR, linestyle="--", label="Fit", zorder=3
    )
    ax.set(xlim=xlim, xlabel=xlabel, ylabel=ylabel)
    ax.grid(False, which="both")
    ax.legend(
        handles=[
            exp_line,
            fit_line,
            Patch(
                facecolor=WINDOW_COLOR,
                edgecolor="#53616D",
                linewidth=0.5,
                label="Fit window",
            ),
        ],
        loc="upper right",
        frameon=False,
    )
    if panel:
        ax.set_title(panel, loc="left", fontweight="normal")
    ax.margins(y=0.15)


def _ylabel(kw, component):
    # FT integral adds one inverse-length power to weighted chi(k).
    symbol = {
        "mag": r"|\chi(R)|",
        "real": r"\mathrm{Re}\,\chi(R)",
        "imag": r"\mathrm{Im}\,\chi(R)",
    }[component]
    return rf"${symbol}$ (Å$^{{-{kw + 1}}}$)"


def full_transform(k, chi, window, kw, dk):
    """Same physical FT as FEFFIT, retaining all bins from 0 through 6 Å."""
    from larch.xafs.xafsft import ftwindow, xftf_fast
    from ._engine.constants import KSTEP, NFFT, RSTEP

    k = np.asarray(k)
    np.testing.assert_allclose(k, np.arange(len(k)) * KSTEP, atol=1e-10)
    weight = ftwindow(
        KSTEP * np.arange(NFFT),
        xmin=window["kmin"],
        xmax=window["kmax"],
        dx=dk,
        window="hanning",
    )[: len(k)]
    chir = xftf_fast(chi * weight * k**kw, nfft=NFFT, kstep=KSTEP)
    r = RSTEP * np.arange(len(chir))
    mask = r <= 6
    return r[mask], chir[mask]


def plot_result(result, *, output_dir=None, options=None) -> list[Path]:
    """Save k/R panels, all fitted k weights and R magnitude/real/imaginary.

    Returns file paths. Original k measurements are displayed over their full
    extent. R transforms use the fitted k window; R axes stay exactly 0–6 Å.
    """
    if not isinstance(result, FitResult):
        result = load_result(result)
    out = Path(output_dir).resolve() if output_dir else result.output_dir
    data = result.data
    window = data["fit_window"]
    with np.load(result.output_dir / "fit_curves.npz") as saved:
        arrays = {k: saved[k] for k in saved.files}
    weights = window["kweights"]
    dk = data["manifest"]["settings"]["dk"]
    # Also support replotting older saved fits with only their cropped R arrays.
    for kw in weights:
        if f"r_full_kw{kw}" not in arrays:
            r, d = full_transform(arrays["k"], arrays["data_chi"], window, kw, dk)
            _, m = full_transform(arrays["k"], arrays["model_chi"], window, kw, dk)
            arrays.update(
                {
                    f"r_full_kw{kw}": r,
                    f"data_R_full_kw{kw}": d,
                    f"model_R_full_kw{kw}": m,
                }
            )
    k = arrays["k"]
    display_k = arrays.get("k_observed", k)
    display_data = arrays.get("chi_observed", arrays["data_chi"])
    display_model = arrays.get("model_observed", arrays["model_chi"])
    kspan, rspan = (window["kmin"], window["kmax"]), (window["rmin"], window["rmax"])
    kextent = (float(display_k.min()), float(display_k.max()))
    kw = 2 if 2 in weights else weights[0]
    paths = []
    with publication_style(options) as style:

        def kpanel(ax, weight, tag):
            _pair(
                ax,
                display_k,
                display_k**weight * display_data,
                display_k**weight * display_model,
                kspan,
                kextent,
                K_LABEL,
                rf"$k^{weight}\chi(k)$ (Å$^{{-{weight}}}$)",
                tag,
            )

        def rpanel(ax, weight, component, tag):
            operation = {"mag": np.abs, "real": np.real, "imag": np.imag}[component]
            _pair(
                ax,
                arrays[f"r_full_kw{weight}"],
                operation(arrays[f"data_R_full_kw{weight}"]),
                operation(arrays[f"model_R_full_kw{weight}"]),
                rspan,
                (0, 6),
                R_LABEL,
                _ylabel(weight, component),
                tag,
            )
            ax.set_xticks(range(7))

        fig, axs = _figure(style.width, 2.8)
        kpanel(axs[0, 0], kw, "(a)")
        rpanel(axs[0, 1], kw, "mag", "(b)")
        paths += _save(fig, out, "fitting", style)

        fig, axs = _figure(style.width, 5.3, 2, 2)
        kpanel(axs[0, 0], kw, "(a)")
        for ax, component, tag in zip(
            [axs[0, 1], axs[1, 0], axs[1, 1]],
            ("mag", "real", "imag"),
            ("(b)", "(c)", "(d)"),
        ):
            rpanel(ax, kw, component, tag)
        paths += _save(fig, out, "fitting_R", style)

        fig, axs = _figure(style.width, 2.65 * len(weights), len(weights), 2)
        for i, weight in enumerate(weights):
            kpanel(axs[i, 0], weight, f"({chr(97+2*i)})")
            rpanel(axs[i, 1], weight, "mag", f"({chr(98+2*i)})")
        paths += _save(fig, out, "fitting_all_weights", style)
        from matplotlib.font_manager import findfont

        metadata = dict(
            font_family=style.font_family,
            font_file=findfont(style.font_family, fallback_to_default=False),
            png_dpi=style.dpi,
            formats=list(dict.fromkeys((*style.formats, "png"))),
            display_k=kextent,
            display_R=[0, 6],
            fit_window=window,
            grid=False,
            legend_frame=False,
            experimental_label="Exp",
            fit_label="Fit",
            fit_linestyle="--",
            fit_window_legend_edgewidth_pt=0.5,
            pdf_fonttype=42,
            phase_correction=False,
            R_transform_k_window=list(kspan),
            R_transform_dk=dk,
            R_transform_window="hanning",
            background_display_extrapolated_after_k=float(k[-1]),
            note="Shaded intervals define the fit. The full measured k extent is shown; the selected AUTOBK background spline is extended beyond its optimization endpoint for display only. Model curves outside the fitting window are predictions; R is not phase corrected.",
        )
        (out / "figure_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
    return paths


def plot_preprocessing(pp, outdir, rmin, options=None):
    g = pp["group"]
    with publication_style(options) as style:
        fig, axs = _figure(style.width, 5.3, 2, 2)
        ax = axs[0, 0]
        ax.plot(g.energy, g.mu, color=DATA_COLOR, label="Exp")
        ax.plot(
            g.energy, g.pre_edge, color="#35709C", linestyle="--", label="Pre-edge fit"
        )
        ax.plot(
            g.energy,
            g.post_edge,
            color=MODEL_COLOR,
            linestyle="--",
            label="Post-edge fit",
        )
        ax.set(xlabel="Energy (eV)", ylabel=r"$\mu(E)$ (a.u.)")
        ax.legend(frameon=False)
        axs[0, 1].plot(g.energy, g.flat, color=DATA_COLOR, label="Exp")
        axs[0, 1].set(xlabel="Energy (eV)", ylabel="Flattened normalized absorption")
        ax = axs[1, 0]
        ax.axvspan(pp["kmin"], pp["kmax"], facecolor=WINDOW_COLOR, edgecolor="none")
        ax.plot(g.display_k, g.display_k**2 * g.display_chi, color=DATA_COLOR)
        ax.set(
            xlim=(g.display_k.min(), g.display_k.max()),
            xlabel=K_LABEL,
            ylabel=r"$k^2\chi(k)$ (Å$^{-2}$)",
        )
        ax = axs[1, 1]
        mask = g.r <= 6
        ax.axvspan(rmin, pp["rmax"], facecolor=WINDOW_COLOR, edgecolor="none")
        ax.plot(g.r[mask], g.chir_mag[mask], color=DATA_COLOR)
        ax.set(xlim=(0, 6), xlabel=R_LABEL, ylabel=_ylabel(2, "mag"))
        for i, ax in enumerate(axs.flat):
            ax.set_title(f"({chr(97+i)})", loc="left", fontweight="normal")
            ax.grid(False, which="both")
        return _save(fig, outdir, "preprocessing", style)


def save_overview(root, rows, options=None):
    """Same 0–6 Å axes and styling for every sample, with true fit shading."""
    with publication_style(options) as style:
        fig, axes = _figure(
            style.width, 2.4 * ((len(rows) + 1) // 2), (len(rows) + 1) // 2, 2
        )
        for i, (ax, row) in enumerate(zip(axes.flat, rows)):
            folder = Path(row["outdir"])
            if not (folder / "fit_curves.npz").exists():
                ax.text(
                    0.1, 0.5, row["sample"] + ": no fit curves", transform=ax.transAxes
                )
                continue
            result = load_result(folder)
            w = result.data["fit_window"]
            kw = 2 if 2 in w["kweights"] else w["kweights"][0]
            with np.load(folder / "fit_curves.npz") as a:
                r, d, m = (
                    a[f"r_full_kw{kw}"],
                    a[f"data_R_full_kw{kw}"],
                    a[f"model_R_full_kw{kw}"],
                )
            _pair(
                ax,
                r,
                np.abs(d),
                np.abs(m),
                (w["rmin"], w["rmax"]),
                (0, 6),
                R_LABEL,
                _ylabel(kw, "mag"),
                f"({chr(97+i)}) {row['sample']}",
            )
            ax.set_xticks(range(7))
        for ax in list(axes.flat)[len(rows) :]:
            ax.set_visible(False)
        _save(fig, root, "overview_R", style)
    index = root / "index.html"
    if index.exists():
        page = index.read_text(encoding="utf-8")
        page += '<p>R axes: 0–6 Å, without phase correction. Shading: actual fit window.</p><p><a href="overview_R.pdf">Vector PDF</a></p><img src="overview_R.png" style="max-width:100%">'
        index.write_text(page, encoding="utf-8")
