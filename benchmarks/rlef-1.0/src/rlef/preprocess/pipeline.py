"""mu(E) -> normalization -> objective background/range selection -> chi(k), chi(R)."""

from dataclasses import replace
import numpy as np
from larch import Group
from larch.xafs import pre_edge, autobk
from .krange import auto_kmax, propose_rmax, transform
from ..fitting.model import PathGroup, FitModel
from .diagnostic import DiagnosticFitProblem


def prepare_raw(data, e0=None, *, allow_short_preedge=False):
    g = Group(
        energy=np.asarray(data["energy"], float).copy(),
        mu=np.asarray(data["mu"], float).copy(),
    )
    # Fit both baselines and retain a separate flattened spectrum. AUTOBK
    # continues to use raw mu and the pre/post-edge-derived edge step.
    pre_edge(g, e0=e0, npre=1, make_flat=True)
    if not np.isfinite(g.edge_step) or g.edge_step <= 0:
        raise ValueError(
            "No positive absorption edge step; check signal/edge and input units."
        )
    if g.energy[-1] - g.e0 < 100:
        raise ValueError("Insufficient pre-edge/post-edge coverage.")
    g.ref_preprocessing_warnings = []
    g.ref_pre_edge_degree = 1
    if g.e0 - g.energy[0] < 30:
        if not allow_short_preedge or g.e0 - g.energy[0] < 10:
            raise ValueError("Insufficient pre-edge/post-edge coverage.")
        # Explicit opt-in for exploratory processing. Do not invent pre-edge
        # observations or move E0 to make the coverage check pass.
        pre_edge(g, e0=g.e0, npre=0, make_flat=True)
        g.ref_pre_edge_degree = 0
        g.ref_preprocessing_warnings.append(
            f"Exploratory normalization: only {g.e0-g.energy[0]:.2f} eV of pre-edge "
            "coverage (<30 eV); constant pre-edge baseline. Absolute amplitudes "
            "and coordination numbers require validation with a longer scan."
        )
    if not all(
        np.isfinite(getattr(g, name)).all()
        for name in ("pre_edge", "post_edge", "norm", "flat")
    ):
        raise ValueError(
            "Pre/post-edge normalization or flattening produced nonfinite values."
        )
    return g


def normalization_details(group):
    """Record actual Larch fit windows, rather than absent top-level fields."""
    details = group.pre_edge_details
    pre = [float(details.pre1), float(details.pre2)]
    post = [float(details.norm1), float(details.norm2)]
    return dict(
        method="Larch pre_edge with make_flat=True",
        e0_eV=float(group.e0),
        edge_step=float(group.edge_step),
        pre_edge_range_relative_eV=pre,
        post_edge_range_relative_eV=post,
        pre_edge_range_eV=[group.e0 + x for x in pre],
        post_edge_range_eV=[group.e0 + x for x in post],
        # Larch 2025.3 omits npre from its return dictionary; prepare_raw
        # explicitly requests a linear pre-edge fit in every call.
        pre_edge_degree=int(getattr(group, "ref_pre_edge_degree", 1)),
        warnings=list(getattr(group, "ref_preprocessing_warnings", [])),
        post_edge_degree=int(details.nnorm),
        norm_definition="(mu - pre_edge) / edge_step",
        flat_definition="norm with the post-minus-pre polynomial trend removed above E0, anchored at E0; pre-edge norm is retained",
        plotted_normalization="flat",
        autobk_input="original mu(E), with the pre/post-edge-derived edge_step",
    )


def full_display_curve(group):
    """Extend display to the last observation using the selected background.

    AUTOBK truncates its chi(k) grid at its optimization endpoint and fills
    chie with zeros afterwards. Evaluate its *same* fitted background spline
    at the remaining measured energies instead. The objective data stay intact.
    """
    from scipy.interpolate import splev

    details = group.autobk_details
    raw_k = np.asarray(details.kraw)
    extra = raw_k > group.k[-1] + 1e-10
    background = splev(raw_k[extra], (details.knots, details.coefs, details.order))
    extra_chi = (group.mu[details.iek0 :][extra] - background) / group.edge_step
    display_k = np.concatenate((group.k, raw_k[extra]))
    display_chi = np.concatenate((group.chi, extra_chi))
    if not np.isfinite(display_chi).all():
        raise ValueError(
            "Selected background cannot be extended to the full measured k range."
        )
    return display_k, display_chi


def run_preprocess(
    data, raw, model, settings, fixed_kmin=None, fixed_kmax=None, fixed_rmax=None,
    *, allow_short_preedge=False
):
    g0 = prepare_raw(data, raw.e0, allow_short_preedge=allow_short_preedge)
    autobk(g0, rbkg=1.0, kweight=2)
    km = auto_kmax(g0, settings)
    kmax = km["kmax"] if fixed_kmax is None else float(fixed_kmax)
    if kmax > g0.k[-1] or kmax <= min(settings.kmin_candidates) + 3:
        raise ValueError("Requested kmax is outside usable data coverage.")
    # First-region diagnostic combines nearby SS paths from ALL absorbing sites.
    nearest = min(g.reff for g in model.groups if g.kind == "SS")
    first_paths = [
        p
        for group in model.groups
        if group.kind == "SS"
        for p in group.paths
        if p.reff <= nearest + 0.45
    ]
    diagnostic = FitModel(
        model.cif,
        model.absorber,
        model.edge,
        model.edge_energy,
        [PathGroup("first_region", first_paths, "SS", ())],
        model.sites,
    )
    diagnostic_rmax = min(nearest + 0.25, 3.3)
    diag_settings = replace(
        settings,
        rl=replace(settings.rl, n_starts=8, polish_steps=15),
        max_nfev=250,
        physics=replace(settings.physics, diagnostic=True, calibrate_s02=False),
    )
    trials, best = [], None
    for rbkg in settings.rbkg_candidates:
        g = prepare_raw(data, raw.e0, allow_short_preedge=allow_short_preedge)
        autobk(g, rbkg=rbkg, kweight=2, kmax=kmax)
        kmins = [fixed_kmin] if fixed_kmin is not None else settings.kmin_candidates
        for kmin in kmins:
            trial = dict(rbkg=float(rbkg), kmin=float(kmin))
            try:
                problem = DiagnosticFitProblem(
                    g, diagnostic, diag_settings, kmin, kmax, diagnostic_rmax
                )
                candidate = problem.screen((0,))
                final, out, _ = problem.fit_larch(candidate)
                if not out.success:
                    raise ValueError(str(out.message))
                trial["r"] = final.r
                # Mild information-loss penalty resolves near ties toward wider data.
                trial["score"] = final.r * (
                    1 + 0.04 * max(0, kmin - min(settings.kmin_candidates))
                )
                if best is None or trial["score"] < best[0]:
                    best = trial["score"], g, float(kmin), float(rbkg)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                trial["error"] = str(exc)
            trials.append(trial)
    if best is None:
        raise ValueError(f"All preprocessing diagnostic fits failed: {trials}")
    _, g, kmin, rbkg = best
    # Recheck noise after the selected background; never extend beyond initial choice.
    final_noise = auto_kmax(g, settings)
    if fixed_kmax is None:
        kmax = min(kmax, final_noise["kmax"])
    if kmax - kmin < 3:
        raise ValueError("Selected background leaves insufficient usable k range.")
    rmax, peaks = propose_rmax(g, settings, kmin, kmax)
    if fixed_rmax is not None:
        rmax = float(fixed_rmax)
    if not settings.rmin < rmax <= settings.rmax_cap:
        raise ValueError("Requested R window exceeds configured bounds.")
    ft = transform(g, kmin, kmax, settings.dk)
    for attr in ("r", "chir", "chir_mag", "chir_re", "chir_im"):
        setattr(g, attr, getattr(ft, attr))
    g.display_k, g.display_chi = full_display_curve(g)
    print(
        f"[preprocess] E0={g.e0:.2f}, rbkg={rbkg:.2f}, k=[{kmin:.2f},{kmax:.2f}], R=[{settings.rmin:.2f},{rmax:.2f}]",
        flush=True,
    )
    return dict(
        group=g,
        kmin=kmin,
        kmax=kmax,
        rbkg=rbkg,
        rmax=rmax,
        e0=float(g.e0),
        normalization=normalization_details(g),
        diagnostic_rmax=diagnostic_rmax,
        trials=trials,
        noise=final_noise,
        peaks=peaks,
    )
