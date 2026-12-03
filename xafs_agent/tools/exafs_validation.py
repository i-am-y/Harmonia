"""Deterministic physics gate for EXAFS fit results (Layer 2).

A low R-factor does NOT mean a fit is good. Real examples from the project's
own baseline grid over 12 reference samples:

    Fe2O3   rmin too high   R-factor 0.106   but N1 = -2.0     (negative CN)
    NiO     rmin too high   R-factor 0.004   but R1 = 2.943 A  (+41% vs CIF)
    Zn foil shell1, kw=3    R-factor 0.029   but N1 = 216.6    (absurd CN)

Before this module existed, these judgements lived as prose thresholds inside
the EXAFS Analyst's system prompt ("R-factor < 0.02: good fit; sigma2 > 0.02 is
suspicious; ..."), which means an LLM had to remember and apply arithmetic to
decide whether its own fit was trustworthy. That is exactly the kind of check
that should not be probabilistic: the same numbers must always produce the same
verdict. So the thresholds live here, in code, and the agent's job is reduced to
calling the tool and obeying the verdict.

The gate deliberately separates two failure kinds, because collapsing them
loses information the report needs:

    hard  — the fit is unusable (negative CN, S0^2 of 30, R > 0.05).
            The agent must retry with a different window, not report.
    soft  — the fit is usable but a quantity sits outside its comfortable range
            and must be reported WITH a caveat. The commonest genuine case is a
            sigma2 that comes out too small because S0^2 and sigma2 are
            correlated and a split first shell shares one sigma2 (hematite
            Fe-O 3@1.944 + 3@2.114 does exactly this).
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from uuid import uuid4
from collections import OrderedDict

from langchain.tools import tool
from pydantic import BaseModel, Field
from .fit_integrity import (GATE_VERSION, finite, input_failures,
                            identifiability_warnings)

# --------------------------------------------------------------------------
# Thresholds. Calibrated against 144 real feffit runs over 12 reference
# samples (6 metal foils + 6 oxides); see sft_data/scripts/quality_gate.py for
# the calibration harness.
# --------------------------------------------------------------------------
MAX_ABS_DR_PCT = 3.0             # |R_fit - R_cif| / R_cif, percent
MAX_ABS_DR_ANGSTROM = 0.10       # |delta_R| reported by feffit
SIGMA2_RANGE = (0.0015, 0.030)   # A^2, physical Debye-Waller window at RT
SIGMA2_SOFT_FLOOR = 0.0006       # below this it is not physical at all
CN_RATIO_RANGE = (0.35, 2.2)     # N_fit / N_crystal, hard bounds
CN_QUANTITATIVE_BAND = (0.75, 1.25)  # outside this, stop implying a measurement
MERGE_TOL_ANGSTROM = 0.05        # paths this close are one physical shell
DE0_MAX_EV = 12.0
S02_RANGE = (0.5, 1.3)
RF_GOOD = 0.02
RF_ACCEPTABLE = 0.05
# Nyquist / Stern information content: N_ind = 2*dk*dR/pi + 1. A fit with fewer
# independent points than floated variables is under-determined no matter how
# good the R-factor looks; below 1.5x the uncertainties are optimistic.
NIND_HARD_RATIO = 1.0
NIND_SOFT_RATIO = 1.5

# A wide rmax can drag 20+ FEFF paths into the window, and a badly broken fit
# then trips several checks on every one of them — the raw list runs to ~75
# entries, which is useless in a prompt and drowns the one reason that actually
# matters. Report the first few of each kind and say how many were suppressed.
MAX_REPORTED_FAILURES = 8

# Bounded cache so the agent can validate by fit_id instead of pasting the
# whole fit JSON back into a tool call (cheaper, and it cannot mis-transcribe
# a number on the way).
_FIT_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_FIT_CACHE_MAX = 32
_FIT_CACHE_LOCK = threading.Lock()


def remember_fit(fit: dict) -> str:
    """Store a fit result and return a short deterministic id for it.

    The id is a hash of the content, not a counter, so re-running an identical
    fit yields an identical id — keeps the tool output reproducible.
    """
    blob = json.dumps(fit, sort_keys=True, ensure_ascii=False, default=str)
    fit_id = "fit_" + hashlib.sha1(blob.encode("utf-8")).hexdigest()[:10]
    with _FIT_CACHE_LOCK:
        _FIT_CACHE[fit_id] = fit
        _FIT_CACHE.move_to_end(fit_id)
        while len(_FIT_CACHE) > _FIT_CACHE_MAX:
            _FIT_CACHE.popitem(last=False)
    from ..operations.runtime import CURRENT_RUN
    session = CURRENT_RUN.get()
    if session: session.remember_fit(fit_id, fit)
    return fit_id


def recall_fit(fit_id: str) -> dict | None:
    from ..operations.runtime import CURRENT_RUN
    session = CURRENT_RUN.get()
    if session:
        return session.recall_fit(fit_id)
    with _FIT_CACHE_LOCK:
        return _FIT_CACHE.get(fit_id)


# --------------------------------------------------------------------------
# Physics helpers
# --------------------------------------------------------------------------
def n_independent(kmin: float, kmax: float, rmin: float, rmax: float) -> float:
    """Nyquist / Stern information limit of a fitting window."""
    return 2.0 * (kmax - kmin) * (rmax - rmin) / math.pi + 1.0


def resolution_limit(kmin: float, kmax: float) -> float:
    """Smallest R separation two shells can have and still be distinguished."""
    dk = kmax - kmin
    return math.pi / (2.0 * dk) if dk > 0 else float("inf")


def _num(val) -> bool:
    return finite(val)


def _merge_shells(shells: list[dict]) -> list[dict]:
    """Group FEFF paths that represent one crystallographic shell.

    FEFF often splits a single shell into several paths at almost the same
    R_eff (CuO gives two Cu-O paths at 1.955/1.958 A). feffit reports the
    coordination number per path, so comparing one path's CN against the
    crystallographic degeneracy is simply wrong — sum first, then compare.
    """
    merged: list[dict] = []
    for sh in shells:
        r_eff = sh.get("R_eff_crystal")
        bs = sh.get("backscatterer")
        cn = sh.get("coordination_number")
        degen = sh.get("crystal_degeneracy")
        hit = None
        for m in merged:
            if (m["backscatterer"] == bs and _num(r_eff)
                    and _num(m["R_eff_crystal"])
                    and abs(m["R_eff_crystal"] - r_eff) < MERGE_TOL_ANGSTROM):
                hit = m
                break
        if hit is None:
            merged.append({
                "backscatterer": bs,
                "R_eff_crystal": r_eff,
                "cn_sum": cn if _num(cn) else None,
                "degen_sum": degen if _num(degen) else None,
                "n_paths": 1,
            })
        else:
            if _num(cn) and hit["cn_sum"] is not None:
                hit["cn_sum"] += cn
            if _num(degen) and hit["degen_sum"] is not None:
                hit["degen_sum"] += degen
            hit["n_paths"] += 1
    return merged


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------
def _check_global(fit: dict, hard: list[str], soft: list[str]) -> dict:
    """R-factor, S0^2, dE0 and the free-parameter budget. Returns diagnostics."""
    diag: dict = {}

    rf = (fit.get("fit_statistics") or {}).get("r_factor")
    if not _num(rf):
        hard.append("no r_factor in the fit result — the fit did not complete")
    elif rf > RF_ACCEPTABLE:
        hard.append(
            f"R-factor {rf:.4f} exceeds the acceptable ceiling "
            f"{RF_ACCEPTABLE}: the model does not reproduce the data")
    diag["r_factor"] = rf

    s02 = fit.get("amplitude_S02")
    if _num(s02) and not (S02_RANGE[0] <= s02 <= S02_RANGE[1]):
        hard.append(
            f"amplitude/S0^2 {s02:.3f} is outside the physical range "
            f"{S02_RANGE}: the amplitude is absorbing something that is not "
            "structure (bad normalisation, wrong rbkg, or the wrong phase)")

    de0 = fit.get("delta_E0_eV")
    if _num(de0) and abs(de0) > DE0_MAX_EV:
        hard.append(
            f"|dE0| {abs(de0):.1f} eV exceeds {DE0_MAX_EV} eV: E0 was set far "
            "from the true edge, so the phase is being fixed by a shifted "
            "energy origin rather than by the structure")

    kwin = fit.get("k_window") or []
    rwin = fit.get("r_window") or []
    n_var = (fit.get("fit_statistics") or {}).get("n_variables")
    if len(kwin) == 2 and len(rwin) == 2 and _num(n_var) and n_var > 0:
        n_ind = n_independent(kwin[0], kwin[1], rwin[0], rwin[1])
        ratio = n_ind / n_var
        diag["n_independent_nyquist"] = round(n_ind, 1)
        diag["n_variables"] = int(n_var)
        diag["nind_per_variable"] = round(ratio, 2)
        diag["resolution_limit_angstrom"] = round(
            resolution_limit(kwin[0], kwin[1]), 3)
        if ratio < NIND_HARD_RATIO:
            hard.append(
                f"under-determined: the window carries only N_ind={n_ind:.1f} "
                f"independent points for {n_var} floated variables. No "
                "R-factor can rescue this — the fit has more freedom than the "
                "data supports")
        elif ratio < NIND_SOFT_RATIO:
            soft.append(
                f"parameter budget is tight: the window carries only "
                f"N_ind={n_ind:.1f} independent points for {n_var} floated "
                f"variables (ratio {ratio:.2f}, {NIND_SOFT_RATIO} is the "
                "comfortable minimum), so the uncertainties are optimistic")
    return diag


def _check_shells(fit: dict, hard: list[str], soft: list[str]) -> None:
    """Bond length, dR, sigma2 and CN, per shell and per merged shell."""
    shells = fit.get("shells") or []
    cn_is_derived = fit.get("s02_method") == "assumed_0.9"

    for idx, sh in enumerate(shells):
        tag = f"shell{idx + 1} ({sh.get('backscatterer')})"
        length_name = "effective path length" if sh.get("scattering_type") == "multiple" else "bond length"

        r_fit = sh.get("bond_length_fit")
        r_eff = sh.get("R_eff_crystal")
        if _num(r_fit) and _num(r_eff) and r_eff:
            dev = (r_fit - r_eff) / r_eff * 100.0
            if abs(dev) > MAX_ABS_DR_PCT:
                hard.append(
                    f"{tag} {length_name} {r_fit:.3f} A departs {dev:+.1f}% from "
                    f"the crystallographic {r_eff:.3f} A (limit "
                    f"{MAX_ABS_DR_PCT}%): the path has been fitted to the "
                    "wrong feature")

        dr = sh.get("delta_R")
        if _num(dr) and abs(dr) > MAX_ABS_DR_ANGSTROM:
            hard.append(
                f"{tag} |dR| {abs(dr):.3f} A exceeds {MAX_ABS_DR_ANGSTROM} A: "
                "such a large shift means the model path does not correspond "
                "to the peak it landed on")

        s2 = sh.get("sigma2")
        if _num(s2):
            if s2 > SIGMA2_RANGE[1]:
                hard.append(
                    f"{tag} sigma2 {s2:.5f} A^2 exceeds {SIGMA2_RANGE[1]}: the "
                    "path is being damped out of existence rather than fitted")
            elif s2 < SIGMA2_SOFT_FLOOR:
                hard.append(
                    f"{tag} sigma2 {s2:.5f} A^2 is below {SIGMA2_SOFT_FLOOR} "
                    "and therefore unphysical — even at 0 K zero-point motion "
                    "leaves a finite Debye-Waller factor")
            elif s2 < SIGMA2_RANGE[0]:
                soft.append(
                    f"{tag} sigma2 {s2:.5f} A^2 is below the usual "
                    f"room-temperature floor ({SIGMA2_RANGE[0]}); the "
                    "amplitude and sigma2 are correlated, so amplitude may "
                    "have been absorbed into S0^2 instead of the "
                    "Debye-Waller term")

        cn = sh.get("coordination_number")
        if _num(cn) and cn <= 0:
            hard.append(
                f"{tag} coordination number {cn} is not positive — the fit has "
                "driven the amplitude negative, which has no physical meaning")

    # CN plausibility, on merged shells.
    #
    # Honest caveat about what this check can and cannot do: in DEFAULT mode
    # cn = crystal_degeneracy * amp / 0.9, so cn_sum / degen_sum is identically
    # amp / 0.9 for EVERY shell. The check is therefore not independent of the
    # amplitude check above — it is the same constraint expressed as a tighter
    # band (amp within 0.675..1.125 rather than 0.5..1.3) and phrased in the
    # language the report will use. It becomes a genuinely independent check
    # only in two-step mode, where each element gets its own floated nfrac.
    for m in _merge_shells([s for s in shells if s.get("scattering_type", "single") == "single"]):
        cn_sum, degen_sum, r_eff = m["cn_sum"], m["degen_sum"], m["R_eff_crystal"]
        if not (_num(cn_sum) and _num(degen_sum) and degen_sum > 0):
            continue
        where = (f"{m['backscatterer']}@{r_eff:.2f} A"
                 if _num(r_eff) else str(m["backscatterer"]))
        paths = f", {m['n_paths']} FEFF paths merged" if m["n_paths"] > 1 else ""
        ratio = cn_sum / degen_sum
        if not (CN_RATIO_RANGE[0] <= ratio <= CN_RATIO_RANGE[1]):
            hard.append(
                f"N({where}{paths}) = {cn_sum:.1f} against a crystallographic "
                f"{degen_sum:.2f} (ratio {ratio:.2f}, allowed "
                f"{CN_RATIO_RANGE}): the amplitude is not physically "
                "interpretable in this window")
        elif not (CN_QUANTITATIVE_BAND[0] <= ratio <= CN_QUANTITATIVE_BAND[1]):
            how = ("it is crystal_degeneracy*amp/0.9 with S0^2 pinned at 0.9; "
                   "do not quote it as an independently measured N" if cn_is_derived else
                   "N is fitted conditional on calibration/constraints; this deviation "
                   "alone does not invalidate the measurement. Check uncertainty, "
                   "correlations and model applicability before interpreting undercoordination")
            soft.append(
                f"N({where}{paths}) = {cn_sum:.1f} against a crystallographic "
                f"{degen_sum:.2f} (ratio {ratio:.2f}); {how}")


def _retry_hints(fit: dict, hard: list[str]) -> list[str]:
    """Turn hard failures into concrete window changes, deterministically."""
    hints: list[str] = []
    joined = " ".join(hard)
    rwin = fit.get("r_window") or []
    kwin = fit.get("k_window") or []
    r_lo = rwin[0] if len(rwin) == 2 else None
    r_hi = rwin[1] if len(rwin) == 2 else None
    k_lo = kwin[0] if len(kwin) == 2 else None
    k_hi = kwin[1] if len(kwin) == 2 else None

    shells = fit.get("shells") or []
    r_effs = [s.get("R_eff_crystal") for s in shells if _num(s.get("R_eff_crystal"))]
    r1 = min(r_effs) if r_effs else None

    if "departs" in joined or "|dR|" in joined:
        if r1 is not None:
            hints.append(
                f"the R-window may not bracket the shell it should: the first "
                f"crystallographic path sits at {r1:.2f} A, so try "
                f"rmin={max(0.8, r1 - 0.5):.1f}, rmax={r1 + 0.5:.1f}")
        elif r_lo is not None:
            hints.append(f"re-centre the R-window; current window is "
                         f"[{r_lo}, {r_hi}] A")
    if "under-determined" in joined:
        hints.append("reduce the number of floated variables or buy more "
                     "information: widen the k-range or the R-window only if the "
                     "data/model support it. Narrowing R alone reduces N_ind.")
    if "R-factor" in joined and k_lo is not None:
        hints.append(
            f"widen the k-range beyond the current [{k_lo}, {k_hi}] A^-1 if "
            "the data quality allows, and check that rbkg sits below the "
            "first-shell R minus ~0.5 A so the background spline is not "
            "eating the first shell")
    if "sigma2" in joined and "exceeds" in joined:
        hints.append("a runaway sigma2 usually means an unnecessary path is in "
                     "the window — narrow rmax to exclude it")
    if "amplitude/S0^2" in joined:
        hints.append("check the edge-step normalisation and rbkg before "
                     "changing the fit window; an amplitude this far off is "
                     "usually a data-reduction problem, not a window problem")
    if "not positive" in joined:
        hints.append("a negative amplitude means the model path is out of "
                     "phase with the data: verify the absorber, edge and CIF "
                     "actually match this sample")
    return hints


def _trim(reasons: list[str], kind: str) -> tuple[list[str], int]:
    """Cap a failure list. Global reasons are appended before per-shell ones, so
    a head-truncation keeps the diagnostically important entries."""
    if len(reasons) <= MAX_REPORTED_FAILURES:
        return reasons, 0
    hidden = len(reasons) - MAX_REPORTED_FAILURES
    kept = reasons[:MAX_REPORTED_FAILURES]
    kept.append(
        f"... and {hidden} further {kind} of the same kinds on the remaining "
        "shells — this many simultaneous violations means the window itself is "
        "wrong, not that individual shells need tuning")
    return kept, hidden


def validate_fit(fit: dict) -> dict:
    """Grade a `fit_exafs` result against physical constraints.

    Pure function of the fit dict — no I/O, no LLM, same input always gives the
    same verdict. This is the whole point: the trustworthiness of a fit is
    arithmetic, so it must not depend on what a model happens to remember.
    """
    if isinstance(fit, dict) and fit.get('schema_version') == 'xafs-fit-v4':
        from ..science.gate import validate_scientific
        return validate_scientific(fit)
    # Both early returns below carry the same keys as the full verdict, minus
    # per-shell detail there is no fit to compute. A caller that routes on the
    # verdict must not have to guess which shape it got: an errored fit is the
    # single most likely input here, so that path cannot be the ragged one.
    if not isinstance(fit, dict):
        return {"verdict": "reject",
                "recommended_action": "retry",
                "hard_failures": ["validation input is not a fit result object"],
                "soft_warnings": [],
                "diagnostics": {},
                "retry_hints": ["pass the JSON object returned by fit_exafs, or "
                                "its fit_id"],
                "instruction": "Do NOT report any numbers; there is no valid fit "
                               "result to report."}

    if "error" in fit:
        return {
            "verdict": "reject",
            "recommended_action": "retry",
            "hard_failures": [f"the fit itself failed: {fit['error']}"],
            "soft_warnings": [],
            "diagnostics": {},
            "retry_hints": ["the fit did not produce a result at all; fix the "
                            "inputs (paths, absorber/edge, columns) before "
                            "adjusting the window"],
            "instruction": "Do NOT report any numbers. The fit produced no "
                           "result, so there is nothing to caveat — fix the "
                           "inputs or state that the fit could not be run.",
        }

    invalid = input_failures(fit)
    if invalid:
        return {"verdict": "reject", "recommended_action": "retry",
                "hard_failures": invalid, "soft_warnings": [],
                "diagnostics": {"gate_version": GATE_VERSION, "failure_stage": "input_integrity"},
                "retry_hints": ["Fix the input/result or optimizer failure before tuning windows."],
                "instruction": "No valid quantitative result; do not report these numbers."}
    hard: list[str] = []
    soft: list[str] = identifiability_warnings(fit)
    diag = _check_global(fit, hard, soft)
    diag.update(gate_version=GATE_VERSION, profile="standard_reference",
                applicability="Reference foils/crystalline standards; reference mismatch is not universal physical impossibility.")
    _check_shells(fit, hard, soft)
    soft.extend(fit.get("uncertainty_warnings") or [])

    n_hard_total, n_soft_total = len(hard), len(soft)
    hard, hard_hidden = _trim(hard, "hard failures")
    soft, soft_hidden = _trim(soft, "warnings")
    if hard_hidden or soft_hidden:
        diag["failures_total"] = {"hard": n_hard_total, "soft": n_soft_total}

    rf = diag.get("r_factor")
    if hard:
        verdict = "reject"
    elif soft:
        verdict = "caveat"
    elif _num(rf) and rf < RF_GOOD:
        verdict = "good"
    else:
        verdict = "acceptable"
    diag["failure_stage"] = "quality_or_reference_profile" if hard else None
    diag["input_integrity"] = "passed"
    diag["identifiability"] = "requires_caveats" if identifiability_warnings(fit) else "diagnostics_available"

    action = {"reject": "retry", "caveat": "report_with_caveats",
              "good": "report", "acceptable": "report"}[verdict]

    out = {
        "verdict": verdict,
        "recommended_action": action,
        "hard_failures": hard,
        "soft_warnings": soft,
        "diagnostics": diag,
        "thresholds_applied": {
            "r_factor_good": RF_GOOD,
            "r_factor_acceptable": RF_ACCEPTABLE,
            "sigma2_range_A2": list(SIGMA2_RANGE),
            "cn_ratio_hard": list(CN_RATIO_RANGE),
            "cn_ratio_quantitative": list(CN_QUANTITATIVE_BAND),
            "max_abs_dR_angstrom": MAX_ABS_DR_ANGSTROM,
            "max_bond_length_deviation_pct": MAX_ABS_DR_PCT,
            "max_abs_dE0_eV": DE0_MAX_EV,
            "s02_range": list(S02_RANGE),
            "nind_per_variable_min": NIND_SOFT_RATIO,
        },
    }

    # carry the provenance verdict through, so a consumer that only reads the
    # validation output still cannot mistake a derived N for a measurement
    if fit.get("quotable_quantities") is not None:
        out["quotable_quantities"] = fit["quotable_quantities"]
        out["not_quotable_quantities"] = fit.get("not_quotable_quantities") or []
    if fit.get("coordination_number_derivation"):
        out["coordination_number_derivation"] = fit["coordination_number_derivation"]

    if verdict == "reject":
        out["retry_hints"] = _retry_hints(fit, hard)
        out["instruction"] = (
            "Do NOT report these numbers as a result. Either retry with a "
            "corrected window using the hints above, or, if retries are "
            "exhausted, state plainly that no physically acceptable fit was "
            "obtained and say why.")
    elif verdict == "caveat":
        out["instruction"] = (
            "Report the fit, but every soft_warning above must appear in the "
            "written report as an explicit caveat. Do not describe the fit as "
            "fully reasonable while a warning is outstanding.")
    else:
        out["instruction"] = (
            "The fit passed every physical check. Report the quotable "
            "quantities; still label any quantity listed in "
            "not_quotable_quantities as derived rather than measured.")
    return out


# --------------------------------------------------------------------------
# LangChain tool
# --------------------------------------------------------------------------
class ValidateFitInput(BaseModel):
    fit_id: str = Field(
        default="",
        description="The `fit_id` returned by fit_exafs. Preferred — validates "
                    "the exact stored result with no risk of transcription "
                    "error.",
    )
    fit_json: str = Field(
        default="",
        description="Fallback: the full JSON string returned by fit_exafs. Only "
                    "needed if fit_id is unavailable (e.g. a result carried "
                    "over from an earlier session).",
    )


@tool("validate_exafs_fit", args_schema=ValidateFitInput)
def validate_exafs_fit(fit_id: str = "", fit_json: str = "") -> str:
    """Check whether an EXAFS fit is physically acceptable. Call after EVERY fit_exafs.

    A low R-factor alone does not mean the fit is good — a fit can reproduce the
    data beautifully while returning a negative coordination number, a bond
    length 40% off the crystallographic value, or more free parameters than the
    window can support. This tool applies those checks arithmetically and
    returns a verdict you must obey.

    Returns JSON with:
      verdict             — 'good' | 'acceptable' | 'caveat' | 'reject'
      recommended_action  — 'report' | 'report_with_caveats' | 'retry'
      hard_failures       — reasons the fit is unusable (empty unless reject)
      soft_warnings       — issues that MUST be stated as caveats in the report
      diagnostics         — R-factor, Nyquist N_ind, N_ind/N_var, resolution limit
      retry_hints         — concrete window changes to try (reject only)
      quotable_quantities / not_quotable_quantities — what may be presented as
                            a measurement, carried over from the fit provenance

    Pass `fit_id` from the fit_exafs output. Do not re-type the fit numbers.
    """
    return validate_cached_fit(fit_id, fit_json)


def validate_cached_fit(fit_id: str = "", fit_json: str = "", *, validator=None) -> str:
    """Bind an explicitly chosen gate to the trusted cache and artifact writer.

    Scientific adapters pass the portable validator even for failed attempts,
    which do not have the completed-fit schema used by legacy dispatch.
    """
    fit: dict | None = None
    source = "fit_json"
    if fit_id:
        fit = recall_fit(fit_id)
        if fit is not None:
            source = "cache"
        if fit is None and not fit_json:
            return json.dumps({
                "error": f"unknown fit_id '{fit_id}' — it may have been evicted "
                         "from the cache. Re-run fit_exafs, or pass fit_json.",
            }, ensure_ascii=False)
    if fit is None and fit_json:
        try:
            fit = json.loads(fit_json)
        except json.JSONDecodeError as exc:
            return json.dumps(
                {"error": f"fit_json is not valid JSON: {exc}"},
                ensure_ascii=False)
    if fit is None:
        return json.dumps(
            {"error": "provide either fit_id or fit_json"}, ensure_ascii=False)

    result = (validator or validate_fit)(fit)
    target_id = fit_id if source == "cache" else (
        fit.get("fit_id") if isinstance(fit, dict) else None)
    if source == "fit_json" and fit_id and target_id != fit_id:
        return json.dumps({"error": "fit_id does not match fit_json identity"})
    result.update(fit_id=target_id, validation_source=source)
    # Never write to a directory supplied in untrusted model-authored JSON.
    if source == "cache" and fit.get("artifact_dir"):
        from .artifacts import save_json
        try:
            result["validation_file"] = save_json(
                fit["artifact_dir"], f"validation_{uuid4().hex}.json", result)
        except OSError as exc:
            result["artifact_warning"] = f"Validation artifact could not be saved: {exc}"
    return json.dumps(result, ensure_ascii=False, indent=2)
