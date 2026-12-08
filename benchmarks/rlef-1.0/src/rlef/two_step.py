"""First-shell standard calibration followed by its multi-shell same-edge cohort."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import hashlib
import html
import json
import os
import traceback

from .fitting.report import write_json, table
from .fitting.parameterization import (
    CALIBRATION_PARAMETERIZATION, calibration_parameterization_sha256,
    validate_calibration_parameterization,
)


def discover_samples(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Test directory does not exist: {root}")
    folders = sorted(
        {
            p.parent
            for p in root.rglob("*.cif")
            if not any(
                part.startswith(("fit_results", "fit_runs", "outputs", "."))
                for part in p.relative_to(root).parts
            )
        }
    )
    samples = []
    for folder in folders:
        cifs = list(folder.glob("*.cif"))
        spectra = list(folder.glob("*.csv")) + list(folder.glob("*.txt"))
        if len(cifs) != 1 or len(spectra) != 1:
            raise ValueError(f"{folder}: expect one input CSV/TXT and one CIF.")
        samples.append((spectra[0], cifs[0], folder))
    if not samples:
        raise ValueError("No spectrum/CIF pairs found.")
    return samples


def _job(job):
    from .workflow import run_sample

    spectrum, cif, args, settings, outdir = job
    try:
        return run_sample(spectrum, cif, args, settings, outdir)
    except Exception as exc:
        outdir.mkdir(parents=True, exist_ok=True)
        failure = dict(
            sample=spectrum.stem,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            outdir=str(outdir),
        )
        write_json(outdir / "failure.json", failure)
        return failure


def save_index(root, rows, calibration):
    write_json(root / "batch_summary.json", rows)
    keys = list(dict.fromkeys(k for row in rows for k in row if k != "traceback"))
    table(root / "batch_summary.csv", [{k: row.get(k) for k in keys} for row in rows])
    cells = []
    for row in rows:
        link = os.path.relpath(Path(row["outdir"]) / "report.html", root).replace(
            "\\", "/"
        )
        cells.append(
            f"<tr><td><a href='{html.escape(link)}'>{html.escape(row['sample'])}</a></td>"
            f"<td>{html.escape(row.get('stage',''))}</td><td>{row['status']}</td>"
            f"<td>{row.get('S02','')}</td><td>{row.get('R','')}</td>"
            f"<td>{row.get('n_varys','')} / {row.get('n_idp','')}</td></tr>"
        )
    s02 = calibration.get("S02", "pending")
    body = f"""<!doctype html><meta charset="utf-8"><title>RLEF two-step fitting</title>
<style>body{{font:16px system-ui;margin:40px auto;max-width:1300px;color:#243744}}td,th{{padding:12px;border-bottom:1px solid #ddd;text-align:left}}table{{border-collapse:collapse;width:100%}}a{{color:#076fa1}}</style>
<h1>First-shell calibration → fixed-S₀² cohort fitting</h1><p>Calibrated S₀² = {s02}; bounds: 0.6 ≤ S₀² &lt; 1. The standard uses its complete first shell with fixed structural coordination and site fractions. ΔE₀ is shared by scattering element; ΔR and σ² are independent by path. Targets use fixed S₀² and independent path parameters in multi-shell fitting.</p>
<p>Open a sample to inspect curves and parameters. Quality states review/indeterminate/failed require inspection; a small R-factor alone does not establish parameter reliability.</p>
<table><tr><th>Sample</th><th>Stage</th><th>Status</th><th>S₀²</th><th>Joint R-factor</th><th>Free parameters / independent points</th></tr>{''.join(cells)}</table>
<p><a href="calibration.json">Calibration and provenance</a> · <a href="batch_summary.csv">Summary table</a></p>"""
    (root / "index.html").write_text(body, encoding="utf-8")


from .plotting import save_overview
from .results import BatchResult


def run_two_step(args, settings):
    if args.batch is None or args.preprocess_only:
        raise ValueError("--two-step requires --batch and complete fitting.")
    if not 1 <= args.workers <= 4:
        raise ValueError("--workers must be 1 to 4.")
    samples = discover_samples(args.batch)
    if args.reference is not None:
        refs = [s for s in samples if s[2] == args.reference.resolve()]
    else:
        refs = [s for s in samples if s[2].name.lower() == "cu"]
    if len(refs) != 1:
        raise ValueError(
            "Select exactly one structural standard folder using --reference."
        )
    reference = refs[0]
    name = args.run_name or "two_step_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("--run-name must be a single directory name.")
    root = (args.outdir or Path(args.batch) / "fit_runs" / name).resolve()
    outputs = {
        s[2]: s[2] / "fit_results" / name if args.in_place else root / s[2].name
        for s in samples
    }
    if len(set(outputs.values())) != len(samples):
        raise ValueError("Duplicate sample names; use --in-place or separate cohorts.")
    occupied = [p for p in [root, *outputs.values()] if p.exists()]
    if occupied:
        raise ValueError(
            f"Choose a new run name/output folder; already exists: {occupied}"
        )
    root.mkdir(parents=True)
    ca = deepcopy(args)
    cs = deepcopy(settings)
    if args.calibration_rmax is not None:
        ca.rmax = args.calibration_rmax
        cs.rmax_cap = args.calibration_rmax
    cs.physics.calibrate_s02 = True
    cs.physics.s02_source = "First-shell structural calibration; CIF coordination fixed"
    cs.validate()
    print(f"[stage 1] Calibrating standard S02 in {outputs[reference[2]]}", flush=True)
    first = _job((reference[0], reference[1], ca, cs, outputs[reference[2]]))
    first["stage"] = "Standard calibration"
    rows = [first]
    if first["status"] in ("error", "failed"):
        write_json(root / "calibration.json", first)
        save_index(root, rows, {})
        print(
            "[stage 1] Calibration failed; other samples were not assigned an assumed S02.",
            flush=True,
        )
        return BatchResult(root, rows, {})
    cal_result = outputs[reference[2]] / "result.json"
    data = json.loads(cal_result.read_text(encoding="utf-8"))
    validate_calibration_parameterization(data)
    value = data["S02"]
    if not 0.6 <= value < 1.0:
        raise ValueError("Calibration violates the required S02 bounds.")
    calibration = dict(
        calibration_scope="first_shell",
        fit_scope="first_shell_calibration",
        calibration_parameterization=CALIBRATION_PARAMETERIZATION,
        calibration_parameterization_sha256=calibration_parameterization_sha256(),
        calibration_selection=data["manifest"]["calibration_selection"],
        S02=value,
        absorber=data["manifest"]["absorber"],
        edge=data.get("manifest", {}).get("edge", "K"),
        stderr=data["S02_stderr"],
        bounds=list(cs.physics.s02_bounds),
        status=data["quality"]["status"],
        quality=data["quality"],
        reference_result=str(cal_result),
        reference_result_sha256=hashlib.sha256(cal_result.read_bytes()).hexdigest(),
        fixed_coordination=[p["N_local"] for p in data["paths"]],
        fit_window=data["fit_window"],
        transfer="Fixed estimate for same-absorber/edge samples; RLEF target errors are conditional on S02. Calibration uncertainty is saved separately and is not automatically propagated.",
    )
    write_json(root / "calibration.json", calibration)
    save_index(root, rows, calibration)
    jobs = []
    for spectrum, cif, folder in samples:
        if folder == reference[2]:
            continue
        sa = deepcopy(args)
        ss = deepcopy(settings)
        sa.calibration = calibration
        ss.physics.calibrate_s02 = False
        ss.physics.s02 = value
        ss.physics.s02_source = f"Calibrated from {cal_result}; S02={value:.12g}"
        ss.validate()
        jobs.append((spectrum, cif, sa, ss, outputs[folder]))
    print(
        f"[stage 2] Fixed S02={value:.10f}; fitting {len(jobs)} compounds.", flush=True
    )

    def record(row):
        row["stage"] = "Fixed S02"
        rows.append(row)
        save_index(root, rows, calibration)
        print(f"[result] {row}", flush=True)

    if args.workers == 1:
        for job in jobs:
            record(_job(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_job, job) for job in jobs]
            for future in as_completed(futures):
                record(future.result())
    rows.sort(key=lambda r: (r["stage"] != "Standard calibration", r["sample"]))
    save_index(root, rows, calibration)
    save_overview(root, rows, getattr(args, "plots", None))
    print(f'[saved] {root / "index.html"}', flush=True)
    return BatchResult(root, rows, calibration)
