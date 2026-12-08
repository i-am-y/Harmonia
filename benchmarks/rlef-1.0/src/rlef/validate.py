"""Check saved numerical contracts and create a human-readable batch index.

Usage: python -m rlef.validate PATH_TO_BATCH
These checks establish software consistency, not structural ground truth.
"""

import argparse
import html
import json
import math
from pathlib import Path


def check_result(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    check(
        data["n_varys"]
        <= data["n_independent"]
        - data["manifest"]["settings"]["physics"]["idp_margin"]
        + 1e-9,
        "Independent-point budget",
    )
    check(abs(data["R_factor"] - data["R_larch"]) < 1e-6, "FEFFIT objective agreement")
    if data.get("schema_version", 1) >= 2:
        check(0.6 <= data["S02"] < 1.0, "S02 required interval")
        count = len(data["paths"])
        current_calibration = data["S02_vary"] and data.get("schema_version", 1) >= 4
        expected_count = (
            1 + 2 * count + len({p["scatterers"] for p in data["paths"]})
            if current_calibration else
            1 + 3 * count if data["S02_vary"] else 4 * count
        )
        check(data["n_varys"] == expected_count, "Independent free parameter count")
        for key in (("dR_parameter", "sigma2_parameter") if current_calibration else ("sigma2_parameter", "de0_parameter")):
            names = [p[key] for p in data["paths"]]
            check(len(set(names)) == count, f"Independent per-path {key}")
        if current_calibration:
            from .fitting.parameterization import validate_calibration_parameterization
            try:
                validate_calibration_parameterization(data)
            except ValueError as error:
                check(False, str(error))
            for first in data["paths"]:
                for second in data["paths"]:
                    check(
                        (first["scatterers"] == second["scatterers"])
                        == (first["de0_parameter"] == second["de0_parameter"]),
                        "E0 sharing exactly follows scattering element",
                    )
        check(
            all(p["S02"] == data["S02"] for p in data["paths"]),
            "S02 consistent in every path",
        )
        if "calibration" in data["manifest"]:
            check(
                not data["S02_vary"]
                and data["S02"] == data["manifest"]["calibration"]["S02"],
                "Exact calibration transfer",
            )
    for name, par in data["parameters"].items():
        value = par["value"]
        check(
            value is not None
            and math.isfinite(value)
            and par["min"] - 1e-10 <= value <= par["max"] + 1e-10,
            f"Parameter bound: {name}",
        )
    meta = data["rl"]["path_selection"]
    refine = data["rl"]["parameter_refinement"]
    check(refine["updates"] >= 2, "Continuous policy updated during training")
    check(
        (data["S02_vary"] and meta.get("mode") == "fixed_complete_first_shell")
        or meta["updates"] >= 2,
        "Fixed complete calibration shell or trained path policy",
    )
    check(
        refine["post_update_steps"] > 0, "Updated continuous policy used for sampling"
    )
    check(refine["best_r"] <= refine["baseline_r"] + 1e-12, "RL incumbent retained")
    check(
        meta["best_score"] <= meta["baseline_score"] + 1e-12, "Path baseline retained"
    )
    q = data["quality"]
    if q["recommended"]:
        check(
            q["status"] == "accepted"
            and not any(q[k] for k in ("failures", "review", "unknown")),
            "Recommendation gate",
        )
    for filename in (
        "manifest.json",
        "model.json",
        "preprocessing.json",
        "preprocessed.npz",
        "fit_report.csv",
        "path_parameters.csv",
        "feffit_report.txt",
        "fit_curves.npz",
        "report.html",
    ):
        check((Path(path).parent / filename).is_file(), f"Output missing: {filename}")
    return data, failures


def validate(root):
    root = Path(root).resolve()
    summary_path = root / "batch_summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else []
    )
    if summary:
        files = [
            Path(row["outdir"]) / "result.json"
            for row in summary
            if (Path(row["outdir"]) / "result.json").exists()
        ]
    else:
        files = (
            sorted(root.glob("*/result.json"))
            if not (root / "result.json").exists()
            else [root / "result.json"]
        )
    if not files:
        raise ValueError("No completed results found.")
    rows = []
    for path in files:
        data, errors = check_result(path)
        q = data["quality"]
        rows.append(
            dict(
                sample=data["manifest"]["sample"],
                status=q["status"],
                R=data["R_factor"],
                chi2_reduced=data["chi2_reduced"],
                n_varys=data["n_varys"],
                n_idp=data["n_independent"],
                groups=len(data["groups"]),
                paths=len(data["paths"]),
                seconds=data["manifest"]["total_seconds"],
                software_checks_passed=not errors,
                errors=errors,
                notes=q["failures"] + q["review"] + q["unknown"],
                report=__import__("os")
                .path.relpath(path.parent / "report.html", root)
                .replace("\\", "/"),
            )
        )
    missing = [r for r in summary if r["status"] in ("error", "failed")]
    payload = dict(
        results=rows,
        batch_failures=missing,
        interpretation="Numerical consistency only; no structural ground-truth assertion.",
    )
    (root / "verification.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cells = []
    for row in rows:
        notes = html.escape("; ".join(row["notes"]))
        cells.append(
            f"<tr><td><a href='{html.escape(row['report'])}'>{html.escape(row['sample'])}</a></td>"
            f"<td>{row['status']}</td><td>{row['R']:.6f}</td><td>{row['chi2_reduced']:.2f}</td>"
            f"<td>{row['n_varys']} / {row['n_idp']:.2f}</td><td>{row['groups']} / {row['paths']}</td>"
            f"<td>{'Passed' if row['software_checks_passed'] else html.escape(str(row['errors']))}</td><td>{notes}</td></tr>"
        )
    page = (
        """<!doctype html><meta charset="utf-8"><title>RLEF numerical validation</title>
<style>body{font:15px system-ui;max-width:1500px;margin:40px auto;padding:20px;color:#24333e}table{border-collapse:collapse;width:100%}th,td{padding:12px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}th{background:#eef3f7}a{color:#0969a5}</style>
<h1>RLEF batch results and numerical checks</h1><p>Open a sample to inspect preprocessing, fitted curves and parameters. Passing these checks establishes numerical consistency only. Structural interpretation still depends on the CIF, S₀², windows and data quality.</p>
<table><thead><tr><th>Sample</th><th>Quality status</th><th>Joint R-factor</th><th>Reduced χ²</th><th>Parameters / independent points</th><th>Groups / paths</th><th>Software checks</th><th>Review reasons</th></tr></thead><tbody>"""
        + "".join(cells)
        + "</tbody></table>"
    )
    (
        root
        / (
            "verification.html"
            if (root / "calibration.json").exists()
            else "index.html"
        )
    ).write_text(page, encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 1 if missing or any(r["errors"] for r in rows) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    return validate(parser.parse_args().directory)


if __name__ == "__main__":
    raise SystemExit(main())
