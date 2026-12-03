"""MCP stdio/Streamable-HTTP entrypoint for deterministic XAFS science.

This module intentionally uses evaluated annotations.  MCP SDK 1.12.x scans
the function signature at registration time and does not resolve postponed
string annotations before its ``Context`` check.
"""

import json
from contextlib import redirect_stdout
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

from .core import ScienceMCP


core = ScienceMCP()
mcp = FastMCP("xafs-science-mcp")


def _options(text: str) -> dict[str, Any]:
    def reject_constant(value: str):
        raise ValueError(f"non-finite JSON value is not allowed: {value}")

    value = json.loads(text or "{}", parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("options_json must contain a JSON object")
    return value


def _with_options(tool: str, options_json: str, run_id: str,
                  callback) -> dict[str, Any]:
    try:
        options = _options(options_json)
        return callback(options)
    except Exception as exc:
        return core.invalid_request(
            tool, {"options_json": options_json}, exc, run_id=run_id or None
        )


@mcp.tool()
def inspect_spectrum(exafs_path: str, data_kind: str = "auto", energy_unit: str = "auto",
                     axis_policy: str = "strict", energy_col: int = 0, mu_col: int = -1,
                     mu_mode: str = "direct", i0_col: int = 1, it_col: int = 2,
                     run_id: str = "") -> dict[str, Any]:
    """Inspect spectrum columns, kind, finite values, monotonicity, and provenance."""
    return core.inspect_spectrum(exafs_path, data_kind=data_kind, energy_unit=energy_unit,
        axis_policy=axis_policy, energy_col=energy_col, mu_col=mu_col,
        mu_mode=mu_mode, i0_col=i0_col, it_col=it_col, run_id=run_id or None)


@mcp.tool()
def calculate_nind(kmin: float, kmax: float, rmin: float, rmax: float,
                   n_variables: int = 0, run_id: str = "") -> dict[str, Any]:
    """Calculate the Stern/Nyquist information bound for a proposed fit window."""
    return core.calculate_nind(kmin, kmax, rmin, rmax,
                               n_variables=n_variables, run_id=run_id or None)


@mcp.tool()
def generate_feff_paths(cif_path: str, absorber: str, edge: str = "K", r_max: float = 4.0,
                        protocol: str = "scientific-ss", options_json: str = "{}",
                        model_id: str | None = None,
                        run_id: str = "") -> dict[str, Any]:
    """Generate deterministic FEFF path inventory from a supplied CIF."""
    return _with_options("generate_feff_paths", options_json, run_id,
        lambda options: core.generate_feff_paths(cif_path, absorber, edge=edge,
            r_max=r_max, protocol=protocol, options=options, model_id=model_id, run_id=run_id or None))


@mcp.tool()
def run_fit(exafs_path: str, cif_path: str, absorber: str, edge: str = "K",
            kmin: float = 2.0, kmax: float = 12.0, rmin: float = 1.0,
            rmax: float = 3.0, kweight: int = 2, rbkg: float = 0.8,
            data_kind: str = "auto", energy_unit: str = "auto",
            axis_policy: str = "strict", energy_col: int = 0, mu_col: int = -1,
            mu_mode: str = "direct", i0_col: int = 1, it_col: int = 2,
            protocol: str = "scientific-ss",
            model_id: str | None = None,
            options_json: str = "{}", run_id: str = "",
            requested_quantities: list[str] | None = None) -> dict[str, Any]:
    """Run FEFF/Larch fitting and return xafs-fit-v4 parameters, uncertainties, gate, and trace."""
    return _with_options("run_fit", options_json, run_id,
        lambda options: core.run_fit(exafs_path, cif_path, absorber, edge=edge,
            kmin=kmin, kmax=kmax, rmin=rmin, rmax=rmax, kweight=kweight, rbkg=rbkg,
            data_kind=data_kind, energy_unit=energy_unit, axis_policy=axis_policy,
            energy_col=energy_col, mu_col=mu_col, mu_mode=mu_mode,
            i0_col=i0_col, it_col=it_col,
            protocol=protocol, options=options, model_id=model_id,
            requested_quantities=requested_quantities, run_id=run_id or None))


@mcp.tool()
def validate_fit(fit_path: str, exafs_path: str = "", cif_path: str = "",
                 run_id: str = "") -> dict[str, Any]:
    """Revalidate a full xafs-fit-v4 file and optionally verify local input hashes."""
    return core.validate_fit(fit_path=fit_path, exafs_path=exafs_path or None,
        cif_path=cif_path or None, run_id=run_id or None)


@mcp.tool()
def compare_fits(fit_paths: list[str], run_id: str = "", requested_quantities: list[str] | None = None) -> dict[str, Any]:
    """Compare 2-20 fits, refusing numerical ranking across incompatible conditions."""
    return core.compare_fits(fit_paths, requested_quantities=requested_quantities, run_id=run_id or None)


@mcp.tool()
def export_evidence_bundle(fit_path: str, output_dir: str, audit_path: str = "",
                           include_inputs: bool = True, run_id: str = "") -> dict[str, Any]:
    """Export a hash-verified fit, validation, audit, and input evidence bundle."""
    return core.export_evidence_bundle(fit_path, output_dir,
        audit_path=audit_path or None, include_inputs=include_inputs,
        run_id=run_id or None)


def main() -> None:
    # Windows native BLAS initialization can block when first loaded after
    # stdio's background I/O threads have started. Load the scientific runtime
    # before entering the transport; any dependency output belongs on stderr.
    with redirect_stdout(sys.stderr):
        import scipy.linalg  # noqa: F401
        import larch.xafs  # noqa: F401
        import larch.xrd.structure2feff  # noqa: F401
    mcp.run()


if __name__ == "__main__":
    main()
