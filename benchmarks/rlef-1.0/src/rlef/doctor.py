"""Check an installation without running FEFF or training a policy."""
import argparse
import importlib
import importlib.metadata
import json
import sys


def inspect_install(font_family="Arial", device="cpu"):
    from . import __version__
    checks = []
    modules = {"numpy": "numpy", "scipy": "scipy", "torch": "torch",
               "xraylarch": "larch", "xraydb": "xraydb", "pymatgen": "pymatgen.core",
               "lmfit": "lmfit", "matplotlib": "matplotlib"}
    for distribution, module in modules.items():
        try:
            version = importlib.metadata.version(distribution)
            importlib.import_module(module)
            checks.append(dict(name=distribution, ok=True, detail=version))
        except Exception as error:
            checks.append(dict(name=distribution, ok=False, detail=f"{type(error).__name__}: {error}"))
    try:
        from ._engine.feff_io import find_feff6l
        checks.append(dict(name="feff6l", ok=True, detail=find_feff6l()))
    except Exception as error:
        checks.append(dict(name="feff6l", ok=False, detail=str(error)))
    try:
        from matplotlib.font_manager import findfont
        checks.append(dict(name="figure font", ok=True,
                           detail=findfont(font_family, fallback_to_default=False)))
    except Exception as error:
        checks.append(dict(name="figure font", ok=False,
                           detail=f"{error}. Install the font or select --font-family 'DejaVu Sans'."))
    try:
        import torch
        available = torch.cuda.is_available()
        ok = device == "cpu" or available
        detail = "CPU requested; CUDA available=" + str(available)
        if device == "cuda":
            detail = torch.cuda.get_device_name(0) if available else "CUDA requested but unavailable. Install a compatible CUDA PyTorch build and driver."
            if available:
                # Test an actual tensor operation, not just driver enumeration.
                value = torch.ones(4, device="cuda").square().sum().item()
                ok = value == 4
        checks.append(dict(name="device", ok=ok, detail=detail))
    except Exception as error:
        checks.append(dict(name="device", ok=False, detail=str(error)))
    return dict(software="RLEF", version=__version__, python=sys.version.split()[0],
                checks=checks, ready=all(c["ok"] for c in checks),
                scope="Dependency imports, FEFF executable discovery, font and device check. No spectral fit or FEFF subprocess is executed.")


def check_install(font_family="Arial", device="cpu"):
    report = inspect_install(font_family, device)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ready"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-family", default="Arial")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    return check_install(args.font_family, args.device)


if __name__ == "__main__":
    raise SystemExit(main())
