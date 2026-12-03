"""Tool registry for the XAFS agent (L1 fitting tools)."""

from .exafs_tools import fit_exafs as legacy_fit_exafs, list_exafs_paths as legacy_list_exafs_paths, read_xas_edge
from .exafs_validation import validate_exafs_fit

# Order matters for the model's tool menu: cheap/structural first.
LEGACY_TOOLS = [legacy_list_exafs_paths, legacy_fit_exafs, validate_exafs_fit, read_xas_edge]
from ..config import XafsConfig
from .scientific_tools import make_scientific_tools
_SCIENTIFIC_TOOLS = make_scientific_tools(XafsConfig())
list_exafs_paths, fit_exafs = _SCIENTIFIC_TOOLS[:2]
EXAFS_TOOLS = _SCIENTIFIC_TOOLS + [read_xas_edge]

# The post-trained fitter's training toolset: EXACTLY these three tools, in
# this order (the SFT dataset used only these names). The hybrid build serves
# this menu to the trained model — it never saw read_xas_edge or
# recall_experience during training.
TRAINING_TOOLS = [legacy_list_exafs_paths, legacy_fit_exafs, validate_exafs_fit]

__all__ = ["EXAFS_TOOLS", "TRAINING_TOOLS", "fit_exafs", "list_exafs_paths",
           "read_xas_edge", "validate_exafs_fit"]
