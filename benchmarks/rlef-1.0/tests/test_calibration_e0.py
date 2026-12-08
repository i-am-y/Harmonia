"""Calibration E0 follows scatterer chemistry without sharing path geometry."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rlef.config import Settings
from rlef.fitting.physics import FitProblem
from rlef.fitting.model import PathSpec, PathGroup
from rlef.fitting.parameterization import (
    CALIBRATION_PARAMETERIZATION, calibration_parameterization_sha256,
    validate_calibration_parameterization,
)


def problem_for(atoms=("O", "O", "S"), calibration=True):
    problem = object.__new__(FitProblem)
    problem.settings = Settings()
    problem.physical = problem.settings.physics
    problem.physical.calibrate_s02 = calibration
    paths = [
        PathSpec(f"p{j}", f"path{j}", 2 + j / 10, j + 1, j, 1 / len(atoms),
                 2, "SS", (atom,), 1.0)
        for j, atom in enumerate(atoms)
    ]
    problem.model = SimpleNamespace(groups=[
        PathGroup(path.id, [path], "SS", path.atoms) for path in paths
    ])
    problem.paths = paths
    problem.indices = [[j] for j in range(len(paths))]
    problem.required_subset = tuple(range(len(paths))) if calibration else None
    problem.n_idp = 20.0
    problem.max_groups = len(paths)
    problem.dtype = torch.float64
    problem.device = torch.device("cpu")
    return problem


def test_same_element_across_sites_shares_only_e0():
    problem = problem_for()
    subset = (0, 1, 2)
    mapping = problem.path_parameter_names(subset)
    assert [row["de0"] for row in mapping] == ["de0_O", "de0_O", "de0_S"]
    assert len({row["dr"] for row in mapping}) == 3
    assert len({row["sigma2"] for row in mapping}) == 3
    assert problem.n_varys(subset) == 9  # one S02, six path parameters, two E0s
    names = problem.parameter_names(subset)
    assert len(names) == len(set(names)) == 9
    initial = problem.physical_values(subset, problem.initial(subset))
    assert dict(zip(names, initial))["s02"] == pytest.approx(0.85)
    assert all(dict(zip(names, initial))[row["sigma2"]] == pytest.approx(.006)
               for row in mapping)


def test_calibration_score_counts_unique_e0_not_path_rows():
    problem = problem_for()
    expected = np.log(.01) + 9 * np.log(20) / 20
    assert problem.score(.01, 3) == pytest.approx(expected)
    assert problem.score(.01, (0, 1, 2)) == pytest.approx(expected)
    with pytest.raises(ValueError, match="complete first shell"):
        problem.score(.01, 2)
    with pytest.raises(ValueError, match="distinct scattering-element count"):
        problem.physical.n_varys(3)
    assert problem.physical.n_varys(3, 2) == 9


def test_target_parameter_names_and_amplitude_stride_are_unchanged():
    problem = problem_for(calibration=False)
    subset = (0, 1, 2)
    assert problem.parameter_names(subset) == [
        name for j in range(3) for name in (f"a{j}", f"dr{j}", f"ss{j}", f"de0_{j}")
    ]
    assert problem.n_varys(subset) == 12
    assert len({row["de0"] for row in problem.path_parameter_names(subset)}) == 3


def test_tensor_and_larch_use_same_shared_binding(monkeypatch):
    problem = problem_for()
    subset = (0, 1, 2)
    names = problem.parameter_names(subset)
    values = dict(s02=.8, dr0=.01, ss0=.005, de0_O=2.,
                  dr1=-.03, ss1=.012, dr2=.02, ss2=.007, de0_S=-3.)
    captured = []

    class Forward:
        def chi_unit(self, index, theta):
            captured.append(theta)
            return theta.sum(-1)[:, None].expand(-1, 4)

    problem.fm = Forward()
    x = torch.tensor(problem.normalize(subset, [values[name] for name in names]),
                     dtype=torch.float64, requires_grad=True)
    chi = problem.model_chi_tensor(subset, x)
    assert [float(t[0, 2].detach()) for t in captured] == pytest.approx([2, 2, -3])
    assert [float(t[0, 0].detach()) for t in captured] == pytest.approx([.01, -.03, .02])
    assert [float(t[0, 1].detach()) for t in captured] == pytest.approx([.005, .012, .007])
    gradient = torch.autograd.grad(chi.sum(), x)[0]
    assert len(gradient) == 9 and torch.isfinite(gradient).all()
    assert float(gradient[names.index("de0_O")]) == pytest.approx(4 * .8 * (1/3 + 2/3) * 10)
    assert float(gradient[names.index("de0_S")]) == pytest.approx(4 * .8 * 1 * 10)

    import rlef.fitting.physics as module
    monkeypatch.setattr(module, "feffpath", lambda path, **kw: SimpleNamespace(path=path, **kw))
    monkeypatch.setattr(module, "feffit_dataset", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(problem, "transform", lambda: None)
    problem.group = SimpleNamespace()
    parameters, dataset = problem.larch_inputs(subset, [values[name] for name in names])
    assert [path.e0 for path in dataset.pathlist] == ["de0_O", "de0_O", "de0_S"]
    assert [path.deltar for path in dataset.pathlist] == ["dr0", "dr1", "dr2"]
    assert [path.sigma2 for path in dataset.pathlist] == ["ss0", "ss1", "ss2"]
    assert [path.s02 for path in dataset.pathlist] == [
        f"s02*{path.degen * path.weight:.16g}*a{j}" for j, path in enumerate(problem.paths)
    ]
    assert not any(getattr(parameters, f"a{j}").vary for j in range(3))
    assert sum(getattr(parameters, name).vary for name in names) == 9


def test_information_budget_keeps_all_paths_and_uses_chemical_count(monkeypatch):
    from rlef.preprocess.diagnostic import DiagnosticFitProblem

    def initialize(self, group, model, settings, *args, **kwargs):
        self.group, self.model, self.settings = group, model, settings
        self.physical, self.n_idp = settings.physics, 8.7

    monkeypatch.setattr(DiagnosticFitProblem, "__init__", initialize)
    source = problem_for(("O", "O"))
    actual = FitProblem(None, source.model, source.settings, 2, 14.5, 1.9635)
    assert actual.n_varys((0, 1)) == 6
    assert actual.feasible((0, 1))
    assert not actual.feasible((0,))
    mixed = problem_for(("O", "S"))
    with pytest.raises(ValueError, match="7 free parameters.*8.7 - 2 = 6.7"):
        FitProblem(None, mixed.model, mixed.settings, 2, 14.5, 1.9635)


def test_obsolete_binding_records_cannot_transfer_s02():
    current = dict(
        calibration_scope="first_shell",
        calibration_parameterization=deepcopy(CALIBRATION_PARAMETERIZATION),
        calibration_parameterization_sha256=calibration_parameterization_sha256(),
    )
    validate_calibration_parameterization(current)
    with pytest.raises(ValueError, match="Recompute older"):
        validate_calibration_parameterization(dict(calibration_scope="first_shell"))
    current["calibration_parameterization"]["deltaR"] = "shared"
    with pytest.raises(ValueError, match="Recompute older"):
        validate_calibration_parameterization(current)
