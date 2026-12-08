# Method and scientific scope

## Local decisions around a numerical fitter

RLEF uses an ARR organization: automatic numerical fitting (A), reinforcement
learning for parameter proposals (R), and reinforcement learning for path
selection (R). Each policy is initialized and trained on the current task.
There is no pretrained model or transfer of learned weights between samples.

1. Read μ(E), identify/override the edge, apply Larch pre-edge normalization
   and background removal, and inspect candidate k/R windows.
2. Generate FEFF candidates from the structural input, retaining site weights,
   degeneracies and scattering identities.
3. Start path search from a greedy numerical baseline. Discrete PPO proposes
   path changes subject to feasibility and the independent-information budget.
4. Screen candidates using variable projection and Adam. Continuous PPO
   refines parameter proposals within the same physical representation.
5. Run the final constrained Larch fit on selected candidates. Rank completed
   candidates by diagnostic status and the internal complexity-aware objective.
   Save alternative candidates and failures for inspection.

The internal search objective is not the separate research benchmark's Q score.
PPO is based on clipped policy updates; see the [original PPO paper](https://arxiv.org/abs/1707.06347).
The numerical fitting/statistical context is described in [Larch FEFFIT](https://xraypy.github.io/xraylarch/xafs_feffit.html).

## Parameterization

| Quantity | Standard calibration | Subsequent target |
|---|---|---|
| S₀² | One global free parameter, 0.6 ≤ S₀² < 1 | Fixed to the selected value |
| Coordination/amplitude | CIF degeneracy and site fractions fixed | Independent path multiplier of CIF degeneracy |
| ΔR | Independent per path; default ±0.10 Å | Independent per path; same bounds |
| σ² | Independent per path; default 0.003–0.020 Å² | Independent per path; same bounds |
| ΔE₀ | Shared exactly by scattering element, including across absorber sites | Independent per path; default ±10 eV |

The target amplitude multiplier defaults to [0.5, 1.5]; it is not an absolute
coordination number. Joint fitting uses k weights 1, 2 and 3. The conservative
information estimate is `Nind = 1 + 2 Δk ΔR / π`, with a default two-parameter
margin. The same spectrum with several k weights does not multiply Nind.

## Complete-first-shell calibration

The standard is fitted only over its first-shell window. All required split
single-scattering contributions and absorber-site fractions are preserved.
The FEFF/CIF mapping and FT isolation are checked explicitly. Calibration uses
a fixed complete path set, while continuous refinement and final numerical
fitting remain active. It is not a one-path assumption and not a PPO path-pruning
task. Insufficient independent information is reported as infeasible.

## σ² prior

The supplied research prior includes a global floor of 0.003 Å². For a selected
second-shell path, the lower limit also uses the maximum of `σ² − u(σ²)` over
the complete first-shell paths at that same absorber site. Missing uncertainty
does not become zero. Multiple scattering is not counted as another coordination
shell. Changing `--sigma2-min` alone does not disable the built-in shell prior.

This is a study-specific assumption, not a universal room-temperature Debye
limit. Applications to other materials or temperatures require an explicit
assessment and a versioned change to the prior if needed.

## Uncertainty and conclusions

The package retains Larch uncertainty/correlation diagnostics and flags
unidentifiable or boundary-limited solutions. Target uncertainties are
conditional on a fixed S₀². The standard's uncertainty and provenance are
saved separately; complete calibration-error propagation is not implemented
automatically in the target error bars.

`accepted` means the implemented diagnostic checks passed. It is not proof of
true structural parameters, a unique path set or global optimality. Poor
background subtraction, an inappropriate CIF, unresolved coordination shells,
low information content and correlated parameters can invalidate an otherwise
small residual. Cross-seed and alternative-model checks remain useful.

No claim that ARR or PPO is universally superior is made by this release.
The earlier model-comparison data, Q/M benchmark scores and formal full-dataset
evaluation are separate research artifacts, not packaged evidence of accuracy.
