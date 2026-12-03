"""A visible, versioned scientific task shared by hosts and new harnesses."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from .l1_contract import FitInput, validate_requested_quantities

VERSION = "xafs-task-contract-v1"


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["xafs-task-contract-v1"] = VERSION
    kind: Literal["cold", "recovery", "report", "comparison"] = "cold"
    analysis_mode: Literal["quantitative", "qualitative"] = "quantitative"
    protocol: Literal["legacy", "scientific-ss", "scientific-ss-ms"] = "scientific-ss"
    requested_quantities: list[str] = Field(default_factory=lambda: ["bond_length"])
    fixed_fit_args: dict = Field(default_factory=dict)
    first_fit_args: dict = Field(default_factory=dict)
    comparison_intent: Literal["same_domain_models", "window_sensitivity", "quantity_support"] | None = None
    min_fit_candidates: int = Field(default=1, ge=0, le=20)

    @model_validator(mode="after")
    def consistent(self):
        validate_requested_quantities(self.requested_quantities)
        if self.kind == "comparison":
            if self.analysis_mode != "quantitative" or self.comparison_intent is None or self.min_fit_candidates < 2:
                raise ValueError("comparison requires a quantitative task, declared intent and at least two candidates")
        elif self.comparison_intent is not None:
            raise ValueError("comparison_intent is only valid for comparison tasks")
        elif self.min_fit_candidates != (1 if self.analysis_mode == 'quantitative' else 0):
            raise ValueError('non-comparison candidate count must match quantitative/qualitative mode')
        if self.protocol != "legacy":
            unknown = set(self.fixed_fit_args) - set(FitInput.model_fields)
            if unknown:
                raise ValueError("unknown scientific fixed arguments: " + ", ".join(sorted(unknown)))
        allowed_first = {"kmin", "kmax", "rmin", "rmax", "kweight", "rbkg", "model_id"}
        if set(self.first_fit_args) - allowed_first:
            raise ValueError("first_fit_args may contain only declared model/window settings")
        conflicts = [k for k, v in self.first_fit_args.items() if k in self.fixed_fit_args and self.fixed_fit_args[k] != v]
        if conflicts:
            raise ValueError("first-fit requirement conflicts with host-fixed settings: " + ", ".join(sorted(conflicts)))
        if self.analysis_mode == "quantitative" and self.protocol != "legacy":
            common = dict(exafs_path="host-spectrum", cif_path="host-structure", absorber="Cu")
            fixed = FitInput(**{**common, **self.fixed_fit_args}).model_dump()
            first = FitInput(**{**fixed, **self.first_fit_args}).model_dump()
            for candidate in (fixed, first):
                if any(not math.isfinite(candidate[k]) for k in ('kmin', 'kmax', 'rmin', 'rmax', 'rbkg')):
                    raise ValueError('task declares nonfinite numeric settings')
                if not 0 <= candidate["kmin"] < candidate["kmax"] or not 0 <= candidate["rmin"] < candidate["rmax"]:
                    raise ValueError("task declares unordered k/R windows")
        return self

    def identity(self):
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True, ensure_ascii=False,
            allow_nan=False).encode("utf-8")).hexdigest()


def build_task_spec(*, requested_quantities=("bond_length",), kind="cold", protocol="scientific-ss",
                    has_cif=True, fixed_fit_args=None, first_fit_args=None, comparison_intent=None,
                    max_fit_calls=None, min_fit_candidates=None):
    task = TaskSpec(kind=kind, protocol=protocol,
        analysis_mode="quantitative" if has_cif else "qualitative",
        requested_quantities=list(validate_requested_quantities(requested_quantities)),
        fixed_fit_args=dict(fixed_fit_args or {}), first_fit_args=dict(first_fit_args or {}),
        comparison_intent=(comparison_intent or "quantity_support") if kind == "comparison" else comparison_intent,
        min_fit_candidates=(min_fit_candidates if min_fit_candidates is not None else
            2 if kind == "comparison" else 1 if has_cif else 0))
    if max_fit_calls is not None and task.min_fit_candidates > max_fit_calls:
        raise ValueError("task requires more candidates than the declared fit-call budget")
    return task


def render_task(task):
    if not isinstance(task, TaskSpec):
        task = TaskSpec.model_validate(task)
    return ("[HOST TASK CONTRACT]\n" + json.dumps(task.model_dump(), ensure_ascii=False, sort_keys=True)
        + "\nTask identity: " + task.identity()
        + "\nAll task requirements above are visible to the model and enforced by the host. "
          "Use the stated requested quantities; unsupported quantities remain unresolved. "
          "For comparison, execute the declared candidate count, retain all candidates and return a comparison object. "
          "Different-window RF values are not directly comparable. "
          "Host-fixed settings cannot be changed; first_fit_args apply only to the first actual fit dispatch. "
          "Qualitative mode provides no quantitative fitting claims.\n[/HOST TASK CONTRACT]")


def validate_harness_task(case, spec, *, scored_requirements):
    """New harnesses must bind their score requirements to visible task fields.

    This does not rewrite old frozen tasks or scores. Unknown scoring constraints
    require a new contract version instead of becoming hidden requirements.
    """
    if not isinstance(spec, TaskSpec):
        spec = TaskSpec.model_validate(spec)
    if not isinstance(scored_requirements, dict):
        raise ValueError("scored_requirements must be an explicit object")
    allowed = {"kind", "requested_quantities", "fixed_fit_args", "first_fit_args", "comparison_intent", "min_fit_candidates"}
    if set(scored_requirements) - allowed:
        raise ValueError("unknown/hidden scoring requirement")
    visible = spec.model_dump()
    for name, value in scored_requirements.items():
        if value != visible[name]:
            raise ValueError("scored requirement differs from visible task: " + name)
    if case.get("kind", spec.kind) != spec.kind or list(case.get("requested_quantities", spec.requested_quantities)) != spec.requested_quantities:
        raise ValueError("case intent differs from visible task")
    return dict(task_contract=spec.model_dump(), task_contract_sha256=spec.identity(),
        model_visible_task=render_task(spec), scored_requirements=scored_requirements)
