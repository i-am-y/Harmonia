"""Orchestrate path PPO -> parameter PPO -> constrained FEFFIT -> diagnostics."""

import time
from ..rl.search import select_paths, refine_parameters
from .gates import assess


def run_fit_workflow(problem):
    t0 = time.perf_counter()
    ranked, meta = select_paths(problem)
    primary, refine = refine_parameters(problem, ranked[0])
    proposals = [primary] + ranked[1 : problem.settings.rl.final_candidates]
    results, errors = [], []
    for proposed in proposals:
        try:
            candidate, out, text = problem.fit_larch(proposed)
            quality = assess(problem, candidate, out)
            results.append((candidate, out, text, quality))
            print(
                f"[fit] {len(candidate.subset)} groups, R={candidate.r:.5g}, score={candidate.score:.4g}, {quality['status']}",
                flush=True,
            )
        except Exception as exc:
            errors.append(
                dict(subset=list(proposed.subset), error=f"{type(exc).__name__}: {exc}")
            )
    if not results:
        raise RuntimeError(f"Every final fit failed: {errors}")
    # Prefer a supported model to an unidentifiable model with a smaller residual.
    priority = {"accepted": 0, "review": 1, "indeterminate": 2, "failed": 3}
    chosen = min(results, key=lambda r: (priority[r[3]["status"]], r[0].score))
    # If FEFFIT reranking selects an alternative, it also receives continuous RL.
    if chosen[0].subset != primary.subset:
        try:
            refined, refine2 = refine_parameters(problem, chosen[0])
            candidate, out, text = problem.fit_larch(refined)
            quality = assess(problem, candidate, out)
            if (priority[quality["status"]], candidate.score) <= (
                priority[chosen[3]["status"]],
                chosen[0].score + 1e-8,
            ):
                chosen = candidate, out, text, quality
            refine["alternative_refinement"] = refine2
        except Exception as exc:
            errors.append(
                dict(
                    subset=list(chosen[0].subset),
                    stage="alternative_refinement",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return dict(
        candidate=chosen[0],
        out=chosen[1],
        text=chosen[2],
        quality=chosen[3],
        alternatives=[
            dict(subset=list(c.subset), r=c.r, score=c.score, quality=q)
            for c, o, t, q in results
        ],
        meta=meta,
        refine=refine,
        errors=errors,
        wall_time=time.perf_counter() - t0,
    )
