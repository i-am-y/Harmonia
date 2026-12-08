"""PPO path-group selection and continuous physical parameter refinement."""

import math
import numpy as np
from .ppo import PPO


def select_paths(problem):
    config = problem.settings.rl
    count = len(problem.model.groups)
    required = getattr(problem, "required_subset", None)
    if required is not None:
        candidate = problem.screen(required)
        return [candidate], dict(
            mode="fixed_complete_first_shell",
            reason="Known CIF coordination must remain complete during S02 calibration",
            env_steps=0,
            updates=0,
            unique_subsets=1,
            baseline_r=candidate.r,
            baseline_score=candidate.score,
            best_r=candidate.r,
            best_score=candidate.score,
            trace=[],
        )
    candidates = {}

    def evaluate(subset):
        result = problem.screen(subset)
        candidates[result.subset] = result
        return result

    # Reproducible feasible baseline; PPO may improve but cannot erase this anchor.
    current = min((evaluate((i,)) for i in range(count)), key=lambda c: c.score)
    while len(current.subset) < problem.max_groups:
        possible = [
            evaluate(tuple(sorted(current.subset + (i,))))
            for i in range(count)
            if i not in current.subset
        ]
        if not possible:
            break
        proposal = min(possible, key=lambda c: c.score)
        if proposal.score >= current.score - 1e-7:
            break
        current = proposal
    baseline = current
    static = np.asarray(
        [
            [g.reff / 6, min(g.importance / 100, 2), float(g.kind == "SS")]
            for g in problem.model.groups
        ],
        np.float32,
    ).ravel()

    def state(subset, score, step):
        membership = np.zeros(count, np.float32)
        membership[list(subset)] = 1
        return np.concatenate(
            [
                membership,
                static,
                [
                    np.clip(score, -20, 10) / 10,
                    len(subset) / max(1, problem.max_groups),
                    step / config.meta_horizon,
                ],
            ]
        ).astype(np.float32)

    def mask(subset):
        m = np.zeros(2 * count + 1, bool)
        for i in range(count):
            m[i] = i not in subset and len(subset) < problem.max_groups
            m[count + i] = i in subset and len(subset) > 1
        m[-1] = bool(subset)
        if not m.any():
            raise ValueError("No feasible path-selection action.")
        return m

    agent = PPO(4 * count + 3, 2 * count + 1, hidden=config.hidden, seed=config.seed, device=problem.device)
    trace, steps = [], 0
    for ep in range(config.meta_episodes):
        subset, cost = (), 0.0
        for t in range(config.meta_horizon):
            obs, legal = state(subset, cost, t), mask(subset)
            action, lp, value, stored = agent.act(obs, legal)
            next_subset = subset
            done = action == 2 * count or t + 1 == config.meta_horizon
            if action < count:
                next_subset = tuple(sorted(subset + (action,)))
            elif action < 2 * count:
                next_subset = tuple(i for i in subset if i != action - count)
            new = evaluate(next_subset)
            reward = np.clip(cost - new.score, -5, 5) - 0.01
            nobs = state(next_subset, new.score, t + 1)
            agent.observe(
                obs,
                stored,
                lp,
                value,
                float(reward),
                0 if done else agent.value(nobs),
                done,
                legal,
            )
            subset, cost = next_subset, new.score
            steps += 1
            if len(agent.buffer) >= config.rollout_steps:
                agent.update()
            if done:
                break
        best = min(candidates.values(), key=lambda c: c.score)
        if (ep + 1) % 8 == 0:
            agent.update()
        trace.append(
            dict(
                episode=ep + 1,
                env_steps=steps,
                updates=agent.updates,
                best_r=best.r,
                best_score=best.score,
                groups=len(best.subset),
            )
        )
        if (ep + 1) % 16 == 0:
            print(
                f"[RL paths] {ep+1}/{config.meta_episodes}, unique={len(candidates)}, best R={best.r:.5g}",
                flush=True,
            )
    agent.update()
    ranked = sorted(candidates.values(), key=lambda c: c.score)
    return ranked, dict(
        env_steps=steps,
        updates=agent.updates,
        unique_subsets=len(candidates),
        baseline_r=baseline.r,
        baseline_score=baseline.score,
        best_r=ranked[0].r,
        best_score=ranked[0].score,
        trace=trace,
    )


def refine_parameters(problem, candidate):
    config = problem.settings.rl
    subset = candidate.subset
    dimension = len(candidate.x)
    agent = PPO(
        dimension + 3,
        dimension,
        continuous=True,
        hidden=config.hidden,
        seed=config.seed + 1701,
        device=problem.device,
    )
    best = candidate
    current = candidate
    trace = []

    def state(x, r, t):
        return np.concatenate(
            [
                x,
                [
                    math.log(max(r, 1e-15)) / 10,
                    math.log(max(best.r, 1e-15)) / 10,
                    t / config.refine_horizon,
                ],
            ]
        ).astype(np.float32)

    step_in_episode = 0
    for step in range(config.refine_steps):
        if step_in_episode == 0:
            current = best
        obs = state(current.x, current.r, step_in_episode)
        action, lp, value, stored = agent.act(obs)
        # Feasible action projection is the same bounds map as in FEFFIT.
        next_x = np.clip(current.x + 0.12 * action, -1, 1)
        new = problem.candidate(subset, next_x, "continuous_ppo")
        reward = (
            np.clip(math.log(max(current.r, 1e-15) / max(new.r, 1e-15)), -2, 2) - 0.002
        )
        if new.r < best.r:
            best = new
            reward += 0.02
        step_in_episode += 1
        done = step_in_episode >= config.refine_horizon
        nobs = state(new.x, new.r, step_in_episode)
        agent.observe(
            obs,
            stored,
            lp,
            value,
            float(reward),
            0 if done else agent.value(nobs),
            done,
        )
        current = new
        if len(agent.buffer) >= config.rollout_steps:
            stats = agent.update()
            trace.append(dict(step=step + 1, best_r=best.r, **stats))
        if done:
            step_in_episode = 0
    agent.update()  # update a short final rollout too
    return best, dict(
        env_steps=config.refine_steps,
        updates=agent.updates,
        baseline_r=candidate.r,
        best_r=best.r,
        trace=trace,
        post_update_steps=max(0, config.refine_steps - config.rollout_steps),
    )
