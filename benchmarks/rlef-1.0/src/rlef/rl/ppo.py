"""Small PPO implementation: stored-action likelihoods, masks, GAE and rollout updates."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, Categorical


class PPO:
    def __init__(self, obs_dim, action_dim, continuous=False, hidden=64, seed=0, device="cpu"):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.continuous = continuous
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
        ).to(self.device)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        ).to(self.device)
        self.log_std = (
            nn.Parameter(torch.full((action_dim,), -1.6, device=self.device)) if continuous else None
        )
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        if continuous:
            params.append(self.log_std)
        self.parameters = params
        self.optimizer = torch.optim.Adam(params, lr=3e-4)
        self.buffer = []
        self.updates = 0
        self.rng = np.random.default_rng(seed)

    def distribution(self, obs, mask=None):
        logits = self.actor(obs)
        if self.continuous:
            return Normal(logits, self.log_std.clamp(-4, 1).exp())
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        return Categorical(logits=logits)

    @staticmethod
    def squashed_logp(distribution, latent):
        # Stable log(1-tanh(u)^2), evaluates the STORED Gaussian sample.
        correction = 2 * (
            np.log(2) - latent - torch.nn.functional.softplus(-2 * latent)
        )
        return (distribution.log_prob(latent) - correction).sum(-1)

    @torch.no_grad()
    def act(self, obs, mask=None):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        m = None if mask is None else torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        dist = self.distribution(o, m)
        raw = dist.sample()
        if self.continuous:
            action, logp = torch.tanh(raw).cpu().numpy(), self.squashed_logp(dist, raw)
            stored = raw.cpu().numpy()
        else:
            action, logp, stored = int(raw), dist.log_prob(raw), int(raw)
        return action, float(logp), float(self.critic(o).squeeze()), stored

    @torch.no_grad()
    def value(self, obs):
        return float(self.critic(torch.as_tensor(obs, dtype=torch.float32, device=self.device)).squeeze())

    def observe(
        self, obs, stored_action, logp, value, reward, next_value, done, mask=None
    ):
        self.buffer.append(
            (
                np.array(obs, copy=True),
                stored_action,
                logp,
                value,
                reward,
                next_value,
                done,
                None if mask is None else mask.copy(),
            )
        )

    def evaluate_actions(self, obs, stored, masks=None):
        dist = self.distribution(obs, masks)
        logp = (
            self.squashed_logp(dist, stored)
            if self.continuous
            else dist.log_prob(stored)
        )
        entropy = dist.entropy().sum(-1) if self.continuous else dist.entropy()
        return logp, entropy

    def update(self):
        if not self.buffer:
            return {}
        b = self.buffer
        adv = np.zeros(len(b), np.float32)
        last = 0.0
        for i in reversed(range(len(b))):
            _, _, _, value, reward, nv, done, _ = b[i]
            delta = reward + 0.99 * nv - value
            last = delta + 0.99 * 0.95 * (not done) * last
            adv[i] = last
        returns = adv + np.asarray([x[3] for x in b])
        obs = torch.as_tensor(np.asarray([x[0] for x in b]), dtype=torch.float32, device=self.device)
        acts = torch.as_tensor(
            np.asarray([x[1] for x in b]),
            dtype=torch.float32 if self.continuous else torch.long,
            device=self.device,
        )
        old = torch.as_tensor([x[2] for x in b], dtype=torch.float32, device=self.device)
        masks = (
            None
            if self.continuous
            else torch.as_tensor(np.asarray([x[7] for x in b]), dtype=torch.bool, device=self.device)
        )
        advantages = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), device=self.device)
        target = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        losses = []
        for _ in range(4):
            for ids in np.array_split(
                self.rng.permutation(len(b)), max(1, int(np.ceil(len(b) / 64)))
            ):
                logp, entropy = self.evaluate_actions(
                    obs[ids], acts[ids], None if masks is None else masks[ids]
                )
                ratio = (logp - old[ids]).exp()
                objective = torch.minimum(
                    ratio * advantages[ids], ratio.clamp(0.8, 1.2) * advantages[ids]
                )
                vf = (self.critic(obs[ids]).squeeze(-1) - target[ids]).square().mean()
                loss = -objective.mean() + 0.5 * vf - 0.005 * entropy.mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters, 0.5)
                self.optimizer.step()
                losses.append(float(loss.detach()))
        self.updates += 1
        self.buffer = []
        return dict(update=self.updates, loss=float(np.mean(losses)))
