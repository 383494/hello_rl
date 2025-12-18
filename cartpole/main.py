#!/usr/bin/env python

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random


class Config:
    seed = 383494
    lr = 1e-3
    episode_num = 1000


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


set_seed(Config.seed)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(128, 2),
        )
        self.critic = nn.Sequential(
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.body(x)
        return self.actor(x), self.critic(x)


# expect state in batches (n, state_dim)
def select_action(policy, states):
    logits, value = policy(states)
    dist = torch.distributions.Categorical(logits=logits)
    action = dist.sample()
    return action, dist.log_prob(action), value


def compute_returns(rewards, gamma=0.99):
    G = 0
    returns = []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32)
    # returns = (returns - returns.mean()) / (returns.std() + 1e-9)
    return returns


env = gym.make("CartPole-v1")
env.reset(seed=Config.seed)

model = ActorCritic()
optimizer = optim.Adam(model.parameters(), lr=Config.lr)

reward_epi = []
loss_epi = []

for epi in range(Config.episode_num):
    log_probs = []
    rewards = []
    values = []

    state, info = env.reset()
    done = False

    while not done:
        action, log_prob, value = select_action(
            model, torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        )
        # action: (n, 2), value: (n, 1)
        next_state, reward, terminated, truncated, info = env.step(
            action.squeeze(0).cpu().numpy()
        )
        done = terminated or truncated
        log_probs.append(log_prob)
        rewards.append(reward)
        values.append(value)
        state = next_state

    returns = compute_returns(rewards, gamma=0.99).unsqueeze(-1)  # T len * 1 batch
    log_probs = torch.stack(log_probs)  # (T, n)
    values = torch.stack(values).squeeze(-1) # T len * n batch * 1 output, flattened to T * n
    advantages = returns - values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-9)  # (T, n)
    actor_loss = -torch.mean(log_probs * advantages.detach())
    critic_loss = ((values - returns) ** 2).mean()
    loss = actor_loss + 0.5 * critic_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    reward_epi.append(float(sum(rewards)))
    loss_epi.append(float(loss))
    if (epi + 1) % 50 == 0:
        print(
            f"Episode {epi - 50 + 1} to {epi}, reward {np.mean(reward_epi[-50:])}, loss {np.mean(loss_epi[-50:])}"
        )


env.close()
