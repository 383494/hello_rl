#!/usr/bin/env python

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random

SEED = 383494


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.model(x)


def select_action(policy, state):
    state = torch.tensor(state, dtype=torch.float32)
    logits = policy(state)
    probs = torch.softmax(logits, dim=-1)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()
    return action.item(), dist.log_prob(action)


def compute_returns(rewards, gamma=0.99):
    G = 0
    returns = []
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32)
    returns = (returns - returns.mean()) / (returns.std() + 1e-9)
    return returns


env = gym.make("CartPole-v1")
env.reset(seed=SEED)

policy = Policy()
optimizer = optim.Adam(policy.parameters(), lr=3e-3)

reward_epi = []
loss_epi = []

for epi in range(100):
    log_probs = []
    rewards = []

    state, info = env.reset()
    done = False

    while not done:
        action, log_prob = select_action(policy, state)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        log_probs.append(log_prob)
        rewards.append(reward)
        state = next_state

    returns = compute_returns(rewards, gamma=0.99)
    log_probs = torch.stack(log_probs)
    loss = -torch.sum(log_probs * returns)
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
