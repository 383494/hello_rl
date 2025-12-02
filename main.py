#!/usr/bin/env python

import gymnasium as gym
import torch

env = gym.make("CartPole-v1", render_mode="human")

state, info = env.reset()

for step in range(200):
    action = env.action_space.sample()
    next_state, reward, terminated, truncated, info = env.step(action)
    env.render()
    if terminated or truncated:
        print("Episode finished at step:", step)
        break

    state = next_state
    
env.close()
