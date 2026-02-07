"""简化的对比测试"""
import sys
sys.path.append(r'd:\code\demo')
sys.path.append(r'd:\code\demo\plane_war_rl\src')
sys.path.append(r'd:\code\demo\PPO')

import yaml
import numpy as np
import torch

with open(r'd:\code\demo\plane_war_rl\config\game_config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

results = []

# PPO
print('=== PPO TEST ===')
from train_ppo import PlaneWarEnv
from stable_baselines3 import PPO
ppo_env = PlaneWarEnv(config)
ppo_model = PPO.load(r'd:\code\demo\PPO\models\best_model.zip')

ppo_kills = []
ppo_frames = []
for i in range(5):
    obs, _ = ppo_env.reset()
    done = False
    while not done:
        action, _ = ppo_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = ppo_env.step(action)
        done = terminated or truncated
    ppo_kills.append(ppo_env.engine.kill_count)
    ppo_frames.append(ppo_env.engine.frame_count)
    print(f'PPO Round {i+1}: Kills={ppo_env.engine.kill_count}, Frames={ppo_env.engine.frame_count}')

print(f'PPO Avg: Kills={np.mean(ppo_kills):.1f}, Frames={np.mean(ppo_frames):.0f}')
results.append(('PPO', np.mean(ppo_kills), np.mean(ppo_frames)))

# DQN
print()
print('=== DQN TEST ===')
from DQN.envs.envs import GameEnv
from DQN.model.model import DQN
from DQN.conf.conf import Config
from DQN.Service.serve import FrameStacker

dqn_env = GameEnv(config)
device = torch.device('cpu')

checkpoint = torch.load(r'd:\code\demo\weights\dqn_ep850.pth', map_location=device)
state_dict = checkpoint['model_state_dict']
dqn_model = DQN(167, 15, stack_size=4).to(device)
dqn_model.load_state_dict(state_dict)
dqn_model.eval()

frame_stacker = FrameStacker(4)

dqn_kills = []
dqn_frames = []
for i in range(5):
    obs, _ = dqn_env.reset()
    frame_stacker.reset(obs)
    done = False
    while not done:
        stacked = frame_stacker.get_stacked_state()
        state_tensor = torch.tensor(stacked, device=device, dtype=torch.float)
        with torch.no_grad():
            action = dqn_model(state_tensor).argmax().item()
        obs, reward, terminated, truncated, _ = dqn_env.step(action)
        frame_stacker.push(obs)
        done = terminated or truncated
    dqn_kills.append(dqn_env.engine.kill_count)
    dqn_frames.append(dqn_env.engine.frame_count)
    print(f'DQN Round {i+1}: Kills={dqn_env.engine.kill_count}, Frames={dqn_env.engine.frame_count}')

print(f'DQN Avg: Kills={np.mean(dqn_kills):.1f}, Frames={np.mean(dqn_frames):.0f}')
results.append(('DQN', np.mean(dqn_kills), np.mean(dqn_frames)))

# 保存结果
print()
print('='*50)
print('COMPARISON SUMMARY')
print('='*50)
print(f"{'Model':<10} {'Avg Kills':<15} {'Avg Frames':<15}")
print('-'*50)
for name, kills, frames in results:
    print(f"{name:<10} {kills:<15.1f} {frames:<15.0f}")
