from DQN.Service.serve import FrameCollector
from DQN.model.modern_model import ModernDQN, action_select
from DQN.envs.envs import GameEnv
from DQN.conf.conf import Config

import argparse
import datetime
import math
import os
import sys

# 手动处理根目录和 src 目录路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'plane_war_rl', 'src'))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.tensorboard import SummaryWriter

GAMMA = 0.995
STACK_SIZE = Config.stack_size

# 使用项目根目录拼接路径，避免 D:\ 这种硬编码
config_path = os.path.join(project_root, 'plane_war_rl', 'config', 'game_config.yaml')
with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on device: {device}")

env = GameEnv(config)
obs_dim = env.obs_dim
act_dim = env.action_space.n
print(f"Observation Dim: {obs_dim}, Action Dim: {act_dim}")

Buffer = FrameCollector()

policy_net = ModernDQN(obs_dim, act_dim, stack_size=STACK_SIZE).to(device)
target_net = ModernDQN(obs_dim, act_dim, stack_size=STACK_SIZE).to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

print(f"Network Input Dim: {policy_net.input_dim} (obs_dim={obs_dim} x stack_size={STACK_SIZE})")

optimizer = optim.Adam(policy_net.parameters(), lr=0.0001)
criterion = nn.SmoothL1Loss()

parser = argparse.ArgumentParser(description="Modern DQN Training Script")
parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
parser.add_argument("--log-dir", type=str, default=None, help="Custom TensorBoard log directory")
args = parser.parse_args()

if args.log_dir:
    log_dir = args.log_dir
else:
    log_dir = os.path.join("runs", "dqn_modern_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"), "obs_dim=108")

writer = SummaryWriter(log_dir)
print(f"TensorBoard logging to {log_dir}")


def optimize(batch_size):
    if len(Buffer) < batch_size:
        return 0.0

    state_batch, action_batch, reward_batch, next_state_batch, done_batch = Buffer.sample(batch_size)

    state_batch = torch.tensor(state_batch, device=device, dtype=torch.float)
    action_batch = torch.tensor(action_batch, device=device, dtype=torch.long).unsqueeze(1)
    reward_batch = torch.tensor(reward_batch, device=device, dtype=torch.float).unsqueeze(1)
    next_state_batch = torch.tensor(next_state_batch, device=device, dtype=torch.float)
    done_batch = torch.tensor(done_batch, device=device, dtype=torch.float).unsqueeze(1)

    q_values = policy_net(state_batch).gather(1, action_batch)

    with torch.no_grad():
        next_q_values = target_net(next_state_batch).max(1)[0].unsqueeze(1)
        expected_q_values = reward_batch + (GAMMA * next_q_values * (1 - done_batch))

    loss = criterion(q_values, expected_q_values)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=2)
    optimizer.step()

    return loss.item()


BATCH_SIZE = 128
NUM_EPISODES = 5000
TARGET_UPDATE = 1000
EPSILON_START = 0.6
EPSILON_DECAY = 500000
SAVE_INTERVAL = 50

total_steps = 0
best_reward = -float("inf")
start_episode = 0

if args.resume:
    if os.path.isfile(args.resume):
        print(f"Loading checkpoint '{args.resume}'")
        checkpoint = torch.load(args.resume, map_location=device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            policy_net.load_state_dict(checkpoint["model_state_dict"])
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_episode = checkpoint.get("episode", 0) + 1
            total_steps = checkpoint.get("total_steps", 0)
            best_reward = checkpoint.get("best_reward", -float("inf"))
            print(f"Resumed from episode {start_episode}, steps {total_steps}")
        else:
            policy_net.load_state_dict(checkpoint)
            print("Loaded legacy model weights. Resetting optimizer/steps.")

        target_net.load_state_dict(policy_net.state_dict())
    else:
        print(f"Warning: Checkpoint '{args.resume}' not found!")

for i_episode in range(start_episode, NUM_EPISODES):
    initial_obs, _ = env.reset()
    stacked_state = Buffer.reset(initial_obs)

    done = False
    total_reward = 0
    losses = []

    while not done:
        total_steps += 1

        state_tensor = torch.tensor(stacked_state, device=device, dtype=torch.float)
        with torch.no_grad():
            q_values = policy_net(state_tensor)

        bias = -math.log(EPSILON_START)
        epsilon = math.exp(-(total_steps / EPSILON_DECAY + bias))

        action = action_select(EPSILON_START, total_steps, q_values, EPSILON_DECAY)
        if isinstance(action, torch.Tensor):
            action = action.item()

        next_obs, reward, terminated, truncated, _ = env.step(action, is_train=True)
        done = terminated or truncated

        stacked_state = Buffer.step(next_obs, action, reward, done)
        total_reward += reward

        loss_v = optimize(BATCH_SIZE)
        if loss_v != 0.0:
            losses.append(loss_v)

    if i_episode % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())

    avg_loss = np.mean(losses) if losses else 0

    writer.add_scalar("Train/Reward", total_reward, i_episode)
    writer.add_scalar("Train/Loss", avg_loss, i_episode)
    writer.add_scalar("Train/Epsilon", epsilon, i_episode)
    writer.add_scalar("Train/Steps", total_steps, i_episode)

    print(f"Episode {i_episode}, Steps: {total_steps}, Reward: {total_reward:.2f}, Loss: {avg_loss:.5f}, Eps: {epsilon:.4f}")

    if total_reward > best_reward:
        best_reward = total_reward
        if not os.path.exists("weights"):
            os.makedirs("weights")

        torch.save(
            {
                "episode": i_episode,
                "total_steps": total_steps,
                "model_state_dict": policy_net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_reward": best_reward,
                "arch": "modern_dueling_resmlp",
            },
            "weights/best_dqn_modern.pth",
        )
        print(f"New best model saved with reward: {best_reward:.2f}")

    if i_episode % SAVE_INTERVAL == 0:
        if not os.path.exists("weights"):
            os.makedirs("weights")
        save_path = f"weights/dqn_modern_ep{i_episode}.pth"

        torch.save(
            {
                "episode": i_episode,
                "total_steps": total_steps,
                "model_state_dict": policy_net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_reward": best_reward,
                "arch": "modern_dueling_resmlp",
            },
            save_path,
        )
        print(f"Checkpoint saved to {save_path}")

writer.close()
