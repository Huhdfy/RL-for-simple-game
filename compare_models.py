"""快速对比测试 DQN vs PPO"""
import sys
sys.path.append(r'd:\code\demo')
sys.path.append(r'd:\code\demo\plane_war_rl\src')
sys.path.append(r'd:\code\demo\PPO')

import yaml
import numpy as np
import torch

# 加载配置
with open(r'd:\code\demo\plane_war_rl\config\game_config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

NUM_ROUNDS = 20

# ========== PPO 测试 ==========
print("="*60)
print("PPO Model Evaluation")
print("="*60)

from train_ppo import PlaneWarEnv
from stable_baselines3 import PPO

ppo_env = PlaneWarEnv(config)
ppo_model = PPO.load(r'd:\code\demo\PPO\models\best_model.zip')

ppo_results = []
for i in range(NUM_ROUNDS):
    obs, _ = ppo_env.reset()
    done = False
    while not done:
        action, _ = ppo_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = ppo_env.step(action)
        done = terminated or truncated
    result = {
        'frames': ppo_env.engine.frame_count,
        'kills': ppo_env.engine.kill_count,
        'score': ppo_env.engine.score
    }
    ppo_results.append(result)
    print(f"Round {i+1}: Frames={result['frames']}, Kills={result['kills']}, Score={result['score']:.1f}")

print(f"\nPPO Average:")
print(f"  Frames: {np.mean([r['frames'] for r in ppo_results]):.0f}")
print(f"  Kills: {np.mean([r['kills'] for r in ppo_results]):.1f}")
print(f"  Score: {np.mean([r['score'] for r in ppo_results]):.1f}")

# ========== DQN 测试 ==========
print("\n" + "="*60)
print("DQN Model Evaluation") 
print("="*60)

from DQN.envs.envs import GameEnv
from DQN.model.model import DQN
from DQN.conf.conf import Config
from DQN.Service.serve import FrameStacker

dqn_env = GameEnv(config)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 使用帧堆叠的 DQN 模型
dqn_model_path = r'd:\code\demo\weights\dqn_ep2800.pth'
stack_size = Config.stack_size  # 4

try:
    checkpoint = torch.load(dqn_model_path, map_location=device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print(f"Loaded checkpoint from episode {checkpoint.get('episode', 'unknown')}")
    else:
        state_dict = checkpoint
    
    # 创建模型：167 × 4 = 668 输入维度
    base_obs = 108
    dqn_model = DQN(base_obs, dqn_env.action_space.n, stack_size=stack_size).to(device)
    dqn_model.load_state_dict(state_dict)
    dqn_model.eval()
    print(f"DQN input dim: {dqn_model.input_dim} (base={base_obs} × stack={stack_size})")
    
    # 帧堆叠器
    frame_stacker = FrameStacker(stack_size)
    
    dqn_results = []
    for i in range(NUM_ROUNDS):
        obs, _ = dqn_env.reset()
        frame_stacker.reset(obs)
        
        done = False
        while not done:
            # 获取堆叠状态
            stacked_state = frame_stacker.get_stacked_state()
            state_tensor = torch.tensor(stacked_state, device=device, dtype=torch.float)
            
            with torch.no_grad():
                q_values = dqn_model(state_tensor)
                action = q_values.argmax().item()
            
            obs, reward, terminated, truncated, _ = dqn_env.step(action)
            frame_stacker.push(obs)
            done = terminated or truncated
            
        result = {
            'frames': dqn_env.engine.frame_count,
            'kills': dqn_env.engine.kill_count,
            'score': dqn_env.engine.score
        }
        dqn_results.append(result)
        print(f"Round {i+1}: Frames={result['frames']}, Kills={result['kills']}, Score={result['score']:.1f}")

    print(f"\nDQN Average:")
    print(f"  Frames: {np.mean([r['frames'] for r in dqn_results]):.0f}")
    print(f"  Kills: {np.mean([r['kills'] for r in dqn_results]):.1f}")
    print(f"  Score: {np.mean([r['score'] for r in dqn_results]):.1f}")
    
except Exception as e:
    print(f"Error loading DQN model: {e}")
    import traceback
    traceback.print_exc()
    dqn_results = []

# ========== 对比总结 ==========
print("\n" + "="*60)
print("COMPARISON SUMMARY")
print("="*60)
print(f"{'Metric':<15} {'PPO':<15} {'DQN':<15} {'Winner'}")
print("-"*60)

ppo_kills = np.mean([r['kills'] for r in ppo_results])
dqn_kills = np.mean([r['kills'] for r in dqn_results])
print(f"{'Avg Kills':<15} {ppo_kills:<15.1f} {dqn_kills:<15.1f} {'PPO' if ppo_kills > dqn_kills else 'DQN'}")

ppo_frames = np.mean([r['frames'] for r in ppo_results])
dqn_frames = np.mean([r['frames'] for r in dqn_results])
print(f"{'Avg Frames':<15} {ppo_frames:<15.0f} {dqn_frames:<15.0f} {'PPO' if ppo_frames > dqn_frames else 'DQN'}")

ppo_score = np.mean([r['score'] for r in ppo_results])
dqn_score = np.mean([r['score'] for r in dqn_results])
print(f"{'Avg Score':<15} {ppo_score:<15.1f} {dqn_score:<15.1f} {'PPO' if ppo_score > dqn_score else 'DQN'}")
