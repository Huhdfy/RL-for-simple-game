import sys
import os
import pygame
import yaml
import torch
import torch.nn as nn
import numpy as np

# Add src to path so we can import core
project_root = r'd:\code\demo'
sys.path.append(os.path.join(project_root, 'plane_war_rl', 'src'))

from DQN.model.model import DQN
from DQN.envs.envs import GameEnv
from DQN.Service.serve import FrameStacker  # 导入帧堆叠器
from DQN.conf.conf import Config  # 导入配置
from core.entities import EntityType

# 游戏相关配置
WINDOW_WIDTH = 512 + 250
WINDOW_HEIGHT = 768
FPS = 60
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)

def run_game():
    # 1. 初始化
    pygame.init()
    # screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT)) # Handled by Renderer
    # pygame.display.set_caption("RL Agent Playing Plane War")
    clock = pygame.time.Clock()
    # font = pygame.font.SysFont("Arial", 18)

    # 2. 加载配置和模型
    with open(r'd:\code\demo\plane_war_rl\config\game_config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Initialize Renderer
    from human.renderer import Renderer
    renderer = Renderer(config, asset_path_root=project_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    # 环境
    env = GameEnv(config)
    base_obs_dim = 108  # 单帧观测维度
    act_dim = env.action_space.n
    stack_size = Config.stack_size  # 帧堆叠数量

    # 模型 - 使用帧堆叠的输入维度
    policy_net = DQN(base_obs_dim, act_dim, stack_size=stack_size).to(device)
    print(f"Network input dim: {policy_net.input_dim} (base={base_obs_dim} x stack={stack_size})")
    
    # 帧堆叠器
    frame_stacker = FrameStacker(stack_size)
    
    # 加载权重
    model_path = r'd:\code\demo\weights\dqn_ep1800.pth'
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        # Try fallback
        model_path = r'd:\code\demo\weights\dqn.pth'
        if not os.path.exists(model_path): 
             print("Error: No model found.")
             return
        print(f"Fallback to checkpoint: {model_path}")

    try:
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            policy_net.load_state_dict(checkpoint['model_state_dict'])
        else:
            policy_net.load_state_dict(checkpoint)
        print(f"Model loaded successfully from {model_path}!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    policy_net.eval()

    # 3. 游戏循环
    running = True
    initial_obs, _ = env.reset()
    frame_stacker.reset(initial_obs)  # 初始化帧堆栈
    total_reward = 0
    step_count = 0

    while running:
        # 事件处理
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # 获取堆叠状态用于决策
        stacked_state = frame_stacker.get_stacked_state()
        state_tensor = torch.tensor(stacked_state, device=device, dtype=torch.float)
        
        with torch.no_grad():
            q_values = policy_net(state_tensor)
            action = q_values.argmax().item()

        # 执行动作
        next_obs, reward, terminated, truncated, _ = env.step(action, False)
        
        # 更新帧堆栈
        frame_stacker.push(next_obs)
        
        total_reward += reward
        step_count += 1
        
        done = terminated or truncated

        # 渲染
        # Construct state dict for Renderer
        vis_state = {
            'player': env.engine.player,
            'enemies': env.engine.enemies,
            'bullets': env.engine.bullets,
            'score': env.engine.score,
            'game_over': done
        }

        # Action Map
        action_map = {
            0: "IDLE", 1: "UP", 2: "DOWN", 3: "LEFT", 4: "RIGHT",
            5: "SHOOT_1", 6: "UP_S1", 7: "DOWN_S1", 8: "LEFT_S1", 9: "RIGHT_S1",
            10: "SHOOT_2", 11: "UP_S2", 12: "DOWN_S2", 13: "LEFT_S2", 14: "RIGHT_S2"
        }
        act_str = action_map.get(action, str(action))

        debug_info = [
            f"Frame: {env.engine.frame_count}",
            f"Action: {act_str} ({action})",
            f"Last Reward: {reward:.2f}",
            f"Total Reward: {total_reward:.2f}"
        ]

        renderer.draw(vis_state, debug_texts=debug_info)
        
        clock.tick(FPS)

        if done:
            print(f"Game Over! Final Score: {env.engine.score}, Total Reward: {total_reward:.2f}")
            initial_obs, _ = env.reset()
            frame_stacker.reset(initial_obs)  # 重置帧堆栈
            total_reward = 0
            step_count = 0

    pygame.quit()

if __name__ == "__main__":
    run_game()