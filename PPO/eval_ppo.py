"""
PPO 模型评估脚本 - 可视化测试
"""

import sys
import os

project_root = r'd:\code\demo'
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'plane_war_rl', 'src'))

import pygame
import yaml
import numpy as np
from stable_baselines3 import PPO

# 导入训练脚本中的环境类
from train_ppo import PlaneWarEnv


def evaluate():
    """评估 PPO 模型并可视化"""
    
    # 加载配置
    with open(r'd:\code\demo\plane_war_rl\config\game_config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 初始化 pygame
    pygame.init()
    clock = pygame.time.Clock()
    FPS = 60
    
    # 初始化渲染器
    from human.renderer import Renderer
    renderer = Renderer(config, asset_path_root=project_root)
    
    # 创建环境
    env = PlaneWarEnv(config)
    
    # 加载模型
    model_path = r'd:\code\demo\PPO\models\best_model.zip'
    if not os.path.exists(model_path):
        model_path = r'd:\code\demo\PPO\models\ppo_final.zip'
    
    if not os.path.exists(model_path):
        print(f"Error: No model found at {model_path}")
        print("Please train the model first using train_ppo.py")
        return
    
    print(f"Loading model from {model_path}")
    model = PPO.load(model_path)
    
    # 游戏循环
    running = True
    obs, _ = env.reset()
    total_reward = 0
    episode_count = 0
    
    action_map = {
        0: "IDLE", 1: "UP", 2: "DOWN", 3: "LEFT", 4: "RIGHT",
        5: "SHOOT_1", 6: "UP_S1", 7: "DOWN_S1", 8: "LEFT_S1", 9: "RIGHT_S1",
        10: "SHOOT_2", 11: "UP_S2", 12: "DOWN_S2", 13: "LEFT_S2", 14: "RIGHT_S2"
    }
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        
        # PPO 预测动作
        action, _ = model.predict(obs, deterministic=True)
        
        # 执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        
        # 渲染
        vis_state = {
            'player': env.engine.player,
            'enemies': env.engine.enemies,
            'bullets': env.engine.bullets,
            'score': env.engine.score,
            'game_over': done
        }
        
        debug_info = [
            f"Episode: {episode_count}",
            f"Frame: {env.engine.frame_count}",
            f"Action: {action_map.get(int(action), str(action))}",
            f"Kills: {info.get('kills', 0)}",
            f"HP: {info.get('hp', 0)}",
            f"Reward: {total_reward:.2f}"
        ]
        
        renderer.draw(vis_state, debug_texts=debug_info)
        clock.tick(FPS)
        
        if done:
            print(f"Episode {episode_count}: Score={info.get('score', 0):.1f}, "
                  f"Kills={info.get('kills', 0)}, Reward={total_reward:.2f}")
            obs, _ = env.reset()
            total_reward = 0
            episode_count += 1
    
    pygame.quit()


if __name__ == "__main__":
    evaluate()
