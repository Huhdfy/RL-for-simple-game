"""
PPO 训练实验 - 使用 Stable-Baselines3
用于对比 DQN 的效果
"""

import sys
import os

# 设置路径
project_root = r'd:\code\demo'
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'plane_war_rl', 'src'))

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
import torch

from core.engine import PlaneWarEngine
from core.entities import EntityType


class PlaneWarEnv(gym.Env):
    """
    飞机大战环境 - 为 PPO 优化版本
    改进点：
    1. 简化观测空间（移除无用的我方子弹信息）
    2. 改进奖励函数
    3. 统一 frame skip
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(self, config, render_mode=None):
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self.engine = PlaneWarEngine(config)
        
        # 动作空间：15个离散动作
        self.action_space = spaces.Discrete(15)
        
        # 观测空间：简化版本
        # 玩家: 4维 (x, y, hp, shoot_cooldown)
        # 敌人: 10 * 4 = 40维
        # 敌方子弹: 10 * 5 = 50维 (不需要我方子弹)
        # 边界距离: 4维
        # 总计: 98维 (比之前的167维少很多)
        self.obs_dim = 98
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, 
            shape=(self.obs_dim,), 
            dtype=np.float32
        )
        
        # 追踪状态
        self.last_score = 0
        self.last_hp = 10
        self.frame_skip = 4
        self.episode_steps = 0
        self.max_episode_steps = 5000  # 限制episode长度
        
    def _get_obs(self):
        """获取简化的观测"""
        obs = []
        player = self.engine.player
        W, H = self.engine.width, self.engine.height
        
        # 1. 玩家状态 (4维)
        obs.extend([
            player.x / W,
            player.y / H,
            player.hp / 10.0,
            player.shoot_timer / 25.0  # 归一化射击冷却
        ])
        
        # 2. 敌人信息 (最近10个，每个4维) = 40维
        MAX_ENEMY = 10
        enemy_list = []
        for e in self.engine.enemies:
            dx = (e.x - player.x) / W
            dy = (e.y - player.y) / H
            dist = dx**2 + dy**2
            enemy_list.append([dist, dx, dy, e.hp / 10.0, 1.0])
        
        enemy_list.sort(key=lambda x: x[0])
        enemy_list = enemy_list[:MAX_ENEMY]
        
        # 填充
        while len(enemy_list) < MAX_ENEMY:
            enemy_list.append([0, 2.0, 2.0, 0, 0])  # 远处的假敌人
            
        for e in enemy_list:
            obs.extend(e[1:])  # 不包含距离
        
        # 3. 敌方子弹信息 (最近10个，每个5维) = 50维
        MAX_BULLET = 10
        bullet_list = []
        for b in self.engine.bullets:
            if b.owner == EntityType.ENEMY_BULLET:
                dx = (b.x - player.x) / W
                dy = (b.y - player.y) / H
                dist = dx**2 + dy**2
                vx = b.vx / 10.0
                vy = b.vy / 10.0
                bullet_list.append([dist, dx, dy, vx, vy, 1.0])
        
        bullet_list.sort(key=lambda x: x[0])
        bullet_list = bullet_list[:MAX_BULLET]
        
        while len(bullet_list) < MAX_BULLET:
            bullet_list.append([0, 2.0, 2.0, 0, 0, 0])
            
        for b in bullet_list:
            obs.extend(b[1:])  # 不包含距离
        
        # 4. 边界距离 (4维)
        obs.extend([
            player.x / W,
            player.y / H,
            1 - player.x / W,
            1 - player.y / H
        ])
        
        return np.array(obs, dtype=np.float32)
    
    def _compute_reward(self, prev_score, prev_hp, game_over):
        """
        改进的奖励函数
        """
        reward = 0.0
        
        # 1. 击杀奖励 (直接用 score 变化)
        score_diff = self.engine.score - prev_score
        if score_diff > 0:
            reward += score_diff * 0.5  # 击杀 +0.5
        elif score_diff < 0:
            # 受伤了 (score -1.2)
            reward += score_diff * 0.3  # 受伤约 -0.36
        
        # 2. 血量变化惩罚 (更直接的反馈)
        hp_diff = self.engine.player.hp - prev_hp
        if hp_diff < 0:
            reward += hp_diff * 0.2  # 每掉1血 -0.2
        
        # 3. 死亡惩罚
        if game_over:
            reward -= 1.0
        
        # 4. 小的存活奖励 + 进攻鼓励
        # 如果有敌人且在射程内，给小奖励鼓励进攻
        if not game_over:
            reward += 0.001  # 很小的存活奖励
            
        return reward
    
    def step(self, action):
        prev_score = self.engine.score
        prev_hp = self.engine.player.hp
        
        # Frame skip
        for _ in range(self.frame_skip):
            state_dict = self.engine.step(action)
            if state_dict['game_over']:
                break
        
        self.episode_steps += 1
        
        # 获取观测
        obs = self._get_obs()
        
        # 计算奖励
        reward = self._compute_reward(prev_score, prev_hp, state_dict['game_over'])
        
        # 检查终止条件
        terminated = state_dict['game_over']
        truncated = self.episode_steps >= self.max_episode_steps
        
        info = {
            'score': self.engine.score,
            'kills': self.engine.kill_count,
            'hp': self.engine.player.hp,
            'frames': self.engine.frame_count
        }
        
        return obs, reward, terminated, truncated, info
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.engine.reset(seed=seed)
        self.last_score = 0
        self.last_hp = 10
        self.episode_steps = 0
        
        obs = self._get_obs()
        return obs, {}
    
    def render(self):
        pass  # 可以后续添加渲染
    
    def close(self):
        pass


def make_env(config, rank=0, seed=0):
    """创建环境的工厂函数"""
    def _init():
        env = PlaneWarEnv(config)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def train():
    """训练 PPO 模型"""
    # 加载配置
    with open(r'd:\code\demo\plane_war_rl\config\game_config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 创建输出目录
    log_dir = r'd:\code\demo\PPO\logs'
    model_dir = r'd:\code\demo\PPO\models'
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    # 创建向量化环境 (并行训练)
    num_envs = 4  # 使用4个并行环境
    env = DummyVecEnv([make_env(config, i) for i in range(num_envs)])
    
    # 创建评估环境
    eval_env = DummyVecEnv([make_env(config, 100)])
    
    # PPO 超参数
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,          # 每次更新前收集的步数
        batch_size=64,
        n_epochs=10,           # 每次更新的epoch数
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,         # 熵系数，鼓励探索
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=log_dir,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    print(f"Training on device: {model.device}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # 回调函数
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_dir,
        log_path=log_dir,
        eval_freq=10000,       # 每10000步评估一次
        n_eval_episodes=5,
        deterministic=True
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,       # 每50000步保存
        save_path=model_dir,
        name_prefix='ppo_planewar'
    )
    
    # 开始训练
    print("\n" + "="*50)
    print("Starting PPO Training")
    print(f"Log directory: {log_dir}")
    print(f"Model directory: {model_dir}")
    print("="*50 + "\n")
    
    try:
        model.learn(
            total_timesteps=500000,  # 先训练50万步测试
            callback=[eval_callback, checkpoint_callback],
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    
    # 保存最终模型
    model.save(os.path.join(model_dir, 'ppo_final'))
    print(f"\nFinal model saved to {model_dir}/ppo_final.zip")
    
    env.close()
    eval_env.close()


if __name__ == "__main__":
    train()
