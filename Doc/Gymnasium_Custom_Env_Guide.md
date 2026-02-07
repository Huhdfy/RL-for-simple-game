# Gymnasium 库快速入门与实战指南

这份文档旨在帮助你快速理解 **Gymnasium** (原 OpenAI Gym) 的核心概念，并指导如何将其用于本项目。

## 1. 核心概念 (Key Concepts)

Gymnasium 是强化学习领域的**标准 API 规范**。它规定了 Agent（智能体）如何与 Environment（环境）进行交互。

### 1.1 核心组件 `gym.spaces` (空间)

这是 Gymnasium 中最关键的部分。它定义了环境“接受什么输入”以及“输出什么格式的数据”。所有的输入输出在初始化时必须确定。

| 空间类型 | 代码示例 | 解释 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **Discrete** | `spaces.Discrete(5)` | 离散数值：`0, 1, 2, 3, 4` | 按键输入 (上下左右、跳跃) |
| **Box** | `spaces.Box(0, 1, shape=(3,))` | 连续/多维数组：`[0.5, 0.1, 0.9]` | 物理坐标、速度、像素图像 (CNN) |
| **Dict** | `spaces.Dict({'arm': Box(...), 'btn': Discrete(2)})` | 字典结构 | 复杂状态 (如: 机器人关节角度 + 手爪开合) |
| **MultiBinary** | `spaces.MultiBinary(3)` | 二进制数组：`[0, 1, 1]` | 组合键 (如: 同时按住 前+加速) |

> **在你的项目中**：
> *   **动作 (Action)**: 使用 `Discrete(15)` (代表15种按键组合)。
> *   **观测 (Observation)**: 使用 `Box(low=0, high=1, shape=(13,))` (代表归一化后的坐标向量)。

### 1.2 环境基类 `gym.Env`

所有的自定义环境都必须继承该类，并实现以下 5 个核心方法：

1.  **`reset()`**: **游戏重开**。
    *   **输入**: `seed` (用于复现)。
    *   **返回**: `(observation, info)`。
    *   *注意*: 这是一个必须返回 Tuple 的新接口 (v0.26+)。
2.  **`step(action)`**: **推进一步**。
    *   **输入**: Agent 选择的动作。
    *   **返回**: `(observation, reward, terminated, truncated, info)`。
        *   `reward`: 得分 (float)。
        *   `terminated`: 游戏是否因“输/赢”结束 (bool)。
        *   `truncated`: 游戏是否因“超时/步数限制”强行结束 (bool)。
3.  **`render()`**: (可选) 绘制画面。
4.  **`close()`**: (可选) 释放资源。

## 2. 标准交互流程 (The Loop)

强化学习的训练本质上就是不断运行这个循环：

```python
import gymnasium as gym

# 1. 创建环境
env = GameEnv() 

# 2. 初始化
observation, info = env.reset(seed=42)

for _ in range(1000):
    # 3. 策略网络决定动作 (Agent Logic)
    action = model.predict(observation) 
    
    # 4. 环境执行一步 (Environment Logic)
    observation, reward, terminated, truncated, info = env.step(action)
    
    # 5. 存储数据用于训练 (Store for Replay)
    replay_buffer.add(observation, action, reward, next_observation, terminated)

    if terminated or truncated:
        observation, info = env.reset()
```

## 3. 实战：封装 PlaneWarEngine

将你的游戏引擎 (`PlaneWarEngine`) 包装进 Gym 的代码模版。

### 修改 `DQN/envs/envs.py`

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from core.engine import PlaneWarEngine

class GameEnv(gym.Env):
    def __init__(self, config):
        super().__init__()
        # 实例化你的物理引擎
        self.engine = PlaneWarEngine(config)
        
        # --- 关键定义 1: Action Space ---
        # 定义你有多少个动作。假设动作ID是 0到14
        self.action_space = spaces.Discrete(15)
        
        # --- 关键定义 2: Observation Space ---
        # 定义你喂给神经网络的数据形状
        # 假设: [PlayerX, PlayerY, HP, Enemy1X, Enemy1Y, ... Enemy5Y] -> 共13个数
        self.obs_dim = 13
        self.observation_space = spaces.Box(
            low=0.0, 
            high=1.0, # 建议归一化到 0-1
            shape=(self.obs_dim,), 
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # 调用物理引擎的 reset
        state_dict = self.engine.reset(seed=seed)
        # 转换数据格式 (Dict -> Array)
        obs = self._process_obs(state_dict)
        return obs, {}

    def step(self, action):
        # 1. 物理引擎跑一步
        state_dict = self.engine.step(action)
        
        # 2. 处理 Observation (转为 Tensor 友好的格式)
        obs = self._process_obs(state_dict)
        
        # 3. 计算 Reward (这一步决定了 AI 学什么!)
        reward = 0.0
        if state_dict['score'] > self.engine.score: 
             reward += (state_dict['score'] - self.engine.score) / 100.0 # 归一化奖励
        if state_dict['game_over']:
             reward -= 10.0 # 死亡惩罚
             
        # 4. 结束标志
        terminated = state_dict['game_over']
        truncated = False
        
        return obs, reward, terminated, truncated, {}

    def _process_obs(self, state):
        """
        辅助函数：将游戏对象转为定长数组
        """
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        # 简单示例: 只取玩家归一化坐标
        p = state['player']
        obs[0] = p.x / self.engine.width
        obs[1] = p.y / self.engine.height
        # ... 这里填入你需要 AI 看到的其他数据 ...
        return obs
```
