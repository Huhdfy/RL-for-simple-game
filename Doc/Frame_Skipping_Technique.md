# DQN 算法中的跳帧技术 (Frame Skipping) 分析报告

## 1. 什么是跳帧技术 (Frame Skipping)?

跳帧技术（Frame Skipping）是强化学习（Reinforcement Learning, RL），特别是基于视觉或高帧率环境（如 Atari 游戏、实时策略游戏）中常用的一种环境交互优化技术。

它的核心思想是：**智能体（Agent）不需要在每一帧都进行决策。**

在标准的交互循环中，通常是：
> 观测(State) -> 决策(Action) -> 执行(Step) -> 下一帧(Next State) -> ...

使用了跳帧技术后，流程变为：
> 观测(State) -> 决策(Action) -> **重复执行该 Action K 次** -> 累积 K 次的奖励 -> 下一个观测(Next State)

简单来说，如果跳帧数 $k=4$，那么智能体实际上每隔 4 帧才看一次画面，并在接下来的 4 帧中一直按住同一个按键（或者执行同一个动作）。

## 2. 为什么要使用跳帧？

### 2.1 减少计算量，加速训练 (Computational Efficiency)
深度强化学习（如 DQN）通常使用深度神经网络来处理状态和输出动作。前向传播（Inference）和反向传播（Backpropagation）是非常消耗计算资源的。
- 如果游戏以 60 FPS 运行，不跳帧意味着网络每秒要推断 60 次。
- 如果设置 skip=4，网络每秒只需推断 15 次。
**结果**：训练速度大幅提升，同等时间内智能体可以玩更多的游戏局数，从而更快地收集样本。

### 2.2 模拟人类反应延迟 (Human-like Reaction)
人类玩家不可能以 1/60 秒（约 16ms）的频率做决策。人类的反应时间通常在 100ms-200ms 左右。
- 让智能体每帧都决策，可能导致它学会一些人类无法复现的“微操”（例如在极短时间内极其快速地抖动），这在某些场景下（如为了对抗性评估或模拟真实操作）是不自然的。
- 跳帧某种程度上强制了智能体的动作具有一定的**持续性**，使其行为更接近宏观决策。

### 2.3 解决状态变化微小的问题 (State Differences)
在极短的时间间隔（1/60秒）内，相邻两帧的游戏画面变化通常非常微小，甚至肉眼无法区分。
- 如果每帧都决策，DQN 学习到的前后状态 $s$ 和 $s'$ 几乎一样，这会导致 TD error 非常小，学习效率低下。
- 跳帧后，状态 $s$ 和 $s_{t+k}$ 之间的差异更明显，动作带来的后果（例如子弹飞行了一段距离、敌人移动了位置）也能更清楚地反馈在状态变化上，有助于神经网络提取特征。

## 3. 技术原理与实现细节

### 3.1 核心逻辑 (伪代码)

```python
class MaxAndSkipEnv(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = False
        
        # 重复执行动作 skip 次
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward  # 累积奖励
            done = terminated or truncated
            if done:
                break
        
        # 返回最后一次的观测，以及累积的奖励
        return obs, total_reward, done, info
```

### 3.2 奖励处理 (Reward Aggregation)
在跳过的 $k$ 帧中，环境可能会产生多次奖励（例如连续击中敌人，或者持续存活的奖励）。通常的做法是**将这 $k$ 帧的奖励求和**作为这一步的总奖励反馈给 Agent。

### 3.3 观测处理 (Observation Handling)
作为 $s_{t+1}$ 返回给 Agent 的观测通常是第 $k$ 帧（最后一帧）的画面。
*注：在 Atiar 游戏中，为了解决物体闪烁（Flickering）问题，有时会取最后两帧的像素最大值（Max-pooling）作为当前帧的观测，这被称为 **MaxAndSkip**。但对于非图像输入（如坐标向量）的环境，直接取最后一帧通常即可。*

## 4. 在本项目的应用分析

当前的 `GameEnv` (位于 `DQN/envs/envs.py`) 并没有内置跳帧逻辑。

### 现状：
- **观测空间**：低维向量（玩家坐标、敌人坐标、子弹信息等），而非图像。
- **Step 函数**：`state_dict = self.engine.step(action)`，每一帧调用一次物理引擎更新。

### 是否需要添加？
**建议在训练中加入跳帧机制（例如 Skip=4）。**

**理由：**
1.  **子弹和敌人的移动是连续的**：在 1 帧的时间内，子弹飞行的距离很短，动作（如“向左移动”）产生的位移也很小。每帧决策可能导致 Agent 在“左-右-左-右”之间快速震荡。
2.  **训练效率**：当前模型输入维度虽小（167维），但如果能减少 3/4 的网络推断次数，整体训练 FPS 仍会有显著提升。
3.  **动作连贯性**：按一次“发射”键，通常希望发射出一颗完整的子弹或持续射击一段时间，而不是极高频的点射。

### 如何修改 `GameEnv`：

可以在 `step` 函数中通过循环实现简单的 Frame Skipping：

```python
    def step(self, action):
        total_reward = 0.0
        skip_frames = 4  # 定义跳帧数
        
        for _ in range(skip_frames):
            state_dict = self.engine.step(action)
            
            # 原始奖励计算逻辑...
            current_score = state_dict['score']
            score_diff = current_score - self.last_score
            self.last_score = current_score
            
            step_reward = 0.0
            step_reward += score_diff / 10.0
            if state_dict['game_over']:
                 step_reward -= 1.0
            
            total_reward += step_reward
            
            if state_dict['game_over']:
                break
                
        # 获取最终 Obs...
        obs = self.get_observation()
        # ...
        
        return obs, total_reward, terminated, truncated, {}
```

## 5. 总结

跳帧（Frame Skipping）是强化学习中一种简单而高效的 Trick。它通过牺牲极高频的微操控制权，换取了**更快的训练速度**、**更明显的因果反馈**以及**更拟人的决策频率**。对于像“飞机大战”这样不仅需要反应速度，更需要宏观走位和预判的游戏，引入跳帧技术通常能带来性能的正向提升。
