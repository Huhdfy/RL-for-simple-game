# 🎮 DQN 飞机大战项目深度分析报告

## 📋 项目概述

这是一个使用 DQN (Deep Q-Network) 训练 AI 玩飞机大战游戏的项目。经过代码分析，我发现了**多个可能导致学习效果不佳的关键问题**。

---

## ⚠️ 核心问题分析

### 1. 🎯 **奖励函数设计 (最关键问题)**

**当前设计：**
```python
reward = score_diff / 10.0  # 几乎为 0
if game_over: reward -= 1.0
```

**问题分析：**
- **奖励过于稀疏**：只有击杀敌人 (+1/10 = 0.1) 和死亡 (-1) 时有奖励
- **存活没有奖励**：Agent 不知道"活着"是好的
- **躲避没有奖励**：成功躲避子弹没有正向反馈
- **接近危险没有惩罚**：Agent 不知道子弹是危险的
- **信用分配问题**：死亡时可能是几十帧前的决策导致的，但只有死亡那一帧得到惩罚

**建议的奖励函数：**
```python
# 1. 存活奖励 (最重要!)
reward = 0.01  # 每一步存活 +0.01

# 2. 击杀奖励
reward += score_diff * 0.5

# 3. 受伤惩罚 (更即时的反馈)
if hp_decreased:
    reward -= 0.3

# 4. 躲避奖励 (检测是否有子弹从身边经过)
if dodged_bullet:
    reward += 0.1

# 5. 危险区域惩罚 (接近敌人子弹)
min_bullet_dist = get_min_enemy_bullet_distance()
if min_bullet_dist < threshold:
    reward -= 0.05 * (1 - min_bullet_dist / threshold)

# 6. 死亡惩罚
if game_over:
    reward -= 2.0
```

---

### 2. 📊 **观测空间设计问题**

**当前设计：167 维向量**
- 玩家：3 维 (x, y, hp)
- 敌人：10 个 × 4 维 = 40 维
- 我方子弹：10 个 × 6 维 = 60 维
- 敌方子弹：10 个 × 6 维 = 60 维
- 边界距离：4 维

**问题分析：**

| 问题 | 影响 |
|------|------|
| **我方子弹对决策无用** | 60 维无效信息会干扰网络学习 |
| **缺失值填充方式不佳** | 用 `[2, 2, 0, 0]` 填充可能让网络困惑 |
| **没有射击冷却信息** | Agent 不知道能否射击 |
| **观测维度过高** | 167×4=668 维对 MLP 来说可能过大 |

**建议改进：**
```python
def get_observation(self):
    obs = []
    
    # 1. 玩家状态 (更完整)
    obs.extend([
        player.x / W,
        player.y / H,
        player.hp / max_hp,
        player.shoot_timer / max_cooldown,  # 新增：射击冷却
    ])
    
    # 2. 只保留敌人和敌方子弹！移除我方子弹
    obs.extend(self._get_enemy_obs())  # 保留
    obs.extend(self._get_enemy_bullet_obs())  # 只保留敌方子弹
    
    # 3. 边界距离
    obs.extend(self._get_relative_dis())
    
    # 维度可从 167 降到约 90
```

---

### 3. 🎬 **Frame Skip 问题**

**当前设计：**
```python
if is_train:
    SKIP_FRAME = 4  # 训练时跳4帧
else:
    SKIP_FRAME = 1  # 测试时不跳帧
```

**问题分析：**
- 训练和测试的时间尺度不一致
- 跳帧时奖励累积方式有问题 (只累积分数奖励，死亡惩罚只在最后一帧)
- 观测只取最后一帧，丢失了中间信息

**建议修改：**
```python
# 统一帧跳过逻辑
SKIP_FRAME = 4  # 训练和测试一致

# 或者使用 Sticky Actions (更好)
# 每个 action 执行 4 帧，期间累积奖励和观测
total_reward = 0
for i in range(SKIP_FRAME):
    state_dict = self.engine.step(action)
    total_reward += self._compute_reward(state_dict)
    if state_dict['game_over']:
        break  # 游戏结束立即停止
```

---

### 4. 🧠 **网络架构问题**

**当前设计：**
```python
Linear(668 → 512 → 256 → 256 → 15)
```

**问题分析：**
- 输入维度太大 (668)
- 网络可能过深或过浅，取决于任务复杂度
- 没有使用 Dueling DQN 等改进架构

**建议：**
```python
# 选项 A: 简化输入，使用更简单网络
Linear(input → 256 → 128 → act_dim)

# 选项 B: 使用 Dueling DQN (分离状态价值和优势)
class DuelingDQN(nn.Module):
    def __init__(self, obs_dim, act_dim):
        # 共享特征提取
        self.features = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        # 状态价值流
        self.value_stream = nn.Linear(128, 1)
        # 优势流
        self.advantage_stream = nn.Linear(128, act_dim)
    
    def forward(self, x):
        features = self.features(x)
        value = self.value_stream(features)
        advantages = self.advantage_stream(features)
        # Q = V + (A - mean(A))
        return value + advantages - advantages.mean(dim=1, keepdim=True)
```

---

### 5. 📈 **训练超参数问题**

**当前设置：**
```python
BATCH_SIZE = 128
EPSILON_START = 0.6
EPSILON_DECAY = 500000  # 非常慢
TARGET_UPDATE = 1000
LR = 0.0001
```

**问题：**
- `TARGET_UPDATE = 1000` 以 episode 为单位太慢了，应该以 step 为单位
- `EPSILON_DECAY` 衰减太慢，可能探索过多
- 最小 epsilon = 0.2 太高，应该降到 0.01-0.05

**建议：**
```python
BATCH_SIZE = 64 或 128
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 100000  # 更快衰减
TARGET_UPDATE = 1000  # 但以 steps 为单位！
LR = 0.0005  # 可以稍微调高
```

---

### 6. 🎲 **动作空间设计**

**当前设计：15 个离散动作**
- 包含了"射击但不移动"的动作 (5, 10)
- 只支持4方向移动，没有对角线

**建议：**
- 可以简化为移动+射击的组合
- 或者使用多头输出 (移动5选1 + 射击3选1)

---

## ✅ 这个环境适合 DQN 吗？

**简答：是的，但需要调整。**

| 适合DQN的方面 | 挑战 |
|--------------|------|
| ✅ 离散动作空间 | ⚠️ 观测维度高 |
| ✅ 实时决策环境 | ⚠️ 奖励稀疏 |
| ✅ 明确的目标 | ⚠️ 信用分配困难 |
| ✅ 帧堆叠可捕捉时序 | ⚠️ 敌人行为随机性 |

---

## 🔧 改进优先级排序

| 优先级 | 改进项 | 预期效果 |
|--------|--------|---------|
| P0 | **重设奖励函数** | 最关键！解决稀疏奖励问题 |
| P1 | **简化观测空间** | 移除无用信息，降低学习难度 |
| P2 | **修复 Frame Skip** | 训练测试一致性 |
| P3 | **调整超参数** | Target Update 频率等 |
| P4 | **尝试 Double DQN / Dueling DQN** | 提升稳定性和性能 |

---

## 🚀 推荐的第一步改进

**立即修改奖励函数！** 这是最快能看到效果的改动：

```python
def step(self, action, is_train=True):
    prev_hp = self.engine.player.hp
    prev_score = self.last_score
    
    # ... 执行 action ...
    
    # 多维度奖励
    reward = 0.01  # 存活奖励
    
    # 击杀奖励
    score_diff = current_score - prev_score
    if score_diff > 0:
        reward += score_diff * 0.5
    
    # 受伤惩罚
    hp_diff = self.engine.player.hp - prev_hp
    if hp_diff < 0:
        reward += hp_diff * 0.5  # -0.5 per hp lost
    
    # 死亡惩罚
    if state_dict['game_over']:
        reward -= 2.0
    
    return obs, reward, ...
```

---

如果你想，我可以帮你实现这些改进！从最关键的奖励函数开始？
