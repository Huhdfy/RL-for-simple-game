# PyTorch for DQN Cheat Sheet

这方文档专为 **DQN (Deep Q-Network)** 开发者设计，整理了手动实现强化学习算法时最常用的 PyTorch API 和代码模式。

## 1. 基础设置 (Basic Setup)

### 导入与设备配置
在任何计算开始前，始终确保代码能在 GPU (如果可用) 上运行，以获得 10x-100x 的加速。
```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# 自动检测设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
```

### Tensor 构建
DQN 中的 Experience Replay Buffer 通常存储 numpy 数组，送入网络前需转为 Tensor。
```python
# 从 Numpy 转换 (最常用)
# state.shape: (batch_size, state_dim)
tensor_state = torch.from_numpy(state_array).float().to(device)

# 创建特定维度的全0/全1向量 (用于 mask 或 初始化)
zeros = torch.zeros((batch_size, 1)).to(device)
ones = torch.ones_like(tensor_state)
```

## 2. 定义 Q 网络 (The Model)

DQN 核心是一个近似函数 $Q(s, a)$。通常使用简单的全连接网络 (MLP)。

```python
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        # 定义层
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)  # 输出所有动作的 Q 值
        
    def forward(self, x):
        # 定义前向传播路径
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # 最后一层通常不需要激活函数

# 实例化
policy_net = QNetwork(state_dim, action_dim).to(device)
target_net = QNetwork(state_dim, action_dim).to(device) #用于稳定训练
```

## 3. 核心计算模式 (The Holy Grail of DQN)

这是 DQN 实现和普通监督学习最不同的地方：如何获取特定动作的 Q 值。

### 1. 选择动作 (Select Action)
在 `step()` 中使用，通常配合 Epsilon-Greedy。
```python
with torch.no_grad(): # 推理模式，不计算梯度 (省显存)
    q_values = policy_net(state_tensor)
    # 获取最大 Q 值对应的动作索引
    # dim=1 表示在动作维度 (列) 上找最大值
    action = q_values.argmax(dim=1).item() 
```

### 2. 计算当前 Q 值 $Q(s, a)$ (Gather)
网络输出的是 `[Q(s,a1), Q(s,a2), ...]`, 我们需要根据经验池中的 `action` 挑出实际执行的那个 Q 值。
```python
# q_values: (batch_size, n_actions)
# actions: (batch_size, 1) -> 必须是 int64/LongTensor 类型
current_q = policy_net(states).gather(1, actions)
# 结果: (batch_size, 1)
```

### 3. 计算目标 Q 值 (Target Q)
用于计算 Loss，$Target = r + \gamma \max Q'(s', a')$。
```python
with torch.no_grad():
    # 下一状态的所有动作 Q 值
    next_q_values = target_net(next_states)
    
    # 获取最大 Q 值 (max 返回命名元组 (values, indices))
    # 我们只关心 value
    max_next_q = next_q_values.max(dim=1, keepdim=True)[0] 
    
    # 贝尔曼方程
    # dones 是 bool 或 0/1, 如果游戏结束，后续奖励为 0
    target_q = rewards + (gamma * max_next_q * (1 - dones))
```

## 4. 训练与优化 (Optimization)

### 损失函数与优化器
```python
# 优化器
optimizer = optim.Adam(policy_net.parameters(), lr=0.001)

# 损失函数
# MSE Loss (均方误差): 对异常值敏感
loss_fn = nn.MSELoss()
# Huber Loss (Smooth L1): 对异常值不敏感，训练更稳定 (推荐)
loss_fn = nn.SmoothL1Loss() 
```

### 单步训练循环
```python
# 1. 计算 Loss
loss = loss_fn(current_q, target_q)

# 2. 清零梯度 (必须!)
optimizer.zero_grad()

# 3. 反向传播
loss.backward()

# 4. (可选) 梯度裁剪: 防止梯度爆炸毁掉训练
torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=1.0)

# 5. 更新参数
optimizer.step()
```

## 5. 模型同步与保存 (Misc)

### 软/硬更新 Target Net
```python
# 硬更新 (Hard Update): 直接复制参数 (每 C 步一次)
target_net.load_state_dict(policy_net.state_dict())

# 软更新 (Soft Update): 缓慢逼近 (每次 step)
# theta_target = tau * theta_local + (1 - tau) * theta_target
for target_param, local_param in zip(target_net.parameters(), policy_net.parameters()):
    target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)
```

### 保存与加载
```python
# 保存
torch.save(policy_net.state_dict(), "dqn_model.pth")

# 加载
policy_net.load_state_dict(torch.load("dqn_model.pth"))
policy_net.eval() # 切换到评估模式 (影响 Dropout/BatchNorm)
```

## 常见错误排查 (Troubleshooting)

| 问题现象 | 可能原因 | 解决方案 |
| :--- | :--- | :--- |
| **RuntimeError: shape mismatch** | 张量维度对不上，特别是 BroadCasting | 检查 `view(-1, 1)` 或 `unsqueeze(1)`，确保参与运算的都是 `(batch, 1)` |
| **RuntimeError: Expected object of scalar type Long...** | `gather` 的 index 参数不是 Long 类型 | `actions = torch.tensor(actions, dtype=torch.long)` |
| **Loss 不下降 / 震荡** | 学习率过大 或 未归一化 State | 降低 LR，检查 State 是否除以了 255 (如果是图像) |
| **RuntimeError: Input type (torch.cuda.FloatTensor)...** | 模型在 GPU 但数据在 CPU (或反之) | 检查所有输入是否都写了 `.to(device)` |
