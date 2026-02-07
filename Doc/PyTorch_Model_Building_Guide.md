# PyTorch 模型构建入门指南

本文档旨在通过 `DQN` 模型的具体代码，为您解释 PyTorch 构建神经网络的核心概念。

## 1. 核心对象与概念

### `torch.Tensor` (张量)
所有输入和输出的数据载体。可以简单理解为**支持 GPU 加速的 Numpy 数组**。
*   `shape`: 数据的维度，如 `(64, 137)` 表示 Batch Size=64，特征数=137。
*   `device`: 数据在哪 (CPU 还是 CUDA)。

### `nn.Module` (神经网络基类)
这是 PyTorch 中所有神经网络模块的**祖宗类**。
*   **为什么要继承它？**
    *   继承后，PyTorch 会自动追踪你的层（如 `Linear`）里的参数 (`weights`, `bias`)。
    *   让你能用 `model.to('cuda')` 一键把整个网络搬到显卡上。
    *   让你能用 `model.state_dict()` 方便地保存/加载参数。

### `forward` (前向传播)
这是你必须手动实现的方法。它定义了**数据流动的路径**。
*   **输入**: Tensor (通常是观测值 State)。
*   **输出**: Tensor (通常是 Q 值)。
*   **注意**: 永远不要直接调用 `model.forward(x)`，而是直接像函数一样调用 `model(x)`。因为 `__call__` 会自动处理很多后台逻辑（如 Hooks）。

## 2. 您的 DQN 代码深度解析

```python
class DQN(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super(DQN, self).__init__() # 必须先初始化父类！
        
        # 定义网络结构
        # nn.Sequential 是一个容器，数据会按顺序流过这里面的每一层
        self.model = nn.Sequential(
            # Layer 1: 输入层 -> 隐藏层1
            # 为什么是 Linear? 因为这是最基础的全连接层 (y = xA^T + b)
            # 作用: 把 137 维特征映射到 64 维空间，提取高阶特征。
            nn.Linear(obs_dim, 64),
            
            # Activation: Leaky ReLU
            # 作用: 引入非线性，让网络能拟合复杂函数。
            # 为什么用 Leaky? 防止 "神经元死亡" (Dead ReLU) 问题。
            nn.LeakyReLU(0.1),
            
            # Layer 2: 隐藏层1 -> 隐藏层2
            nn.Linear(64, 64),
            nn.LeakyReLU(0.1),
            
            # Layer 3: 输出层
            # 作用: 将特征映射到动作空间 (Action Space)。
            # 输出维度 = act_dim (15)。
            # 含义: 每一个输出对应 1 个动作的 Q 值 (预期得分)。
            nn.Linear(64, act_dim)
        )
    
    def forward(self, x):
        # 只需要这一行，数据会自动流过 self.model 中的所有层
        return self.model(x)
```

## 3. 为什么这样设计？

### 1. 为什么要用三层网络？
*   **一层 (Linear)**: 只能拟合线性关系，解决不了复杂游戏。
*   **三层 (Input->Hidden->Hidden->Output)**: 理论上足以拟合任意函数 (Universal Approximation Theorem)。对于飞机大战这种逻辑简单的游戏，2-3层隐藏层，每层 64-128 个神经元是经验上的**黄金配置**。

### 2. 为什么要用 `nn.Sequential`？
*   **简洁**: 它是为了偷懒设计的。
*   如果不由 `Sequential`，你需要这样写：
    ```python
    def __init__(self):
        self.fc1 = nn.Linear(obs, 64)
        self.act1 = nn.LeakyReLU()
        # ...
    def forward(self, x):
        x = self.fc1(x)
        x = self.act1(x)
        # ...
        return x
    ```
*   对于这种直筒子（无分支）结构，`Sequential` 是最优雅的写法。

### 3. 输入输出维度的意义
*   **输入 `obs_dim` (137)**: 必须严格对应 `envs.py` 里 output 的 array 长度。少一个都会报错。
*   **输出 `act_dim` (15)**: 对应 15 个按键组合。DQN 的核心思想就是一次性算出**所有动作**的评分，然后选分最高的那个。

## 4. 下一步：如何使用它？

模型建好了，接下来需要在训练循环中让它“动”起来：

1.  **实例化**:
    ```python
    policy_net = DQN(137, 15).to(device)
    ```
2.  **预测 (Select Action)**:
    ```python
    state = torch.tensor(obs).float().to(device)
    q_values = policy_net(state)
    action = q_values.argmax().item() # 选最大分数的动作
    ```
