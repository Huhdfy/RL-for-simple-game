import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import random
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DQN(nn.Module):
    def __init__(self, obs_dim, act_dim, stack_size=1):
        """
        DQN 网络
        Args:
            obs_dim: 单帧观测的维度
            act_dim: 动作空间维度  
            stack_size: 帧堆叠数量，堆叠后输入维度为 obs_dim * stack_size
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.stack_size = stack_size
        self.input_dim = obs_dim * stack_size  # 堆叠后的实际输入维度
        
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, 512),
            nn.LeakyReLU(0.1),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, act_dim)
        )
    
    def forward(self,x):
        return self.model(x)

def action_select(epsilon_start, train_step, action, decay_steps=500000):
    bias = -math.log(epsilon_start)
    probability = math.exp(-(train_step/decay_steps+bias))
    probability = max(probability,0.2)
    if random.random() < probability:
        choice = random.randint(0, action.shape[0]-1)
    else:
        choice = action.argmax().item()
    return choice
