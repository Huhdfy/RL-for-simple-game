import os,sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = 'D:/code/demo'
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'plane_war_rl', 'src'))

from DQN.model.model import DQN 
from DQN.envs.envs import GameEnv
# import torch
from collections import deque
import numpy as np
import random
from DQN.conf.conf import Config

class FrameStacker():
    """
    帧堆叠器：维护最近 N 帧的历史，将它们拼接成一个状态向量。
    这样可以让网络捕捉到速度、加速度等时序信息。
    """
    def __init__(self, stack_size: int):
        self.stack_size = stack_size
        self.frames = deque(maxlen=stack_size)
    
    def reset(self, initial_frame: np.ndarray):
        """重置帧堆栈，用初始帧填充所有位置"""
        self.frames.clear()
        for _ in range(self.stack_size):
            self.frames.append(initial_frame)
    
    def push(self, frame: np.ndarray):
        """添加新帧到堆栈"""
        self.frames.append(frame)
    
    def get_stacked_state(self) -> np.ndarray:
        """获取堆叠后的状态向量（所有帧拼接在一起）"""
        return np.concatenate(list(self.frames), axis=0)


class ReplayBuffer():
    """
    经验回放缓冲区：存储 (stacked_state, action, reward, stacked_next_state, done) 元组
    这些 state 已经是堆叠后的状态了
    """
    def __init__(self, max_size: int = 200000):
        self.MAX_SIZE = max_size
        self.buffer = deque(maxlen=self.MAX_SIZE)
    
    def push(self, stacked_state, action, reward, stacked_next_state, done):
        """存储一个转换到 buffer 中"""
        self.buffer.append((stacked_state, action, reward, stacked_next_state, done))
    
    def sample(self, batch_size: int):
        """随机采样一批数据"""
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        
        return (
            np.array(state),
            np.array(action),
            np.array(reward),
            np.array(next_state),
            np.array(done)
        )
    
    def __len__(self):
        return len(self.buffer)


# 保留旧名称以兼容现有代码（但建议使用新的类）
class FrameCollector():
    """
    整合帧堆叠和经验回放的管理器。
    管理帧堆叠逻辑，并存储堆叠后的状态到回放缓冲区。
    """
    def __init__(self):
        self.stack_size = Config.stack_size
        self.frame_stacker = FrameStacker(self.stack_size)
        self.replay_buffer = ReplayBuffer()
        self._prev_stacked_state = None
    
    def reset(self, initial_obs: np.ndarray):
        """重置帧堆栈，在每个 episode 开始时调用"""
        self.frame_stacker.reset(initial_obs)
        self._prev_stacked_state = self.frame_stacker.get_stacked_state()
        return self._prev_stacked_state
    
    def step(self, new_obs: np.ndarray, action: int, reward: float, done: bool):
        """
        处理一步:
        1. 使用前一个堆叠状态作为 state
        2. 添加新观测到帧堆栈
        3. 获取新的堆叠状态作为 next_state
        4. 存储转换到 buffer
        5. 返回新的堆叠状态供后续使用
        """
        current_stacked = self._prev_stacked_state
        
        # 添加新帧到堆栈
        self.frame_stacker.push(new_obs)
        next_stacked = self.frame_stacker.get_stacked_state()
        
        # 存储到经验回放
        self.replay_buffer.push(current_stacked, action, reward, next_stacked, done)
        
        # 更新状态
        self._prev_stacked_state = next_stacked
        
        return next_stacked
    
    def get_current_state(self) -> np.ndarray:
        """获取当前堆叠状态（用于决策）"""
        return self._prev_stacked_state
    
    def sample(self, batch_size: int):
        """从回放缓冲区采样"""
        return self.replay_buffer.sample(batch_size)
    
    def __len__(self):
        return len(self.replay_buffer)



