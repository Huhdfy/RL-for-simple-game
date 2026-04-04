from _decimal import MAX_EMAX
from distutils.command.config import config
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from core.engine import PlaneWarEngine
from core.entities import EntityType
SKIP_FRAME = 4
class GameEnv(gym.Env):
    def __init__(self,config):
        super().__init__()
        self.engine = PlaneWarEngine(config)
        self.action_space = spaces.Discrete(15)
        self.obs_dim = 108  # 单帧观测维度，帧堆叠在外部处理
        # 定义观测空间 标签
        self.observation_space = spaces.Box(low=-2.0, high=2.0, shape=(self.obs_dim,), dtype=np.float32)
        self.last_score = 0

    def step(self, action,is_train=True):
        total_reward = 0.0
        if is_train:
            SKIP_FRAME = 4
        else:
            SKIP_FRAME = 1
        for _ in range(SKIP_FRAME):
            state_dict = self.engine.step(action)
            
            # 1. 计算 Reward
            current_score = state_dict['score']
            score_diff = current_score - self.last_score
            self.last_score = current_score 
            reward = 0.00001
            reward += score_diff / 10.0 
            total_reward += reward
        
        if state_dict['game_over']:
            reward -= 1.0 
                
            # 2. 获取 Obs
        obs = self.get_observation()
        obs = np.array(obs, dtype=np.float32)
        
        terminated = state_dict['game_over']
        truncated = False
            
        return obs, reward, terminated, truncated, {}
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.engine.reset(seed=seed)
        self.last_score = 0
        
        obs = self.get_observation()
        obs = np.array(obs, dtype=np.float32)
        return obs, {}
    
    def render(self):
        self.engine.render()
    
    def close(self):
        pass
    def _get_enemy_obs(self):
        '''
        获取敌人信息
        返回格式：[x1,y1,hp1,flag,x2,y2,hp2,...]
        '''
        MAX_ENEMY_NUM = 10
        HP_CONSTANT = 10
        enemy_info = []
        player = self.engine.player
        p_x,p_y = player.x,player.y
        W,H = self.engine.width,self.engine.height
        for enemy in self.engine.enemies:
            dx,dy = (enemy.x-p_x)/W,(enemy.y-p_y)/H
            dist = dx**2+dy**2
            enemy_info.append([dist,dx,dy,enemy.hp/HP_CONSTANT,1])

        enemy_info.sort(key=lambda x: x[0])
        if len(enemy_info) < MAX_ENEMY_NUM:
            enemy_info.extend([[0,2,2,0,0]]*(MAX_ENEMY_NUM-len(enemy_info)))
        else:
            enemy_info = enemy_info[:MAX_ENEMY_NUM]
        obs = []
        for t in enemy_info:
            obs.extend(t[1:])
        return obs

    def _get_player_obs(self):
        '''
        返回玩家信息
        '''
        H,W = self.engine.height,self.engine.width
        return [self.engine.player.x/W,self.engine.player.y/H,self.engine.player.hp/10,self.engine.player.shoot_timer/25]
    def _get_relative_dis(self):
        '''
        返回距离边界的相对距离
        '''
        player = self.engine.player
        p_x,p_y = player.x,player.y
        W,H = self.engine.width,self.engine.height
        relative_dis = [p_x/W,p_y/H,1-p_x/W,1-p_y/H]
        return relative_dis
    def _get_bullet_obs(self):
        '''
        获取子弹信息
        返回格式：[敌方子弹：x1,y1,vx1,vy1,damage1,flag,x2,y2,vx2,vy2,damage2,...]
        '''
        MAX_BULLET_NUM = 10
        SPEED_CONSTANT = 10
        DAMAGE_CONSTANT = 10
        enemy_bullet_info = []
        player = self.engine.player
        p_x,p_y = player.x,player.y
        W,H = self.engine.width,self.engine.height

        for bullet in self.engine.bullets:
            if bullet.owner != EntityType.PLAYER_BULLET:
                dx,dy = (bullet.x-p_x)/W,(bullet.y-p_y)/H
                vx,vy = bullet.vx/SPEED_CONSTANT,bullet.vy/SPEED_CONSTANT
                dist = dx**2+dy**2           
                enemy_bullet_info.append([dist,dx,dy,vx,vy,bullet.damage/DAMAGE_CONSTANT,1])
        # my_bullet_info.sort(key=lambda x: x[0])
        enemy_bullet_info.sort(key=lambda x: x[0])

        if len(enemy_bullet_info) < MAX_BULLET_NUM:
            enemy_bullet_info.extend([[0,2,2,0,0,0,0]]*(MAX_BULLET_NUM-len(enemy_bullet_info)))
        else:
            enemy_bullet_info = enemy_bullet_info[:MAX_BULLET_NUM]
        obs = []
        for t in enemy_bullet_info:
            obs.extend(t[1:])
        return obs

    def get_observation(self):
        obs = []
        obs.extend(self._get_player_obs())
        obs.extend(self._get_enemy_obs())
        obs.extend(self._get_bullet_obs())
        obs.extend(self._get_relative_dis())

        return obs