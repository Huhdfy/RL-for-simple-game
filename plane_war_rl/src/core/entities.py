from dataclasses import dataclass, field
from enum import Enum, auto

class EntityType(Enum):
    '''
    实体类型
    PLAYER: 玩家
    ENEMY: 敌人
    PLAYER_BULLET: 玩家子弹
    ENEMY_BULLET: 敌人子弹
    '''
    PLAYER = auto()
    ENEMY = auto()
    PLAYER_BULLET = auto()
    ENEMY_BULLET = auto()

@dataclass
class BaseEntity:
    uid: int
    x: float
    y: float
    width: float
    height: float
    vx: float = 0.0
    vy: float = 0.0
    alive: bool = True

    @property
    def left(self) -> float:
        return self.x - self.width / 2

    @property
    def right(self) -> float:
        return self.x + self.width / 2

    @property
    def top(self) -> float:
        return self.y - self.height / 2

    @property
    def bottom(self) -> float:
        return self.y + self.height / 2
    
    @property
    def rect_tuple(self):
        """Returns (left, top, width, height) for pygame logic if needed, 
           but we mostly use center x,y in this system."""
        # Note: Original game seems to use center for x,y in some places and topleft in others?
        # game.py: 
        # Bullet: img_rec.centerx = x
        # Player: image_rec.center = (400, 800)
        # Enemy: rec.x = x (which is topleft for rect usually), but logic uses centerx.
        # Let's standardize on CENTER coordinates for x,y.
        return (self.left, self.top, self.width, self.height)

@dataclass
class Player(BaseEntity):
    hp: int = 10
    shoot_timer: int = 0
    score: int = 0

@dataclass
class Bullet(BaseEntity):
    damage: int = 1
    owner: EntityType = EntityType.PLAYER_BULLET

@dataclass
class Enemy(BaseEntity):
    hp: int = 6
    max_hp: int = 6
    behavior_type: str = 'normal'
    shoot_timer: int = 0
    t: float = 0.0 # Time variable for wave motion
