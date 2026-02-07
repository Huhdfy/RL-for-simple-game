import random
import math
from .entities import Player, Enemy, Bullet, EntityType
from . import physics

class PlaneWarEngine:
    def __init__(self, config):
        self.config = config
        self.width = config['window']['width']
        self.height = config['window']['height']
        
        self.player = None
        self.enemies = []
        self.bullets = []
        self.score = 0
        self.game_over = False
        self.frame_count = 0
        self.kill_count = 0
        self.uid_counter = 0
        self.rng = random.Random()

    def _get_uid(self):
        self.uid_counter += 1
        return self.uid_counter

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        
        self.uid_counter = 0
        self.score = 0
        self.game_over = False
        self.frame_count = 0
        self.kill_count = 0
        
        # Init Player
        p_conf = self.config['player']
        self.player = Player(
            uid=self._get_uid(),
            x=p_conf['start_x'],
            y=p_conf['start_y'],
            width=p_conf['width'],
            height=p_conf['height'],
            hp=p_conf['init_hp']
        )
        
        self.enemies = []
        self.bullets = []
        
        return self._get_state_dict()

    def step(self, action):
        """
        Action: 
        0: Idle
        1: Up, 2: Down, 3: Left, 4: Right
        5: Shoot (can be combined? For now discrete)


        游戏帧号+1
        更新玩家位置
        更新子弹位置
        更新敌人位置
        检查碰撞，清理死亡的子弹和敌人
        更新敌人生成逻辑
        """
        if self.game_over:
            return self._get_state_dict()

        self.frame_count += 1
        
        # 1. Player Action
        self._handle_player_action(action)
        
        # 2. Update Positions
        physics.update_positions([self.player])
        physics.update_positions(self.bullets)
        physics.update_positions(self.enemies)
        # 保持玩家在屏幕内
        physics.clamp_player(self.player, self.width, self.height)
        
        # 3. Enemy Logic (Move & Shoot)
        self._update_enemies()
        
        # 4. Spawning
        self._spawn_enemies_logic()
        
        # 5. Collisions & Cleanup
        self._handle_collisions()
        self._cleanup_entities()
        
        # 6. Check Game Over
        if self.player.hp <= 0:
            self.game_over = True
            
        return self._get_state_dict()
    def _handle_player_action(self, action):
        speed = self.config['player']['speed']
        self.player.vx = 0
        self.player.vy = 0
        
        # Composite Actions Logic
        # 0: Idle
        # 1-4: Move
        # 5: Shoot1
        # 6-9: Move + Shoot1
        # 10: Shoot2
        # 11-14: Move + Shoot2
        
        move_action = 0
        shoot_type = 0 # 0: None, 1: Strong/Fast, 2: Weak/Spread
        
        if action >= 1 and action <= 4:
            move_action = action
        elif action == 5:
            shoot_type = 1
        elif action >= 6 and action <= 9:
            shoot_type = 1
            move_action = action - 5
        elif action == 10:
            shoot_type = 2
        elif action >= 11 and action <= 14:
            shoot_type = 2
            move_action = action - 10
        
        # Movement
        if move_action == 1: # Up
            self.player.vy = -speed
        elif move_action == 2: # Down
            self.player.vy = speed
        elif move_action == 3: # Left
            self.player.vx = -speed
        elif move_action == 4: # Right
            self.player.vx = speed
            
        # Shooting
        if shoot_type > 0:
            if self.player.shoot_timer <= 0:
                if shoot_type == 1:
                    self._player_shoot_fast()
                    self.player.shoot_timer = self.config['player']['shoot_cooldown_primary']
                else:
                    self._player_shoot_spread()
                    self.player.shoot_timer = self.config['player']['shoot_cooldown_secondary']
        
        if self.player.shoot_timer > 0:
            self.player.shoot_timer -= 1

    def _player_shoot_fast(self):
        # Default shoot: center, straight up
        b_conf = self.config['bullet']
        b = Bullet(
            uid=self._get_uid(),
            x=self.player.x,
            y=self.player.top,
            width=b_conf['width'],
            height=b_conf['height'],
            vx=0,
            vy=-b_conf['player_speed_fast'],
            damage=b_conf['damage_strong'],
            owner=EntityType.PLAYER_BULLET
        )
        self.bullets.append(b)

    def _player_shoot_spread(self):
        # Spread shoot: 3 bullets
        b_conf = self.config['bullet']
        speed = b_conf['spread_speed']
        angle = b_conf['spread_angle']
        
        # Center bullet
        angles = [0, -angle, angle] 
        # Note: In screen coords, UP is -y. 
        # So "Angle 0" is vector (0, -1).
        # We rotate (0, -1) by +/- angle.
        
        for a in angles:
            # Rotate (0, -speed)
            # x' = x cos a - y sin a
            # y' = x sin a + y cos a
            # with x=0, y=-speed
            # vx = speed * sin a
            # vy = -speed * cos a
            
            vx = speed * math.sin(a)
            vy = -speed * math.cos(a)
            
            b = Bullet(
                uid=self._get_uid(),
                x=self.player.x,
                y=self.player.top,
                width=b_conf['width'],
                height=b_conf['height'],
                vx=vx,
                vy=vy,
                damage=b_conf['damage_weak'],
                owner=EntityType.PLAYER_BULLET
            )
            self.bullets.append(b)

    def _update_enemies(self):
        for e in self.enemies:
            # 
            e.t += 0.05
            target_x = self.player.x
            
            # Behavior Logic
            if e.behavior_type == 'normal':
                if e.x < target_x: e.x += 1
                elif e.x > target_x: e.x -= 1
                e.y += e.vy # Base speed
                
            elif e.behavior_type == 'wavy':
                e.x += math.sin(e.t) * 4
                e.y += e.vy * 0.8
                
            elif e.behavior_type == 'dash':
                e.y += e.vy * 1.5
                if abs(e.x - target_x) > 50:
                    if e.x < target_x: e.x += 2
                    else: e.x -= 2

            # Shoot Logic
            e.shoot_timer -= 1
            if e.shoot_timer <= 0:
                self._enemy_shoot(e)

    def _enemy_shoot(self, enemy):
        '''
        敌人每次射击间隔是随机的，射击后会重置射击计数器。
        '''
        # 30% aim at player
        is_aimed = self.rng.random() < 0.3
        b_conf = self.config['bullet']
        speed = b_conf['enemy_speed']
        
        vx, vy = 0, speed
        
        if is_aimed:
            dx = self.player.x - enemy.x
            dy = self.player.y - enemy.y
            # hypot
            dist = math.hypot(dx, dy)
            if dist > 0:
                vx = (dx/dist) * speed
                vy = (dy/dist) * speed
        
        b = Bullet(
            uid=self._get_uid(),
            x=enemy.x,
            y=enemy.bottom,
            width=b_conf['width'], # Re-using player bullet dims for simplicity, or add enemy bullet dims
            height=b_conf['height'],
            vx=vx,
            vy=vy,
            damage=1, # Enemy damage to player (usually 1 life)
            owner=EntityType.ENEMY_BULLET
        )
        self.bullets.append(b)
        enemy.shoot_timer = self.rng.randint(120, 240)

    def _spawn_enemies_logic(self):
        '''
        更新最大敌人数量。若当前敌人数量小于最大敌人数量，则以config['enemy']['spawn_rate_initial']的概率生成敌人。
        '''
        # maxsize = 4 + int(score / 500)
        max_count = self.config['enemy']['max_count_base'] + int(self.score / 5)
        max_count = min(max_count, 25)
        
        if len(self.enemies) < max_count:
            if self.rng.randint(0, 100) < self.config['enemy']['spawn_rate_initial']:# 以config['enemy']['spawn_rate_initial']的概率生成敌人
                self._spawn_single_enemy()

    def _spawn_single_enemy(self):
        e_conf = self.config['enemy']
        
        hp = 6 + int(self.score / 1000)
        
        # Behavior
        r = self.rng.random()
        b_type = 'normal'
        if self.score > 1000:
             # random choice
             behaviors = ['normal', 'wavy', 'dash']
             b_type = self.rng.choice(behaviors)
        
        start_x = self.rng.randint(50, self.width - 50)
        speed = self.rng.uniform(e_conf['base_speed_min'], e_conf['base_speed_max'])
        
        e = Enemy(
            uid=self._get_uid(),
            x=start_x,
            y=-50,
            width=e_conf['width'],
            height=e_conf['height'],
            vx=0,
            vy=speed,
            hp=hp,
            max_hp=hp,
            behavior_type=b_type,
            # 这是初始的射击计数器，
            shoot_timer=self.rng.randint(60, 150)
        )
        self.enemies.append(e)

    def _handle_collisions(self):
        # 1. Bullets vs Enemies
        # 2. Bullets vs Player
        
        for b in self.bullets[:]:
            if not b.alive: continue
            
            if b.owner == EntityType.PLAYER_BULLET:
                for e in self.enemies:
                    if not e.alive: continue
                    if physics.check_aabb_collision(b, e):
                        b.alive = False
                        e.hp -= b.damage
                        if e.hp <= 0:
                            e.alive = False
                            self.score += 1
                            self.kill_count += 1
                        break # Bullet hits one enemy
            
            elif b.owner == EntityType.ENEMY_BULLET:
                if physics.check_aabb_collision(b, self.player):
                    b.alive = False
                    self.player.hp -= 1 # Using 1 hp per hit for now
                    self.score -=1.2
                    # Original code: herolife -= 1. 
        for e in self.enemies:
            if physics.check_aabb_collision(e, self.player):
                e.alive = False
                self.player.hp -= 1
                self.score -=1.2
                e.hp -= 1
                if e.hp<=0:
                    e.alive = False
                    self.score += 1
                    self.kill_count += 1
                break

    def _cleanup_entities(self):
        # Remove dead or out of bounds
        
        # Bullets
        active_bullets = []
        for b in self.bullets:
            if b.alive and not physics.check_boundaries(b, self.width, self.height):
                active_bullets.append(b)
        self.bullets = active_bullets
        
        # Enemies
        active_enemies = []
        for e in self.enemies:
            # Enemies falling off bottom
            if e.y > self.height + 100:
                e.alive = False
            
            if e.alive:
                active_enemies.append(e)
        self.enemies = active_enemies

    def _get_state_dict(self):
        return {
            'player': self.player,
            'enemies': self.enemies,
            'bullets': self.bullets,
            'score': self.score,
            'kill_count': self.kill_count,
            'game_over': self.game_over
        }
