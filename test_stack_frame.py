
import pygame
import random
import math

# --- 配置参数 ---
SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 700
CELL_SIZE = 80  # 迷宫格子大小
COLS = SCREEN_WIDTH // CELL_SIZE
ROWS = SCREEN_HEIGHT // CELL_SIZE

# 颜色定义
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 50, 50)
BLUE = (50, 50, 200)
GRAY = (50, 50, 50)
BULLET_COLOR = (0, 0, 0)

# 游戏设置
FPS = 60
TANK_SPEED = 3
ROTATION_SPEED = 3
BULLET_SPEED = 5
MAX_BULLET_BOUNCES = 5
TANK_SIZE = 25
BULLET_RADIUS = 4

# --- 初始化 Pygame ---
pygame.init()
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Python 坦克动荡 (Tank Trouble Clone)")
clock = pygame.time.Clock()

# --- 迷宫生成算法 (递归回溯) ---
class Wall:
    def __init__(self, x, y, w, h):
        self.rect = pygame.Rect(x, y, w, h)

    def draw(self, surface):
        pygame.draw.rect(surface, GRAY, self.rect)

def generate_maze():
    # 初始化网格: visited = False
    grid = [[False for _ in range(ROWS)] for _ in range(COLS)]
    stack = []
    walls = []
    
    # 起点
    current_cell = (0, 0)
    grid[0][0] = True
    stack.append(current_cell)
    
    # 记录墙壁位置的临时数据 (cx, cy, direction)
    # 这是一个简化的迷宫生成，我们先生成全墙，然后打通
    # 为了物理碰撞简单，我们反向思考：生成所有的墙，然后根据算法移除墙不太好做
    # 这里使用简单的方案：先生成迷宫数据，再根据数据构建墙体对象
    
    # 迷宫数据结构：每个格子有 [上, 右, 下, 左] 的墙
    maze_data = [[ [True, True, True, True] for _ in range(ROWS)] for _ in range(COLS)]

    while stack:
        cx, cy = current_cell
        neighbors = []
        
        # 检查邻居
        directions = [
            (0, -1, 0, 2), # 上 (dx, dy, wall_index_curr, wall_index_next)
            (1, 0, 1, 3),  # 右
            (0, 1, 2, 0),  # 下
            (-1, 0, 3, 1)  # 左
        ]
        
        for dx, dy, wi_c, wi_n in directions:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < COLS and 0 <= ny < ROWS and not grid[nx][ny]:
                neighbors.append((nx, ny, wi_c, wi_n))
        
        if neighbors:
            nx, ny, wi_c, wi_n = random.choice(neighbors)
            # 打通墙壁
            maze_data[cx][cy][wi_c] = False
            maze_data[nx][ny][wi_n] = False
            
            grid[nx][ny] = True
            stack.append(current_cell)
            current_cell = (nx, ny)
        else:
            current_cell = stack.pop()
            
    # 将迷宫数据转换为 Wall 对象列表
    wall_thickness = 4
    wall_objs = []
    
    # 添加四周边界
    wall_objs.append(Wall(0, 0, SCREEN_WIDTH, wall_thickness)) # Top
    wall_objs.append(Wall(0, SCREEN_HEIGHT - wall_thickness, SCREEN_WIDTH, wall_thickness)) # Bottom
    wall_objs.append(Wall(0, 0, wall_thickness, SCREEN_HEIGHT)) # Left
    wall_objs.append(Wall(SCREEN_WIDTH - wall_thickness, 0, wall_thickness, SCREEN_HEIGHT)) # Right

    for x in range(COLS):
        for y in range(ROWS):
            px = x * CELL_SIZE
            py = y * CELL_SIZE
            # 只需检查 右 和 下，避免重复 (除了最后一行/列)
            if maze_data[x][y][1]: # 右墙
                wall_objs.append(Wall(px + CELL_SIZE - wall_thickness//2, py, wall_thickness, CELL_SIZE))
            if maze_data[x][y][2]: # 下墙
                wall_objs.append(Wall(px, py + CELL_SIZE - wall_thickness//2, CELL_SIZE, wall_thickness))
                
    # 随机移除一些墙壁，增加连通性，避免死胡同太多
    if len(wall_objs) > 20:
        for _ in range(int(len(wall_objs) * 0.1)):
            wall_objs.pop(random.randint(4, len(wall_objs)-1))
            
    return wall_objs

# --- 游戏对象类 ---

class Bullet:
    def __init__(self, x, y, angle, owner):
        self.x = x
        self.y = y
        self.angle = angle
        self.speed = BULLET_SPEED
        self.dx = math.cos(math.radians(self.angle)) * self.speed
        self.dy = -math.sin(math.radians(self.angle)) * self.speed
        self.bounces = 0
        self.owner = owner
        self.active = True
        self.rect = pygame.Rect(x - BULLET_RADIUS, y - BULLET_RADIUS, BULLET_RADIUS*2, BULLET_RADIUS*2)

    def move(self, walls):
        # 分轴移动以处理反弹
        self.x += self.dx
        self.rect.x = int(self.x)
        
        # X轴碰撞检测
        for wall in walls:
            if self.rect.colliderect(wall.rect):
                self.dx *= -1
                self.bounces += 1
                self.x += self.dx # 推出墙壁
                self.rect.x = int(self.x)
                break
        
        self.y += self.dy
        self.rect.y = int(self.y)
        
        # Y轴碰撞检测
        for wall in walls:
            if self.rect.colliderect(wall.rect):
                self.dy *= -1
                self.bounces += 1
                self.y += self.dy
                self.rect.y = int(self.y)
                break
                
        if self.bounces > MAX_BULLET_BOUNCES:
            self.active = False
            
        # 边界检查 (作为保险)
        if self.x < 0 or self.x > SCREEN_WIDTH or self.y < 0 or self.y > SCREEN_HEIGHT:
            self.active = False

    def draw(self, surface):
        pygame.draw.circle(surface, BULLET_COLOR, (int(self.x), int(self.y)), BULLET_RADIUS)

class Tank:
    def __init__(self, x, y, color, controls):
        self.x = x
        self.y = y
        self.angle = 0 # 角度
        self.color = color
        self.controls = controls # 字典: {'up', 'down', 'left', 'right', 'shoot'}
        self.rect = pygame.Rect(x, y, TANK_SIZE, TANK_SIZE)
        self.original_image = pygame.Surface((TANK_SIZE, TANK_SIZE), pygame.SRCALPHA)
        self.original_image.fill((0,0,0,0))
        
        # 绘制坦克身体
        pygame.draw.rect(self.original_image, color, (0, 0, TANK_SIZE, TANK_SIZE))
        # 绘制炮管指示
        pygame.draw.rect(self.original_image, BLACK, (TANK_SIZE//2 - 2, 0, 4, TANK_SIZE//2))
        
        self.image = self.original_image
        self.mask = pygame.mask.from_surface(self.image)
        
        self.cooldown = 0
        self.bullets = []
        self.score = 0
        self.is_dead = False

    def update(self, keys_pressed, mouse_pressed, walls):
        if self.is_dead: return

        # 冷却处理
        if self.cooldown > 0:
            self.cooldown -= 1

        # 旋转
        if keys_pressed[self.controls['left']]:
            self.angle += ROTATION_SPEED
        if keys_pressed[self.controls['right']]:
            self.angle -= ROTATION_SPEED

        # 移动计算
        dx = 0
        dy = 0
        moved = False
        
        if keys_pressed[self.controls['up']]:
            dx = math.cos(math.radians(self.angle + 90)) * TANK_SPEED
            dy = -math.sin(math.radians(self.angle + 90)) * TANK_SPEED
            moved = True
        elif keys_pressed[self.controls['down']]:
            dx = -math.cos(math.radians(self.angle + 90)) * (TANK_SPEED * 0.5)
            dy = math.sin(math.radians(self.angle + 90)) * (TANK_SPEED * 0.5)
            moved = True

        # 碰撞检测 (简单的矩形检测)
        if moved:
            # X轴尝试移动
            self.x += dx
            self.rect.centerx = int(self.x)
            hit = False
            for wall in walls:
                if self.rect.colliderect(wall.rect):
                    hit = True
            if hit:
                self.x -= dx # 撤销移动
                self.rect.centerx = int(self.x)

            # Y轴尝试移动
            self.y += dy
            self.rect.centery = int(self.y)
            hit = False
            for wall in walls:
                if self.rect.colliderect(wall.rect):
                    hit = True
            if hit:
                self.y -= dy
                self.rect.centery = int(self.y)

        # 射击
        # 兼容鼠标和键盘射击
        shoot_triggered = False
        if isinstance(self.controls['shoot'], int): # 键盘键值
            if keys_pressed[self.controls['shoot']]:
                shoot_triggered = True
        elif self.controls['shoot'] == 'mouse': # 鼠标左键
            if mouse_pressed[0]:
                shoot_triggered = True

        if shoot_triggered and self.cooldown == 0 and len(self.bullets) < 5:
            self.shoot()

    def shoot(self):
        # 计算炮口位置
        offset_dist = TANK_SIZE // 2 + 5
        spawn_x = self.x + math.cos(math.radians(self.angle + 90)) * offset_dist
        spawn_y = self.y - math.sin(math.radians(self.angle + 90)) * offset_dist
        
        bullet = Bullet(spawn_x, spawn_y, self.angle + 90, self)
        self.bullets.append(bullet)
        self.cooldown = 20 # 射击间隔帧数

    def draw(self, surface):
        if self.is_dead: return
        
        # 旋转图像
        rotated_image = pygame.transform.rotate(self.original_image, self.angle)
        new_rect = rotated_image.get_rect(center=self.rect.center)
        surface.blit(rotated_image, new_rect)

# --- 主游戏逻辑 ---

def get_random_spawn_point(walls):
    while True:
        x = random.randint(CELL_SIZE, SCREEN_WIDTH - CELL_SIZE)
        y = random.randint(CELL_SIZE, SCREEN_HEIGHT - CELL_SIZE)
        rect = pygame.Rect(x, y, TANK_SIZE, TANK_SIZE)
        hit = False
        for wall in walls:
            if rect.colliderect(wall.rect):
                hit = True
                break
        if not hit:
            return x, y

def main():
    # 生成地图
    walls = generate_maze()
    
    # 获取出生点
    p1_x, p1_y = get_random_spawn_point(walls)
    p2_x, p2_y = get_random_spawn_point(walls)
    # 确保两人不要离太近
    while math.dist((p1_x, p1_y), (p2_x, p2_y)) < 200:
        p2_x, p2_y = get_random_spawn_point(walls)

    # 玩家配置
    # 玩家1：WASD 移动，空格射击
    p1 = Tank(p1_x, p1_y, RED, {
        'up': pygame.K_w, 'down': pygame.K_s, 
        'left': pygame.K_a, 'right': pygame.K_d, 
        'shoot': pygame.K_SPACE
    })
    
    # 玩家2：方向键 移动，鼠标点击射击 (满足要求)
    # 注意：这里鼠标只负责开火，方向仍由键盘控制，因为纯鼠标控制坦克移动体验很差
    p2 = Tank(p2_x, p2_y, BLUE, {
        'up': pygame.K_UP, 'down': pygame.K_DOWN, 
        'left': pygame.K_LEFT, 'right': pygame.K_RIGHT, 
        'shoot': 'mouse' # 特殊标记
    })

    tanks = [p1, p2]
    all_bullets = []

    running = True
    game_over = False
    winner_text = ""

    font = pygame.font.SysFont('Arial', 32)
    small_font = pygame.font.SysFont('Arial', 20)

    while running:
        # --- 事件处理 ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r and game_over:
                    main() # 递归调用重启 (简单粗暴的方法)
                    return
                if event.key == pygame.K_ESCAPE:
                    running = False

        keys = pygame.key.get_pressed()
        mouse = pygame.mouse.get_pressed()

        # --- 游戏逻辑更新 ---
        if not game_over:
            # 更新坦克
            for tank in tanks:
                tank.update(keys, mouse, walls)
                
                # 收集所有坦克发射的子弹
                for b in tank.bullets:
                    if b not in all_bullets:
                        all_bullets.append(b)
                tank.bullets = [b for b in tank.bullets if b.active] # 清理坦克内的引用

            # 更新子弹
            for b in all_bullets:
                if b.active:
                    b.move(walls)
                    
                    # 子弹击中坦克检测
                    for tank in tanks:
                        if not tank.is_dead:
                            # 简单的距离检测
                            dist = math.hypot(b.x - tank.x, b.y - tank.y)
                            if dist < TANK_SIZE / 2 + BULLET_RADIUS:
                                tank.is_dead = True
                                b.active = False
                                game_over = True
                                if tank == p1:
                                    winner_text = "BLUE WINS!"
                                else:
                                    winner_text = "RED WINS!"
            
            # 清理非活跃子弹
            all_bullets = [b for b in all_bullets if b.active]

        # --- 绘制 ---
        screen.fill(WHITE)
        
        # 画墙
        for wall in walls:
            wall.draw(screen)
            
        # 画坦克
        for tank in tanks:
            tank.draw(screen)
            
        # 画子弹
        for b in all_bullets:
            b.draw(screen)

        # UI
        if game_over:
            text = font.render(winner_text, True, BLACK)
            restart_text = small_font.render("Press 'R' to Restart", True, GRAY)
            text_rect = text.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2 - 20))
            restart_rect = restart_text.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2 + 20))
            screen.blit(text, text_rect)
            screen.blit(restart_text, restart_rect)
        
        # 控制提示
        controls_text = small_font.render("P1: WASD+Space | P2: Arrows+Mouse Click", True, (150, 150, 150))
        screen.blit(controls_text, (10, SCREEN_HEIGHT - 30))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    main()
