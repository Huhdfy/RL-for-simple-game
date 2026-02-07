import pygame as pg
import sys
import random
import keyboard
from pygame.locals import *
# 导入所有常量
import os
import math as mt

bullet_path1 = r'D:\code\pythonProject\test\8d9de0cc8a14e7038ca5c3c8580d12c.png'
bullet_path2 = r'./test/bullet2.png'
enemy_bullet_p = r'D:\code\pythonProject\test\286cf541c5eb258ed4f7541e55b95fe.png'
enemy_bullet = pg.image.load(enemy_bullet_p)
enemy_bullet = pg.transform.scale(enemy_bullet,(22,62))
enemy_list = r'D:\code\pythonProject\.venv\Anime\faces\faces'
faces = os.listdir(enemy_list)
faces = [os.path.join(enemy_list,f) for f in faces]
efs = [file for file in faces]
height = 800
width = 800
enemys = []
bg_path = r"C:\Users\86153\OneDrive\Desktop\无标题.png"
if not os.path.exists(bg_path):
    # Fallback if specific path doesn't exist, create a black surface or use a default
    back_ground = pg.Surface((840, 840))
else:
    back_ground = pg.image.load(bg_path)
    back_ground = pg.transform.scale(back_ground,(840,840))

# Initialize Mixer
pg.mixer.init()
try:
    pg.mixer.music.load(r'D:\code\pythonProject\test\茶太 - だんご大家族 (团子大家族).mp3')
    pg.mixer.music.play(-1)
except Exception as e:
    print(f"Music load error: {e}")


bullet1 = pg.image.load(bullet_path1)
bullet1 = pg.transform.scale(bullet1,(22,56))
bullet2 = pg.image.load(bullet_path2)

image = pg.image.load(r"./test/img.png")
new_image = pg.transform.scale(image,(70,89))
bullets = []


class Bullet:
    def __init__(self, x, y, vx, vy, img, damage):
        self.img = img
        self.vx = vx
        self.vy = vy
        self.img_rec = self.img.get_rect()
        self.img_rec.centerx = x
        self.img_rec.centery = y
        # Float coordinates for smoother movement
        self.true_x = float(x)
        self.true_y = float(y)
        self.damage = damage

    def move(self):
        self.true_x += self.vx
        self.true_y += self.vy
        self.img_rec.centerx = int(self.true_x)
        self.img_rec.centery = int(self.true_y)

    def draw(self, screen):
        screen.blit(self.img, self.img_rec)


class Enemy:
    def __init__(self, img, x, health, behavior_type='normal'):
        self.speed = random.uniform(1.5, 3.5)
        self.img = img
        self.rec = self.img.get_rect()
        self.rec.x = x
        self.rec.y = -50 # Start slightly above screen
        self.shoot_timer = random.randint(60, 150)
        self.health = health
        self.behavior_type = behavior_type
        self.t = 0 # Time variable for wave motion

    def move(self, target_x, target_y):
        self.t += 0.05
        
        # Behavior Logic
        if self.behavior_type == 'normal':
            # Basic tracking: slowly move towards player X
            if self.rec.centerx < target_x:
                self.rec.x += 1
            elif self.rec.centerx > target_x:
                self.rec.x -= 1
            self.rec.y += self.speed

        elif self.behavior_type == 'wavy':
            # Sine wave movement 
            self.rec.x += mt.sin(self.t) * 4
            self.rec.y += self.speed * 0.8

        elif self.behavior_type == 'dash':
            # Fast fall, less tracking
            self.rec.y += self.speed * 1.5
            # Occasional horizontal dash towards player
            if abs(self.rec.centerx - target_x) > 50:
                if self.rec.centerx < target_x:
                    self.rec.x += 2
                else:
                    self.rec.x -= 2

        # Screen boundaries
        if self.rec.right > width:
            self.rec.right = width
        if self.rec.left < 0:
            self.rec.left = 0
            
        # Remove if too far down (handled in main loop, but clamping here)
        # We don't limit Y because they need to fall off screen

    def shoot(self, target_rec):
        self.shoot_timer -= 1
        if self.shoot_timer <= 0:
            # Calculate Aim
            if random.random() < 0.3: # 30% chance to aim at player
                dx = target_rec.centerx - self.rec.centerx
                dy = target_rec.centery - self.rec.centery
                dist = mt.hypot(dx, dy)
                if dist != 0:
                    vx = (dx / dist) * 4
                    vy = (dy / dist) * 4
                else:
                    vx, vy = 0, 4
            else:
                 # Standard shot down
                 vx = 0
                 vy = 4
                 
            # Bullet spawn point
            bullet_x = self.rec.centerx
            bullet_y = self.rec.bottom
            
            # Create bullet
            # Note: enemy_bullet variable is global in this file
            temp = Bullet(bullet_x, bullet_y, vx, vy, enemy_bullet, 4)
            bullets.append(temp)

            self.shoot_timer = random.randint(120, 240)  # Reset timer

    def draw(self, screen):
        screen.blit(self.img, self.rec)


def main():

    herolife = 10
    score = 0
    pg.init()
    screen = pg.display.set_mode((840, 840))
    
    # Pre-check enemies list to avoid crashes if empty or invalid
    if not efs:
        print("No enemy images found!")
        sys.exit()

    ees = random.sample(efs, min(5, len(efs)))
    for ee in ees:
        ed = pg.image.load(ee)
        ed = pg.transform.scale(ed,(96,96))
        # Pass random behavior
        b_type = random.choice(['normal', 'normal', 'wavy'])
        example = Enemy(ed, random.randint(0, 700), 6, b_type)
        enemys.append(example)
    
    clock = pg.time.Clock()

    image_rec = new_image.get_rect()
    image_rec.center = (400, 800)
    
    # Movement speed
    move_speed = 6

    while True:
        screen.fill((0, 0, 0))
        
        # Draw background if it exists
        if 'back_ground' in locals() or 'back_ground' in globals():
             screen.blit(back_ground, (0,0))
        
        screen.blit(new_image, image_rec)

        # 1. OPTIMIZED ENEMY GENERATION
        # Increase difficulty more smoothly
        maxsize = 4 + int(score / 500)
        if maxsize > 25: 
            maxsize = 25
            
        if len(enemys) < maxsize:
            if random.randint(0, 100) < 5: 
                try:
                    ed = pg.image.load(random.choice(efs))
                    ed = pg.transform.scale(ed, (96, 96))
                    enemy_hp = 6 + int(score / 1000)
                    
                    # Random behavior based on score/difficulty
                    if score < 1000:
                        b_type = 'normal'
                    else:
                        b_type = random.choice(['normal', 'wavy', 'dash'])
                        
                    example = Enemy(ed, random.randint(0, 700), enemy_hp, b_type)
                    enemys.append(example)
                except Exception as e:
                    print(f"Error loading enemy: {e}")

        for e in enemys:
            # Pass player position for tracking/aiming
            e.move(image_rec.centerx, image_rec.centery)
            e.shoot(image_rec) 
            e.draw(screen)

        for blt in bullets:
            blt.move()
            # Remove off-screen bullets
            if blt.img_rec.y < -50 or blt.img_rec.y > height + 50 or blt.img_rec.x < -50 or blt.img_rec.x > width + 50:
                bullets.remove(blt)
                continue
            blt.draw(screen)

        pg.display.set_caption('分数：'+str(score)+'  heart:'+str(herolife))
        
        # Boundary checks
        image_rec.clamp_ip(screen.get_rect())

        if score >= 50000:
            enemys.clear()
            
        # 2. EVENT HANDLING
        for event in pg.event.get():
                if event.type == pg.QUIT:
                    sys.exit()
                
                # Mouse shooting
                if event.type == pg.MOUSEBUTTONDOWN:
                    if event.button == 1: # Left click
                        # Speed 8 up (vy = -8, vx = 0)
                        blt = Bullet(image_rec.centerx-11, image_rec.top, 0, -8, bullet1, 4)
                        bullets.append(blt)

                    if event.button == 3: # Right click
                        # Speed 3 up (vy = -3, vx = 0)
                        blt = Bullet(image_rec.centerx-11, image_rec.top, 0, -3, bullet2, 2)
                        bullets.append(blt)

        # 3. SMOOTH MOVEMENT CONTROLS
        keys = pg.key.get_pressed()
        if keys[pg.K_w] or keys[pg.K_UP]:
            image_rec.y -= move_speed
        if keys[pg.K_s] or keys[pg.K_DOWN]:
            image_rec.y += move_speed
        if keys[pg.K_a] or keys[pg.K_LEFT]:
            image_rec.x -= move_speed
        if keys[pg.K_d] or keys[pg.K_RIGHT]:
            image_rec.x += move_speed

        # 4. COLLISION LOGIC
        for e in enemys[:]:       
            rect1 = e.rec
            enemy_hit = False
            
            for i in bullets[:]:
                # Check based on bullet velocity direction relative to targets
                # Player bullets move UP (vy < 0) or generally away from player? 
                # Actually, strictly distinguishing by velocity is risky if we add homing.
                # Just checking if it's a "Player Bullet" roughly.
                # Current simple logic: Speed Up = Player, Speed Down = Enemy.
                # With vectors: vy < 0 is UP. 
                
                # Simple heuristic: Player bullets go UP (vy < 0), Enemy bullets go DOWN (vy >= 0).
                # This might break if player shoots down, but for now standard space shooter rules apply:
                
                if i.vy < 0 and i.img_rec.colliderect(rect1):
                    if i in bullets: 
                        bullets.remove(i)
                    e.health -= i.damage
                    if e.health <= 0:
                        if e in enemys:
                            enemys.remove(e)
                            score += 50
                        enemy_hit = True
                        break 
            
            if enemy_hit: continue

        # Enemy Bullets hitting Player
        for i in bullets[:]:
             # Enemy bullets go DOWN (vy > 0) or hold still (mines?). 
             # Also allow small upward drift for "aimed" if player is above? 
             # Safer: Collide with player if bullet IS NOT moving purely UP?
             # Or just check if it collides and assume friendly fire is OFF.
             # Let's rely on vy >= 0 for enemy bullets for now, as enemies act from top.
             
             if i.vy >= 0 and image_rec.colliderect(i.img_rec):
                if i in bullets:
                    bullets.remove(i)
                herolife -= 1
                if herolife <= 0:
                    print(f"Final Score: {score}")
                    sys.exit()

        clock.tick(60) 
        pg.display.flip()

    print(score)


if __name__ == '__main__':
    main()





