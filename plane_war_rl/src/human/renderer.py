import pygame
import os
try:
    from ..core.entities import EntityType
except ImportError:
    from core.entities import EntityType

class Renderer:
    def __init__(self, config, asset_path_root="."):
        self.width = config['window']['width']
        self.height = config['window']['height']
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("PlaneWar RL Core (Human Mode)")
        
        self.assets = {}
        self._load_assets(asset_path_root)
        
        # Font
        pygame.font.init()
        self.font = pygame.font.SysFont('Arial', 24)
        
        # Audio
        self._init_audio(asset_path_root)

    def _init_audio(self, root):
        pygame.mixer.init()
        bgm_path = os.path.join(root, 'plane_war_rl', 'assets', 'audio', 'bgm.mp3')
        if os.path.exists(bgm_path):
            try:
                pygame.mixer.music.load(bgm_path)
                pygame.mixer.music.play(-1)
            except Exception as e:
                print(f"Error loading BGM: {e}")
        else:
            print(f"Warning: BGM not found at {bgm_path}")

    def _load_assets(self, root):
        # Base Asset Path
        asset_base = os.path.join(root, 'plane_war_rl', 'assets', 'images')
        
        def load_img(name, size=None):
            path = os.path.join(asset_base, name)
            if not os.path.exists(path):
                # Try finding in root for backward compat or direct name
                path = os.path.join(root, name)
            
            if not os.path.exists(path):
                 print(f"Warning: Asset {name} not found, creating placeholder.")
                 surf = pygame.Surface(size if size else (32, 32))
                 surf.fill((255, 0, 255))
                 return surf
            
            try:
                img = pygame.image.load(path).convert_alpha()
                if size:
                    img = pygame.transform.scale(img, size)
                return img
            except Exception as e:
                print(f"Error loading {name}: {e}")
                surf = pygame.Surface(size if size else (32, 32))
                surf.fill((255, 0, 0))
                return surf

        # System Files
        self.assets['player'] = load_img("player.png", (70, 89))
        self.assets['bullet_player'] = load_img("bullet_player_fast.png", (22, 56))
        self.assets['bullet_player_slow'] = load_img("bullet_player_slow.png", (22, 56))
        self.assets['bullet_enemy'] = load_img("bullet_enemy.png", (22, 62))
        self.assets['bg'] = load_img("background.png", (840, 840))

        # Enemy Images
        self.enemy_imgs = []
        
        enemies_dir = os.path.join(asset_base, 'enemies')
        if os.path.exists(enemies_dir):
            potential_enemies = [f for f in os.listdir(enemies_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            # Limit to 50 to avoid long load times
            import random
            if len(potential_enemies) > 50:
                potential_enemies = random.sample(potential_enemies, 50)
                
            for f in potential_enemies:
                 self.enemy_imgs.append(load_img(os.path.join('enemies', f), (96, 96)))

        # Fallback
        if not self.enemy_imgs:
             print("Warning: No enemy images found. Using bullet_player_slow as fallback.")
             self.enemy_imgs.append(load_img("bullet_player_slow.png", (96, 96)))

    def draw(self, state, debug_texts=None):
        self.screen.fill((0, 0, 0))
        
        # BG
        if 'bg' in self.assets:
            self.screen.blit(self.assets['bg'], (0, 0))
            
        # Draw Entities
        self._draw_entity(state['player'], self.assets['player'])
        
        for e in state['enemies']:
            # Pick image based on UID to be consistent but random-looking
            idx = e.uid % len(self.enemy_imgs)
            self._draw_entity(e, self.enemy_imgs[idx])
            
        for b in state['bullets']:
            if b.owner == EntityType.PLAYER_BULLET:
                # heuristic: damage 4 is fast, damage 2 is slow/spread
                if b.damage >= 4:
                    img = self.assets['bullet_player']
                else:
                    img = self.assets.get('bullet_player_slow', self.assets['bullet_player'])
            else:
                img = self.assets['bullet_enemy']
            self._draw_entity(b, img)
            
        # UI
        score_text = self.font.render(f"Score: {state['score']}", True, (255, 255, 255))
        hp_text = self.font.render(f"HP: {state['player'].hp}", True, (255, 0, 0))
        
        self.screen.blit(score_text, (10, 10))
        self.screen.blit(hp_text, (10, 40))

        # Debug Text
        if debug_texts:
            y_offset = 70
            for text in debug_texts:
                debug_surf = self.font.render(str(text), True, (255, 0, 0)) # Red color
                self.screen.blit(debug_surf, (10, y_offset))
                y_offset += 30
        
        if state['game_over']:
            go_text = self.font.render("GAME OVER", True, (255, 0, 0))
            self.screen.blit(go_text, (self.width//2 - 60, self.height//2))

        pygame.display.flip()

    def _draw_entity(self, entity, image):
        # Entity x,y are center coordinates.
        # Pygame blit takes top-left.
        top_left_x = entity.x - entity.width / 2
        top_left_y = entity.y - entity.height / 2
        self.screen.blit(image, (top_left_x, top_left_y))
