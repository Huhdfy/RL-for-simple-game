import sys
import os
import yaml
import pygame
import time

# Ensure we can import modules from src
sys.path.append(os.path.join(os.path.dirname(__file__), 'plane_war_rl'))

from plane_war_rl.src.core.engine import PlaneWarEngine
from plane_war_rl.src.human.controller import Controller
from plane_war_rl.src.human.renderer import Renderer

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main():
    # 1. Load Config
    config_path = os.path.join(os.path.dirname(__file__), 'plane_war_rl', 'config', 'game_config.yaml')
    config = load_config(config_path)
    
    # 2. Init Engine
    engine = PlaneWarEngine(config)
    state = engine.reset(seed=int(time.time()))
    
    # 3. Init Human Layers
    renderer = Renderer(config, asset_path_root=os.path.dirname(__file__))
    controller = Controller()
    
    clock = pygame.time.Clock()
    fps = config['window']['fps']
    
    running = True
    while running:
        # Check Pygame Events (Quit, etc)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        if not running:
            break
            
        # Get Action
        action = controller.get_action()
        
        # Step Engine
        state = engine.step(action)
        
        # Render
        renderer.draw(state)
        
        # Cap FPS
        clock.tick(fps)
        
        if state['game_over']:
            # Simple restart logic ?
            pass
            
    print(engine.kill_count)
    pygame.quit()
    print(engine.kill_count)
    print(engine.score)


if __name__ == "__main__":
    main()
