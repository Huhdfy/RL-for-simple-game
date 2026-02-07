import pygame

class Controller:
    def __init__(self):
        self.action_map = {
            pygame.K_w: 1,      # Up
            pygame.K_UP: 1,
            pygame.K_s: 2,      # Down
            pygame.K_DOWN: 2,
            pygame.K_a: 3,      # Left
            pygame.K_LEFT: 3,
            pygame.K_d: 4,      # Right
            pygame.K_RIGHT: 4,
            pygame.K_SPACE: 5,  # Shoot
             # Mouse logic handles separate shooting usually, 
             # but we'll map keyboard space for simplicity in RL mapping.
             # We can also handle mouse in get_action if needed.
        }

    def get_action(self):
        """
        Polls Pygame events and returns an integer action.
        Priority: Shoot > Up/Down/Left/Right > Idle
        This simpler version doesn't support diagonal movement natively 
        if the Engine only accepts one discrete int.
        """
        keys = pygame.key.get_pressed()
        
        # Check shooting first (can shoot while moving? 
        # If engine accepts only 1 action, we prioritize. 
        # Ideally, Action Space should be MultiDiscrete or we interleave.)
        # For this logic: 
        # Input State
        keys = pygame.key.get_pressed()
        mouse = pygame.mouse.get_pressed()
        
        is_shoot1 = keys[pygame.K_SPACE] or mouse[0] # Left Click
        is_shoot2 = mouse[2] # Right Click (button 3 is index 2)
        
        # Base Movement
        base_action = 0
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            base_action = 1
        elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
            base_action = 2
        elif keys[pygame.K_a] or keys[pygame.K_LEFT]:
            base_action = 3
        elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            base_action = 4
            
        # Combine
        if is_shoot1:
            if base_action == 0: return 5
            return base_action + 5 # 6-9
        
        if is_shoot2:
            if base_action == 0: return 10
            return base_action + 10 # 11-14
            
        return base_action
