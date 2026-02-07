import math

def check_aabb_collision(a, b) -> bool:
    """
    Check if two entities collide using Axis-Aligned Bounding Box.
    a, b: BaseEntity or subclasses
    """
    return (a.left < b.right and
            a.right > b.left and
            a.top < b.bottom and
            a.bottom > b.top)

def update_positions(entities, dt=1.0):
    """
    Update position based on velocity.
    """
    for entity in entities:
        if entity.alive:
            entity.x += entity.vx * dt
            entity.y += entity.vy * dt

def check_boundaries(entity, width, height, margin=50):
    """
    Check if entity is out of bounds. 
    Returns True if out of bounds (and likely should be removed).
    """
    if (entity.y < -margin or entity.y > height + margin or 
        entity.x < -margin or entity.x > width + margin):
        return True
    return False

def clamp_player(player, width, height):
    """
    Keep player within screen bounds.
    """
    half_w = player.width / 2
    half_h = player.height / 2
    
    if player.x - half_w < 0:
        player.x = half_w
    if player.x + half_w > width:
        player.x = width - half_w
        
    if player.y - half_h < 0:
        player.y = half_h
    if player.y + half_h > height:
        player.y = height - half_h
