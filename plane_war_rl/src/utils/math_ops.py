import math

def normalize_vector(vx, vy):
    dist = math.hypot(vx, vy)
    if dist == 0:
        return 0, 0
    return vx / dist, vy / dist

def distance(x1, y1, x2, y2):
    return math.hypot(x1 - x2, y1 - y2)
