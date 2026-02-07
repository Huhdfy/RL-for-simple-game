# plane_war_rl 实体定义文档 (`entities.py`)

本文档主要对 `src/core/entities.py` 文件进行详细解读，包括其中使用的 `dataclasses` 库、装饰器的作用以及核心代码逻辑。

## 1. `dataclasses` 库的使用

### 什么是 `dataclasses`？
`dataclasses` 是 Python 3.7 引入的标准库模块，用于简化**数据类**（Data Class）的创建。数据类是指主要用于存储数据的类。

### 为什么使用它？
在传统的 Python 类中，为了初始化对象属性，我们需要手动编写 `__init__` 方法，甚至还需要编写 `__repr__` (用于打印)、`__eq__` (用于比较) 等方法。`dataclasses` 可以自动通过装饰器 `@dataclass` 为我们生成这些方法，极大地减少了样板代码（Boilerplate Code）。

### 在本项目中的应用
在 `entities.py` 中，所有的实体类（`BaseEntity`, `Player`, `Bullet`, `Enemy`）都使用了 `@dataclass`。

**示例对比：**

**使用 `dataclasses` (当前代码):**
```python
@dataclass
class Player(BaseEntity):
    hp: int = 10
    shoot_timer: int = 0
```

**传统写法 (如果不使用 dataclasses):**
```python
class Player(BaseEntity):
    def __init__(self, uid, x, y, width, height, vx=0.0, vy=0.0, alive=True, hp=10, shoot_timer=0, score=0):
        super().__init__(uid, x, y, width, height, vx, vy, alive)
        self.hp = hp
        self.shoot_timer = shoot_timer
        self.score = score

    def __repr__(self):
        return f"Player(uid={self.uid}, hp={self.hp}, ...)"
```
可以看到，使用 `dataclasses` 后代码更加简洁清晰，且自动获得了打印和比较能力。

---

## 2. 装饰器的用法和作用

文件主要涉及两个装饰器：`@dataclass` 和 `@property`。

### `@dataclass`
*   **来源**: `from dataclasses import dataclass`
*   **作用**: 修饰类别，自动生成 `__init__`, `__repr__`, `__eq__` 等特殊方法。
*   **应用**: 用于 `BaseEntity` 及其子类，声明了类中的字段（如 `uid`, `x`, `y`），无需手动编写构造函数。

### `@property`
*   **来源**: Python 内置装饰器
*   **作用**: 将一个类方法（Method）变成一个属性（Attribute）调用。通常用于实现**计算属性**（Computed Properties）或 Getter 方法。
*   **应用**: 在 `BaseEntity` 类中，`x` 和 `y` 表示实体的**中心坐标**。但在碰撞检测或绘图时，我们经常需要知道上下左右边缘的坐标。
    *   `left`, `right`, `top`, `bottom`: 通过 `x`, `y` 和 `width`, `height` 动态计算得出。
    *   **优点**: 保证了数据的一致性。如果我们修改了 `x` 坐标，`left` 和 `right` 会自动更新，因为它们是实时计算的，而不是存储的静态变量。

```python
    @property
    def left(self) -> float:
        return self.x - self.width / 2  # 不需要加括号调用，直接 entity.left
```

---

## 3. 代码逻辑分析

该文件定义了游戏中的核心实体对象结构。

### 3.1 枚举 `EntityType`
定义了游戏中存在的四种实体类型，使用了 `enum.auto()` 自动分配值，便于管理和类型判断。
*   `PLAYER`: 玩家飞机
*   `ENEMY`: 敌机
*   `PLAYER_BULLET`: 玩家发射的子弹
*   `ENEMY_BULLET`: 敌人发射的子弹

### 3.2 基类 `BaseEntity`
所有游戏物体的父类，包含了共有的属性：
*   **物理属性**:
    *   `x`, `y`: **中心点**坐标。
    *   `width`, `height`: 尺寸。
    *   `vx`, `vy`: 速度向量（Velocity X/Y），决定物体下一帧的移动方向。
*   **状态属性**:
    *   `uid`: 唯一标识符。
    *   `alive`: 是否存活标记，用于逻辑循环中清理已销毁的对象。
*   **计算属性 (Properties)**:
    *   提供了 `left`, `right`, `top`, `bottom` 方便获取边界。
    *   `rect_tuple`: 返回 `(left, top, width, height)`，这是 Pygame 等绘图库常用的矩形定义格式（左上角坐标 + 宽高），方便渲染层直接调用。

### 3.3 子类定义
通过继承 `BaseEntity`，子类复用了基础属性，并扩展了各自特有的数据：

*   **`Player` (玩家)**
    *   `hp`: 生命值 (默认为 10)。
    *   `shoot_timer`: 射击冷却计时器。
    *   `score`: 玩家得分。

*   **`Bullet` (子弹)**
    *   `damage`: 伤害值。
    *   `owner`: 标记是谁发射的子弹（`EntityType`），防止误伤友军。

*   **`Enemy` (敌人)**
    *   `hp`, `max_hp`: 当前血量和最大血量。
    *   `behavior_type`: 行为模式字符串 (如 'normal')，用于 AI 控制逻辑。
    *   `t`: 时间变量，通常用于正弦波移动等复杂轨迹计算。

## 总结
该文件采用了**面向对象 (OOP)** 的设计思想，利用 Python 现代特性 (`dataclasses`) 极大地简化了数据结构的定义。**继承**机制确保了代码复用（所有物体都有坐标和速度），而**属性装饰器**则巧妙地解决了中心坐标系与图形库常用的左上角坐标系之间的转换问题。
