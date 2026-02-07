这是一个为强化学习（RL）实验高度优化的《简易飞机大战》核心仿真框架设计文档。该文档描述了项目的“阶段一”形态，即支持人类玩家操作，但底层完全遵循“无头模式（Headless Mode）”标准，确保未来能够无缝接入 RL 训练。

✈️ PlaneWar-RL-Core: 简易空战仿真框架设计文档
版本：v1.0 (Phase 1: Human Playable / Headless Ready) 目标：构建一个逻辑与表现完全解耦的仿真核心，既支持 Pygame 可视化调试，也支持高帧率后台 RL 训练。

1. 架构总览 (System Architecture)
系统遵循 ECI (Entity-Core-Interface) 分层架构设计。核心原则是数据驱动与确定性计算。

1.1 核心分层
Layer 1: 数据层 (Data Layer)

仅包含纯数据结构（Data Structures）。

严禁包含任何渲染对象（Sprite/Surface）或音频对象。

Layer 2: 逻辑核心层 (Simulation Core)

负责处理物理移动、碰撞检测、状态更新。

特性：不依赖 GPU，不依赖 Pygame，只依赖 CPU 数学计算。

Layer 3: 表现与控制层 (Presentation & Control Layer)

负责读取数据层并渲染画面（Human Mode）。

负责采集键盘输入并转换为标准动作指令（Action Code）。

1.2 数据流向
代码段
graph TD
    Input[人类输入/键盘] --> |映射| Action[动作指令 (Int)]
    Action --> Engine[逻辑引擎 (Core)]
    Engine --> |修改| Entities[实体数据池]
    Engine --> |计算| Physics[物理系统]
    Entities --> |只读快照| Renderer[渲染器 (View)]
    Renderer --> Screen[屏幕显示]
📊 Diagram
</> Code
2. 工程目录结构 (Directory Structure)
Plaintext
plane_war_rl/
├── config/
│   └── game_config.yaml       # 全局参数（速度、CD、判定框大小）
├── src/
│   ├── core/                  # 【核心仿真层】
│   │   ├── __init__.py
│   │   ├── entities.py        # 纯数据类定义 (Player, Enemy, Bullet)
│   │   ├── physics.py         # 纯函数物理计算 (AABB碰撞, 边界检查)
│   │   └── engine.py          # 游戏主循环逻辑 (God Class)
│   ├── human/                 # 【人类交互层】
│   │   ├── controller.py      # 键盘事件 -> 动作ID 转换器
│   │   └── renderer.py        # Pygame 绘图实现
│   └── utils/
│       └── math_ops.py        # 向量计算辅助工具
├── main_human.py              # 人类游玩入口脚本
└── requirements.txt           # 依赖库 (numpy, pygame, pyyaml)
3. 详细模块设计 (Detailed Design)
3.1 实体系统 (src/core/entities.py)
使用 Python dataclass 定义所有游戏对象。所有坐标系使用笛卡尔坐标（浮点数），左上角为 (0,0)。

GameConfig: 单例类，加载 yaml 配置，存储如 PLAYER_SPEED, BULLET_SPEED 等常量。

BaseEntity:

uid: int (实体唯一标识符)

x, y: float (精确坐标)

width, height: float (碰撞箱尺寸)

vx, vy: float (速度向量)

alive: bool (存活标记)

Player(BaseEntity):

shoot_timer: int (射击冷却计数器)

hp: int (生命值)

Bullet(BaseEntity):

owner_type: Enum (PLAYER / ENEMY)

damage: int (伤害值)

3.2 逻辑引擎 (src/core/engine.py)
类名: PlaneWarEngine 这是系统的心脏，未来被 RL 环境（Gymnasium）直接包裹。

接口设计:

__init__(config): 初始化引擎，预分配对象池。

reset(seed=None): 重置所有状态，支持随机种子以保证复现性。

step(action: int) -> dict: 推进一帧游戏。

Action Space (Discrete): 0:Idle, 1:Up, 2:Down, 3:Left, 4:Right, 5:Shoot。

Returns: 返回包含 score, is_game_over, events (击杀事件列表) 的字典。

get_state(): 返回当前帧所有实体的只读列表（供渲染器使用）。

内部逻辑流:

解析 action，更新玩家 vx, vy 或触发射击。

调用 physics.update_positions(entities)。

调用 physics.check_boundaries(entities) 清理越界物体。

调用 physics.resolve_collisions(entities) 处理击中/相撞逻辑，并更新 alive 状态。

调用 spawner_logic() 根据规则生成新敌人。

清理 alive=False 的实体。

3.3 物理系统 (src/core/physics.py)
设计模式: 纯函数集合 (Stateless Functions)，无状态。

check_aabb_collision(entity_a, entity_b) -> bool:

执行轴对齐包围盒（Axis-Aligned Bounding Box）检测。

update_positions(entity_list, dt=1.0):

x += vx * dt

y += vy * dt

resolve_collisions(manager):

双层循环检测：Bullets vs Enemies, Player vs Enemies, Player vs Bullets。

优化：在实体数量较少（<100）时使用暴力遍历；设计预留空间索引（Grid Partition）接口以便未来优化。

3.4 可视化与控制 (src/human/)
控制器 (controller.py)
职责: 将人类的非确定性输入转化为引擎的确定性输入。

逻辑:

监听 pygame.KEYDOWN / KEYUP。

维护一个按键状态机。

优先级仲裁: 如果同时按下 UP 和 LEFT，根据配置决定是只响应一个（为了适配 Discrete 动作空间）还是映射到特殊的组合动作ID。

渲染器 (renderer.py)
职责: “只读” 引擎状态并绘制。

逻辑:

加载资源（图片/字体）。

draw(state_snapshot):

清空屏幕。

遍历 snapshot 中的实体，根据类型绘制对应的 Sprite。

绘制 UI（分数、HP）。

解耦关键: 渲染器内部不进行任何游戏逻辑计算（如不判断子弹是否飞出屏幕）。

4. 强化学习适配性说明 (RL Compatibility)
本架构为后续接入 Gymnasium 和 Stable-Baselines3 做了如下预设：

接口标准化: Engine.step(action) 的设计完全对应 RL 的 MDP（马尔可夫决策过程）转换。

超快训练速度: 训练时完全剥离 src/human/renderer.py，引擎可在后台以纯数值运算方式运行，预计单核可达 10,000+ FPS。

确定性环境: 通过 reset(seed) 控制随机数生成器，确保同一策略在相同 Seed 下表现完全一致，这对 Debug RL 算法至关重要。

状态观测预留: 虽然目前 get_state() 返回对象列表，但底层数据全是数值，很容易在后续编写一个 Observer 类将其转换为 numpy.array（归一化的特征向量）。

5. 施工步骤 (Implementation Roadmap)
Step 1: 建立 entities.py，定义数据结构。

Step 2: 编写 physics.py，实现基本的移动和 AABB 碰撞检测单元测试。

Step 3: 实现 engine.py 的主循环，打通逻辑层。

Step 4: 编写 renderer.py 和 controller.py，接入 Pygame。

Step 5: 编写 main_human.py，完成人类试玩验证。


$$Observation = [自身位置,我方hp,我方子弹*10,敌人*10,敌方子弹*10，边界信息]
$$
$$敌人 =[位置,速度,hp]$$
$$子弹 = [位置，速度，伤害]$$
$$位置=[x,y]$$
$$速度=[vx,vy]$$
hp,伤害，分数为int，x,y,vx,vy为浮点数。
敌人与子弹位置，设置为与我方的相对位置，dx，dy
敌人与子弹，按照与己方的距离进行排序，从小到大。
obs数据应该归一化。