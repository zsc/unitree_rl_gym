# TaskRegistry 任务注册器详细分析

## 1. 文件概述

**文件路径**: `legged_gym/utils/task_registry.py`

**作用**: TaskRegistry 是整个项目的任务管理中心，负责：
- 注册和管理所有机器人环境
- 统一创建环境和算法实例
- 处理配置的加载和更新
- 管理训练和测试的日志路径

## 2. 核心设计模式

```
任务注册器架构
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

         TaskRegistry (单例模式)
               │
    ┌──────────┼──────────┐
    │          │          │
register()  make_env()  make_alg_runner()
    │          │          │
    ▼          ▼          ▼
任务注册    环境创建    算法创建

注册表结构:
{
    "g1": {
        "task_class": G1Robot,
        "env_cfg": G1RoughCfg(),
        "train_cfg": G1RoughCfgPPO()
    },
    "h1": {
        "task_class": H1Robot,
        "env_cfg": H1RoughCfg(),
        "train_cfg": H1RoughCfgPPO()
    },
    ...
}
```

## 3. 核心类实现

### 3.1 TaskRegistry 类

```python
class TaskRegistry:
    """任务注册器
    
    单例模式实现，管理所有任务的注册和创建
    """
    
    def __init__(self):
        self.task_classes = {}     # 任务类字典
        self.env_cfgs = {}         # 环境配置字典
        self.train_cfgs = {}       # 训练配置字典
    
    def register(self, name, task_class, env_cfg, train_cfg):
        """注册新任务
        
        参数:
            name: 任务名称 (如 "g1", "h1")
            task_class: 环境类 (如 G1Robot)
            env_cfg: 环境配置实例
            train_cfg: 训练配置实例
        """
        self.task_classes[name] = task_class
        self.env_cfgs[name] = env_cfg
        self.train_cfgs[name] = train_cfg
```

### 3.2 环境创建 make_env()

```python
def make_env(self, name, args=None, env_cfg=None):
    """创建环境实例
    
    参数:
        name: 任务名称
        args: 命令行参数
        env_cfg: 自定义配置(可选)
    
    返回:
        env: 环境实例
        env_cfg: 使用的配置
    """
    # 1. 获取注册的配置
    if env_cfg is None:
        env_cfg = self.get_cfg(name)
    
    # 2. 从命令行更新配置
    if args is not None:
        env_cfg = self.update_cfg_from_args(env_cfg, args)
    
    # 3. 解析仿真参数
    sim_params = self.parse_sim_params(args, env_cfg)
    
    # 4. 创建环境实例
    task_class = self.get_task_class(name)
    env = task_class(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=args.physics_engine,
        sim_device=args.sim_device,
        headless=args.headless
    )
    
    return env, env_cfg
```

**环境创建流程图**:

```
make_env() 执行流程
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

make_env(name="g1", args)
    │
    ├─ 1. 查找注册表
    │    registry["g1"] → G1Robot, G1RoughCfg
    │
    ├─ 2. 配置处理
    │    ├─ 加载默认配置
    │    ├─ 应用命令行参数
    │    └─ 验证配置完整性
    │
    ├─ 3. 仿真参数
    │    ├─ 设置物理引擎 (PhysX)
    │    ├─ 配置GPU设备
    │    └─ 设置仿真时间步
    │
    └─ 4. 实例化环境
         new G1Robot(cfg, sim_params, ...)
```

### 3.3 算法创建 make_alg_runner()

```python
def make_alg_runner(self, env, name, args=None, train_cfg=None):
    """创建算法运行器
    
    参数:
        env: 环境实例
        name: 任务名称
        args: 命令行参数
        train_cfg: 训练配置
    
    返回:
        runner: PPO运行器
        train_cfg: 使用的配置
    """
    # 1. 获取训练配置
    if train_cfg is None:
        train_cfg = self.get_train_cfg(name)
    
    # 2. 设置日志路径
    log_dir = self.get_log_dir(name, args)
    
    # 3. 处理模型加载
    resume_path = None
    if args.resume:
        resume_path = self.get_load_path(
            log_dir, 
            args.load_run, 
            args.checkpoint
        )
    
    # 4. 创建PPO运行器
    runner = OnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        log_dir=log_dir,
        device=args.rl_device,
        resume=resume_path
    )
    
    return runner, train_cfg
```

### 3.4 配置更新机制

```python
def update_cfg_from_args(self, env_cfg, args):
    """从命令行参数更新配置
    
    优先级: 命令行 > 配置文件
    """
    # 环境参数
    if hasattr(args, 'num_envs') and args.num_envs:
        env_cfg.env.num_envs = args.num_envs
    
    # 仿真参数
    if hasattr(args, 'headless'):
        env_cfg.viewer.enable = not args.headless
    
    # 随机种子
    if hasattr(args, 'seed'):
        env_cfg.seed = args.seed
    
    # 设备配置
    if hasattr(args, 'sim_device'):
        env_cfg.sim.device = args.sim_device
    
    return env_cfg
```

## 4. 任务注册流程

### 4.1 注册示例

```python
# 在 legged_gym/envs/__init__.py 中

from legged_gym.utils import task_registry
from legged_gym.envs.g1 import G1Robot, G1RoughCfg, G1RoughCfgPPO
from legged_gym.envs.h1 import H1Robot, H1RoughCfg, H1RoughCfgPPO

# 注册G1机器人
task_registry.register(
    name="g1",
    task_class=G1Robot,
    env_cfg=G1RoughCfg(),
    train_cfg=G1RoughCfgPPO()
)

# 注册H1机器人
task_registry.register(
    name="h1", 
    task_class=H1Robot,
    env_cfg=H1RoughCfg(),
    train_cfg=H1RoughCfgPPO()
)
```

### 4.2 注册时机

```
注册时序图
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Python启动
    │
    ├─ import legged_gym
    │    │
    │    └─ legged_gym/__init__.py
    │         │
    │         └─ import legged_gym.envs
    │              │
    │              └─ legged_gym/envs/__init__.py
    │                   │
    │                   ├─ 导入所有环境类
    │                   └─ 调用task_registry.register()
    │
    └─ 注册表就绪，可以使用
```

## 5. 日志管理

### 5.1 日志路径生成

```python
def get_log_dir(self, name, args):
    """生成日志目录路径
    
    目录结构:
    logs/
    └── {task_name}/
        └── {date}_{time}_{run_name}/
            ├── model_*.pt
            └── summaries/
    """
    # 根目录
    log_root = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', name)
    
    # 生成运行名称
    if args.run_name:
        run_name = args.run_name
    else:
        run_name = f"run_{random.randint(0, 999):03d}"
    
    # 时间戳
    timestamp = datetime.now().strftime("%b%d_%H-%M-%S")
    
    # 完整路径
    log_dir = os.path.join(log_root, f"{timestamp}_{run_name}")
    
    # 创建目录
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.join(log_dir, 'summaries'), exist_ok=True)
    
    return log_dir
```

### 5.2 模型加载路径

```python
def get_load_path(self, log_root, load_run=-1, checkpoint=-1):
    """获取模型加载路径
    
    参数:
        log_root: 日志根目录
        load_run: 运行索引 (-1表示最新)
        checkpoint: 检查点索引 (-1表示最新)
    """
    # 获取所有运行
    runs = sorted(os.listdir(log_root))
    
    # 选择运行
    if load_run == -1:
        run_dir = os.path.join(log_root, runs[-1])  # 最新运行
    else:
        run_dir = os.path.join(log_root, runs[load_run])
    
    # 获取所有模型文件
    models = [f for f in os.listdir(run_dir) if f.startswith('model_')]
    models.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
    
    # 选择检查点
    if checkpoint == -1:
        model_path = os.path.join(run_dir, models[-1])  # 最新模型
    else:
        model_path = os.path.join(run_dir, f'model_{checkpoint}.pt')
    
    return model_path
```

## 6. 仿真参数解析

### 6.1 parse_sim_params()

```python
def parse_sim_params(self, args, cfg):
    """解析Isaac Gym仿真参数
    
    配置PhysX物理引擎参数
    """
    sim_params = gymapi.SimParams()
    
    # 基础参数
    sim_params.dt = cfg.sim.dt
    sim_params.substeps = cfg.sim.substeps
    sim_params.up_axis = gymapi.UP_AXIS_Z
    sim_params.gravity = gymapi.Vec3(*cfg.sim.gravity)
    
    # PhysX参数
    sim_params.physx.use_gpu = cfg.sim.use_gpu
    sim_params.physx.solver_type = cfg.sim.physx.solver_type
    sim_params.physx.num_position_iterations = cfg.sim.physx.num_position_iterations
    sim_params.physx.num_velocity_iterations = cfg.sim.physx.num_velocity_iterations
    sim_params.physx.contact_offset = cfg.sim.physx.contact_offset
    sim_params.physx.rest_offset = cfg.sim.physx.rest_offset
    sim_params.physx.bounce_threshold_velocity = cfg.sim.physx.bounce_threshold_velocity
    sim_params.physx.max_depenetration_velocity = cfg.sim.physx.max_depenetration_velocity
    
    # GPU设置
    if args.sim_device.startswith("cuda"):
        device_id = int(args.sim_device.split(":")[1])
        sim_params.use_gpu_pipeline = True
        sim_params.physx.use_gpu = True
    else:
        sim_params.use_gpu_pipeline = False
        sim_params.physx.use_gpu = False
    
    return sim_params
```

## 7. 使用示例

### 7.1 在训练脚本中使用

```python
# train.py
from legged_gym import task_registry

def train(args):
    # 创建环境
    env, env_cfg = task_registry.make_env(
        name=args.task,
        args=args
    )
    
    # 创建算法
    runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args
    )
    
    # 开始训练
    runner.learn(
        num_learning_iterations=train_cfg.runner.max_iterations
    )
```

### 7.2 在测试脚本中使用

```python
# play.py
from legged_gym import task_registry

def play(args):
    # 修改配置用于测试
    env_cfg = task_registry.get_cfg(args.task)
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 100)
    env_cfg.viewer.enable = True
    
    # 创建环境
    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg
    )
    
    # 加载模型
    runner, _ = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args
    )
    
    # 运行策略
    policy = runner.get_inference_policy()
    # ... 推理循环
```

## 8. 扩展任务注册器

### 8.1 添加新机器人

```python
# 1. 创建新机器人环境类
class NewRobot(LeggedRobot):
    def __init__(self, cfg, ...):
        super().__init__(cfg, ...)
        # 自定义初始化

# 2. 创建配置类
class NewRobotCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_observations = 48
        num_actions = 18

class NewRobotCfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        learning_rate = 5e-4

# 3. 注册任务
task_registry.register(
    name="new_robot",
    task_class=NewRobot,
    env_cfg=NewRobotCfg(),
    train_cfg=NewRobotCfgPPO()
)
```

### 8.2 自定义注册器

```python
class CustomTaskRegistry(TaskRegistry):
    """扩展的任务注册器"""
    
    def register_with_variants(self, name, task_class, variants):
        """注册多个变体"""
        for variant_name, (env_cfg, train_cfg) in variants.items():
            full_name = f"{name}_{variant_name}"
            self.register(full_name, task_class, env_cfg, train_cfg)
    
    def get_all_tasks(self):
        """获取所有注册的任务"""
        return list(self.task_classes.keys())
    
    def validate_task(self, name):
        """验证任务是否已注册"""
        if name not in self.task_classes:
            available = ', '.join(self.get_all_tasks())
            raise ValueError(f"Task {name} not found. Available: {available}")
```

## 9. 设计模式分析

### 9.1 单例模式

```python
# 全局单例实例
task_registry = TaskRegistry()

# 确保只有一个注册器实例
def get_task_registry():
    """获取全局任务注册器"""
    global task_registry
    if task_registry is None:
        task_registry = TaskRegistry()
    return task_registry
```

### 9.2 工厂模式

```python
class TaskFactory:
    """任务工厂"""
    
    @staticmethod
    def create_task(task_type, **kwargs):
        """根据类型创建任务"""
        if task_type == "locomotion":
            return create_locomotion_task(**kwargs)
        elif task_type == "manipulation":
            return create_manipulation_task(**kwargs)
        else:
            raise ValueError(f"Unknown task type: {task_type}")
```

### 9.3 注册表模式

```
注册表模式优势
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. 解耦: 任务定义与使用分离
2. 扩展性: 轻松添加新任务
3. 配置管理: 集中管理所有配置
4. 延迟加载: 按需创建实例
5. 统一接口: 一致的创建方式
```

## 10. 最佳实践

### 10.1 任务命名规范

```python
# 良好的命名
"g1"          # 简洁的机器人名称
"g1_rough"    # 机器人+地形类型
"g1_v2"       # 机器人+版本

# 避免的命名
"test"        # 太通用
"my_robot"    # 不描述性
"robot_1"     # 使用数字不清晰
```

### 10.2 配置组织

```python
# 基础配置 + 变体
class G1BaseCfg(LeggedRobotCfg):
    """G1基础配置"""
    pass

class G1FlatCfg(G1BaseCfg):
    """平地配置"""
    class terrain(G1BaseCfg.terrain):
        terrain_type = 'plane'

class G1RoughCfg(G1BaseCfg):
    """复杂地形配置"""
    class terrain(G1BaseCfg.terrain):
        terrain_type = 'trimesh'
        curriculum = True
```

### 10.3 错误处理

```python
def safe_make_env(name, args):
    """安全的环境创建"""
    try:
        env, cfg = task_registry.make_env(name, args)
        return env, cfg
    except KeyError:
        print(f"Error: Task '{name}' not registered")
        print("Available tasks:", task_registry.get_all_tasks())
        raise
    except Exception as e:
        print(f"Error creating environment: {e}")
        raise
```

## 11. 总结

TaskRegistry 是整个项目的核心组件，它：

1. **提供了统一的任务管理** - 所有环境通过注册器创建
2. **实现了配置的集中管理** - 统一处理配置加载和更新
3. **支持灵活的扩展** - 轻松添加新的机器人和任务
4. **管理训练流程** - 处理日志、模型加载等
5. **保证了代码的模块化** - 环境、配置、算法完全解耦

这种设计使得整个系统具有良好的可维护性和可扩展性，是大型强化学习项目的典范设计。