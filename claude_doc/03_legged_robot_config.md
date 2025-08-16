# LeggedRobotCfg 配置系统详细分析

## 1. 文件概述

**文件路径**: `legged_gym/envs/base/legged_robot_config.py`

**作用**: 定义了整个强化学习系统的配置框架，采用嵌套类结构管理所有训练和环境参数。这是一个高度模块化的配置系统，支持继承和覆盖。

## 2. 配置架构

```
配置类层次结构
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

LeggedRobotCfg (基础配置类)
    │
    ├─ env          # 环境基础配置
    ├─ terrain      # 地形配置
    ├─ commands     # 命令配置
    ├─ init_state   # 初始状态
    ├─ control      # 控制参数
    ├─ asset        # 资源配置
    ├─ domain_rand  # 域随机化
    ├─ rewards      # 奖励配置
    ├─ normalization # 归一化配置
    ├─ noise        # 噪声配置
    ├─ viewer       # 可视化配置
    └─ sim          # 仿真参数

LeggedRobotCfgPPO (PPO算法配置)
    │
    ├─ seed         # 随机种子
    ├─ runner       # 训练运行器配置
    ├─ algorithm    # PPO算法参数
    └─ policy       # 策略网络配置
```

## 3. 核心配置类详解

### 3.1 主配置类 LeggedRobotCfg

```python
class LeggedRobotCfg:
    """腿式机器人环境的主配置类"""
    
    class env:
        """环境基础配置"""
        num_envs = 4096              # 并行环境数量
        num_observations = 45         # 观测维度
        num_privileged_obs = None    # 特权观测维度
        num_actions = 12             # 动作维度
        episode_length_s = 20        # 回合时长(秒)
```

### 3.2 环境配置 (env)

```python
class env:
    """环境核心参数"""
    
    # 基础维度
    num_envs = 4096                  # 并行环境数(影响训练速度)
    num_observations = 45            # 观测空间维度
    num_privileged_obs = None        # 特权观测(用于非对称训练)
    num_actions = 12                 # 动作空间维度
    
    # 时间参数
    episode_length_s = 20            # 回合最大时长(秒)
    
    # 环境设置
    env_spacing = 3.0                # 环境间距(米)
    send_timeouts = True             # 是否发送超时信号
    
    # 课程学习
    curriculum = False               # 是否启用课程学习
```

### 3.3 地形配置 (terrain)

```python
class terrain:
    """地形生成配置"""
    
    # 地形类型
    terrain_type = 'plane'           # 'plane', 'rough', 'trimesh'
    
    # 地形网格
    horizontal_scale = 0.1           # 水平分辨率(米/像素)
    vertical_scale = 0.005           # 垂直分辨率(米/强度)
    border_size = 25                 # 边界大小
    
    # 课程参数
    curriculum = True                # 地形课程学习
    num_rows = 10                    # 地形行数
    num_cols = 20                    # 地形列数
    
    # 地形特征
    terrain_proportions = [0.1, 0.1, 0.35, 0.25, 0.2]
    # [平滑斜坡, 粗糙斜坡, 楼梯上, 楼梯下, 离散障碍]
    
    # 地形难度范围
    slope_range = [0.0, 0.4]         # 斜坡角度范围(弧度)
    stair_width_range = [0.22, 0.30] # 楼梯宽度范围(米)
    stair_height_range = [0.0, 0.15] # 楼梯高度范围(米)
```

**地形生成示意图**:

```
地形布局 (10行 x 20列)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

难度递增 →
┌─────┬─────┬─────┬─────┬─────┬─────┐
│平地 │小坡 │楼梯 │粗糙 │障碍 │混合 │ ← 第1行(最简单)
├─────┼─────┼─────┼─────┼─────┼─────┤
│平地 │中坡 │楼梯 │粗糙 │障碍 │混合 │ ← 第2行
├─────┼─────┼─────┼─────┼─────┼─────┤
│ ... │ ... │ ... │ ... │ ... │ ... │
├─────┼─────┼─────┼─────┼─────┼─────┤
│陡坡 │陡坡 │高梯 │极糙 │密障 │混合 │ ← 第10行(最困难)
└─────┴─────┴─────┴─────┴─────┴─────┘
      ↑
   地形类型变化
```

### 3.4 命令配置 (commands)

```python
class commands:
    """速度命令配置"""
    
    # 命令维度
    num_commands = 3                 # [vx, vy, wz]
    
    # 重采样设置
    resampling_time = 10.0           # 命令重采样间隔(秒)
    
    # 命令范围
    class ranges:
        lin_vel_x = [-1.0, 1.0]      # 前进速度范围(m/s)
        lin_vel_y = [-0.5, 0.5]      # 侧向速度范围(m/s)
        ang_vel_yaw = [-1.0, 1.0]    # 转向速度范围(rad/s)
        heading = [-3.14, 3.14]      # 朝向范围(rad)
    
    # 课程学习
    heading_command = False          # 使用朝向命令
    curriculum = False               # 命令课程学习
    max_curriculum = 1.0             # 最大课程难度
    
    # 速度采样分布
    num_bins_lin_vel = 21            # 线速度离散化数量
    num_bins_ang_vel = 21            # 角速度离散化数量
```

### 3.5 控制配置 (control)

```python
class control:
    """控制器配置"""
    
    # 控制类型
    control_type = 'P'               # 'P', 'V', 'T'
    
    # PD控制器参数
    stiffness = {                    # 关节刚度 (N*m/rad)
        'hip_yaw': 50,
        'hip_roll': 50,
        'hip_pitch': 80,
        'knee': 80,
        'ankle_pitch': 40,
        'ankle_roll': 40,
    }
    
    damping = {                      # 关节阻尼 (N*m*s/rad)
        'hip_yaw': 1.0,
        'hip_roll': 1.0,
        'hip_pitch': 2.0,
        'knee': 2.0,
        'ankle_pitch': 1.0,
        'ankle_roll': 1.0,
    }
    
    # 动作缩放
    action_scale = 0.5               # 动作缩放因子
    
    # 控制频率
    decimation = 4                   # 控制降频比
```

**控制模式对比**:

```
控制模式说明
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

P控制 (位置控制):
    action → target_pos → PD控制器 → torque
    τ = Kp*(θ_target - θ) - Kd*θ̇

V控制 (速度控制):
    action → target_vel → P控制器 → torque
    τ = Kp*(θ̇_target - θ̇)

T控制 (力矩控制):
    action → torque
    τ = action * action_scale
```

### 3.6 奖励配置 (rewards)

```python
class rewards:
    """奖励函数配置"""
    
    # 奖励类型开关
    only_positive_rewards = False    # 只使用正奖励
    
    # 奖励缩放因子 (权重)
    class scales:
        # 主要任务奖励
        lin_vel_xy = 1.0             # 跟踪线速度
        ang_vel_z = 0.5              # 跟踪角速度
        
        # 步态奖励
        feet_air_time = 0.2          # 脚部滞空时间
        feet_contact = 0.1           # 接触模式
        
        # 正则化惩罚
        orientation = -1.0           # 姿态偏离
        dof_vel = -0.01              # 关节速度
        dof_acc = -2.5e-7            # 关节加速度
        torques = -0.0001            # 力矩大小
        action_rate = -0.01          # 动作变化率
        
        # 碰撞惩罚
        collision = -1.0             # 碰撞
        termination = -10.0          # 提前终止
        
    # 奖励参数
    tracking_sigma = 0.25            # 跟踪奖励的标准差
    soft_dof_pos_limit = 0.9         # 软关节限位
    soft_dof_vel_limit = 0.9         # 软速度限位
    soft_torque_limit = 0.9          # 软力矩限位
    max_contact_force = 100.0        # 最大接触力
```

**奖励函数设计原则**:

```
奖励组成
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

总奖励 = Σ(奖励项 × 权重)

┌──────────────────────────────────┐
│        任务奖励 (正向)            │
├──────────────────────────────────┤
│ • 速度跟踪: exp(-|v_cmd - v|²)   │
│ • 步态质量: 接触时序、滞空时间    │
│ • 稳定性: 保持直立、平稳         │
└──────────────────────────────────┘
           +
┌──────────────────────────────────┐
│      正则化惩罚 (负向)            │
├──────────────────────────────────┤
│ • 能耗: 力矩、功率               │
│ • 平滑性: 加速度、jerk           │
│ • 安全: 碰撞、关节限位           │
└──────────────────────────────────┘
```

### 3.7 域随机化 (domain_rand)

```python
class domain_rand:
    """域随机化配置"""
    
    # 随机化开关
    randomize_friction = True        # 摩擦系数
    randomize_base_mass = True       # 基座质量
    randomize_gains = True           # PD增益
    
    # 摩擦系数范围
    friction_range = [0.5, 1.25]     # 摩擦系数范围
    
    # 质量扰动
    added_mass_range = [-1.0, 1.0]   # 附加质量范围(kg)
    
    # PD增益扰动
    stiffness_multiplier_range = [0.9, 1.1]  # 刚度倍数
    damping_multiplier_range = [0.9, 1.1]    # 阻尼倍数
    
    # 外部扰动
    push_robots = True               # 随机推动机器人
    push_interval_s = 15             # 推动间隔(秒)
    max_push_vel_xy = 1.0            # 最大推动速度(m/s)
```

### 3.8 噪声配置 (noise)

```python
class noise:
    """观测噪声配置"""
    
    add_noise = True                 # 是否添加噪声
    
    # 噪声水平
    class noise_scales:
        dof_pos = 0.01               # 关节位置噪声
        dof_vel = 1.5                # 关节速度噪声
        lin_vel = 0.1                # 线速度噪声
        ang_vel = 0.2                # 角速度噪声
        gravity = 0.05               # 重力方向噪声
        height = 0.10                # 高度测量噪声
```

## 4. PPO算法配置 (LeggedRobotCfgPPO)

### 4.1 算法参数

```python
class algorithm:
    """PPO算法参数"""
    
    # 损失函数
    value_loss_coef = 1.0            # 价值损失系数
    use_clipped_value_loss = True    # 使用裁剪价值损失
    
    # PPO裁剪
    clip_param = 0.2                 # PPO裁剪参数
    
    # 熵正则化
    entropy_coef = 0.01              # 熵系数
    
    # 优化器
    learning_rate = 1e-3             # 学习率
    schedule = 'adaptive'            # 学习率调度
    
    # GAE参数
    gamma = 0.99                     # 折扣因子
    lam = 0.95                       # GAE-λ参数
    
    # 训练参数
    num_epochs = 5                   # PPO更新轮数
    num_mini_batches = 4             # 小批量数量
    desired_kl = 0.01                # 目标KL散度
```

### 4.2 策略网络配置

```python
class policy:
    """策略网络架构"""
    
    # 网络类型
    class_name = 'ActorCritic'       # 网络类名
    
    # 初始化
    init_noise_std = 1.0             # 初始动作噪声
    
    # 网络架构
    actor_hidden_dims = [256, 256, 128]   # Actor隐藏层
    critic_hidden_dims = [256, 256, 128]  # Critic隐藏层
    
    # 激活函数
    activation = 'elu'               # 'elu', 'relu', 'tanh'
```

### 4.3 训练运行器配置

```python
class runner:
    """训练运行器配置"""
    
    # 算法选择
    algorithm_class_name = 'PPO'     # 算法类名
    
    # 数据收集
    num_steps_per_env = 24           # 每环境收集步数
    
    # 训练参数
    max_iterations = 10000            # 最大迭代次数
    
    # 保存和日志
    save_interval = 50                # 模型保存间隔
    experiment_name = 'legged_robot'  # 实验名称
    run_name = ''                     # 运行名称
    
    # 设备
    device = 'cuda:0'                 # 训练设备
    
    # 恢复训练
    resume = False                    # 是否恢复训练
    load_run = -1                     # 加载的运行ID
    checkpoint = -1                   # checkpoint编号
```

## 5. 仿真参数配置 (sim)

```python
class sim:
    """物理仿真参数"""
    
    # 时间步
    dt = 0.005                       # 仿真时间步(秒)
    substeps = 1                     # 子步数
    
    # 物理引擎
    gravity = [0.0, 0.0, -9.81]      # 重力加速度
    
    # PhysX参数
    class physx:
        use_gpu = True               # 使用GPU加速
        solver_type = 1              # 求解器类型
        num_position_iterations = 4  # 位置迭代次数
        num_velocity_iterations = 1  # 速度迭代次数
        
        # 接触参数
        contact_offset = 0.01        # 接触偏移
        rest_offset = 0.0            # 静止偏移
        bounce_threshold_velocity = 0.2  # 弹跳阈值
        
        # 摩擦模型
        friction_offset_threshold = 0.01
        friction_correlation_distance = 0.025
```

## 6. 配置继承和覆盖

### 6.1 继承示例 (G1配置)

```python
class G1RoughCfg(LeggedRobotCfg):
    """G1机器人专用配置"""
    
    class env(LeggedRobotCfg.env):
        # 覆盖基类参数
        num_observations = 45
        num_actions = 12
        
    class rewards(LeggedRobotCfg.rewards):
        class scales(LeggedRobotCfg.rewards.scales):
            # 调整G1专用奖励权重
            lin_vel_xy = 2.0         # 增加速度跟踪权重
            feet_contact = 0.5       # 添加接触奖励
            
    class control(LeggedRobotCfg.control):
        # G1专用控制参数
        stiffness = {'joint': 50.0}
        damping = {'joint': 1.0}
```

### 6.2 配置优先级

```
配置优先级 (从高到低)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. 命令行参数 (最高优先级)
   python train.py --num_envs=2048
   
2. 机器人专用配置
   class G1RoughCfg(LeggedRobotCfg)
   
3. 基类默认配置
   class LeggedRobotCfg
```

## 7. 配置使用示例

### 7.1 访问配置

```python
# 在环境中访问配置
class LeggedRobot(BaseTask):
    def __init__(self, cfg, ...):
        self.cfg = cfg
        
        # 访问配置参数
        self.num_envs = self.cfg.env.num_envs
        self.max_episode_length = int(
            self.cfg.env.episode_length_s / self.cfg.sim.dt
        )
        
        # 使用奖励权重
        self.reward_scales = self.cfg.rewards.scales
```

### 7.2 动态修改配置

```python
# 在训练脚本中修改配置
def update_cfg_from_args(cfg, args):
    if args.num_envs:
        cfg.env.num_envs = args.num_envs
    
    if args.headless:
        cfg.viewer.enable = False
    
    return cfg
```

## 8. 配置最佳实践

### 8.1 性能调优

```python
# 大规模训练配置
cfg.env.num_envs = 4096              # 最大化并行
cfg.sim.physx.use_gpu = True         # GPU加速
cfg.viewer.enable = False            # 关闭渲染
```

### 8.2 稳定性调优

```python
# 提高训练稳定性
cfg.rewards.scales.action_rate = -0.1  # 增加平滑惩罚
cfg.control.action_scale = 0.3         # 减小动作幅度
cfg.algorithm.clip_param = 0.1         # 减小PPO裁剪
```

### 8.3 泛化性调优

```python
# 提高泛化能力
cfg.domain_rand.randomize_friction = True
cfg.domain_rand.push_robots = True
cfg.noise.add_noise = True
cfg.terrain.curriculum = True
```

## 9. 总结

配置系统是整个项目的控制中心，它：

1. **高度模块化** - 通过嵌套类组织配置
2. **支持继承** - 方便创建机器人专用配置
3. **类型安全** - 使用Python类提供IDE支持
4. **易于扩展** - 添加新参数只需修改类定义
5. **分层管理** - 清晰的配置优先级

这种配置设计使得实验管理变得非常方便，可以快速调整参数进行对比实验。