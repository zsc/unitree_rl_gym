# Deploy_real.py 实物部署脚本详细分析

## 1. 文件概述

**文件路径**: `deploy/deploy_real/deploy_real.py`

**作用**: 这是将训练好的强化学习策略部署到真实Unitree机器人的核心脚本。它负责：
- 加载训练好的神经网络模型
- 与真实机器人建立通信
- 实时运行控制循环
- 处理传感器数据和发送控制命令

## 2. 系统架构

```
实物部署系统架构
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    ┌─────────────────┐
    │  神经网络策略    │ (TorchScript模型)
    └────────┬────────┘
             │ 推理
    ┌────────▼────────┐
    │   Controller    │ (控制器类)
    │  ├─ 观测构建    │
    │  ├─ 策略推理    │
    │  └─ PD控制     │
    └────────┬────────┘
             │ 控制命令
    ┌────────▼────────┐
    │  Unitree SDK2   │ (通信接口)
    │  ├─ DDS通信     │
    │  └─ 低层协议    │
    └────────┬────────┘
             │ UDP/以太网
    ┌────────▼────────┐
    │   真实机器人     │
    │  ├─ 电机控制    │
    │  └─ 传感器     │
    └─────────────────┘
```

## 3. 核心类和方法

### 3.1 Controller类

```python
class Controller:
    """实物机器人控制器
    
    负责:
    - 加载和运行策略网络
    - 构建观测向量
    - 计算控制命令
    - 与机器人通信
    """
    
    def __init__(self, config_file, net_interface):
        # 加载配置
        self.config = Config(config_file)
        
        # 加载策略网络
        self.policy = torch.jit.load(self.config.policy_path)
        
        # 初始化通信
        self._init_communication(net_interface)
        
        # 初始化状态缓冲区
        self._init_buffers()
```

### 3.2 通信初始化

```python
def _init_communication(self, net_interface):
    """初始化与机器人的通信
    
    使用Unitree SDK2的DDS通信机制
    """
    # 初始化DDS节点
    self.node = dds.Node()
    
    # 创建发布器 (发送控制命令)
    self.cmd_publisher = ChannelPublisher(
        "rt/lowcmd",           # 低层命令通道
        LowCmd                 # 命令消息类型
    )
    
    # 创建订阅器 (接收机器人状态)
    self.state_subscriber = ChannelSubscriber(
        "rt/lowstate",         # 低层状态通道
        LowState               # 状态消息类型
    )
    
    # 等待连接建立
    self.wait_for_low_state()
```

**通信流程图**:

```
DDS通信架构
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

控制电脑                     机器人
    │                          │
    ├─ Publisher ──────────>   ├─ Subscriber
    │  (lowcmd)                │  (接收命令)
    │                          │
    ├─ Subscriber <──────────  ├─ Publisher
    │  (lowstate)              │  (发送状态)
    │                          │
    
通信频率: 500Hz (2ms周期)
网络要求: 低延迟以太网连接
```

### 3.3 主控制循环

```python
def run(self):
    """主控制循环
    
    实时运行，频率通常为50-100Hz
    """
    # 1. 初始化阶段
    self.zero_torque_state()      # 零力矩模式
    self.stand_up()               # 站立准备
    
    # 2. 主循环
    while not self.stop_flag:
        loop_start = time.time()
        
        # 获取机器人状态
        low_state = self.get_low_state()
        
        # 构建观测向量
        obs = self.get_observations(low_state)
        
        # 策略推理
        with torch.no_grad():
            actions = self.policy(obs)
        
        # 计算控制命令
        cmd = self.compute_control(actions, low_state)
        
        # 发送命令
        self.send_cmd(cmd)
        
        # 控制循环频率
        self.wait_for_cycle(loop_start)
```

### 3.4 观测向量构建

```python
def get_observations(self, low_state):
    """从机器人状态构建观测向量
    
    参数:
        low_state: 机器人低层状态
        
    返回:
        obs: 神经网络输入向量 [1, num_obs]
    """
    obs = torch.zeros(1, self.config.num_obs)
    
    # 1. 命令 (3维)
    obs[0, 0:3] = self.get_commands()
    
    # 2. 重力投影 (3维)
    obs[0, 3:6] = self.get_projected_gravity(low_state.imu)
    
    # 3. 关节位置 (12维)
    obs[0, 6:18] = self.get_dof_pos(low_state) - self.config.default_dof_pos
    
    # 4. 关节速度 (12维)
    obs[0, 18:30] = self.get_dof_vel(low_state)
    
    # 5. 上一步动作 (12维)
    obs[0, 30:42] = self.last_actions
    
    return obs
```

**观测向量映射**:

```
观测向量构建 (G1为例)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

仿真环境观测              →    实物机器人观测
─────────────────────────────────────────────
commands (仿真命令)       →    遥控器输入
projected_gravity (仿真)  →    IMU重力投影
dof_pos (仿真关节)       →    电机编码器位置
dof_vel (仿真速度)       →    电机编码器速度
previous_actions (历史)   →    缓存的上一步动作
```

### 3.5 控制命令计算

```python
def compute_control(self, actions, low_state):
    """计算电机控制命令
    
    实现PD控制器:
    τ = Kp * (θ_target - θ) + Kd * (ω_target - ω)
    """
    cmd = LowCmd()
    
    # 动作缩放和偏置
    target_pos = self.config.default_dof_pos + actions * self.config.action_scale
    
    for i in range(12):  # 12个关节
        # PD控制
        cmd.motor_cmd[i].q = target_pos[i]      # 目标位置
        cmd.motor_cmd[i].dq = 0.0               # 目标速度
        cmd.motor_cmd[i].kp = self.config.kp[i] # P增益
        cmd.motor_cmd[i].kd = self.config.kd[i] # D增益
        cmd.motor_cmd[i].tau = 0.0              # 前馈力矩
    
    return cmd
```

### 3.6 安全机制

```python
def safety_check(self, cmd, state):
    """安全检查和限制
    
    防止危险动作损坏机器人
    """
    # 1. 关节限位检查
    for i in range(12):
        cmd.motor_cmd[i].q = np.clip(
            cmd.motor_cmd[i].q,
            self.config.dof_pos_limits[i, 0],
            self.config.dof_pos_limits[i, 1]
        )
    
    # 2. 力矩限制
    for i in range(12):
        tau = self.compute_torque(cmd.motor_cmd[i], state.motor_state[i])
        if abs(tau) > self.config.torque_limits[i]:
            # 降低增益避免过大力矩
            cmd.motor_cmd[i].kp *= 0.5
            cmd.motor_cmd[i].kd *= 0.5
    
    # 3. 紧急停止
    if self.detect_fall(state):
        self.emergency_stop()
    
    return cmd
```

## 4. 配置系统

### 4.1 配置文件结构 (YAML)

```yaml
# g1.yaml 配置示例
robot_name: "g1"
policy_path: "../../pre_train/g1/motion.pt"

# 观测维度
num_obs: 45
num_actions: 12

# 控制参数
control_dt: 0.02  # 50Hz
action_scale: 0.5

# PD增益
kp: [50, 50, 80, 80, 40, 40,  # 左腿
     50, 50, 80, 80, 40, 40]  # 右腿
     
kd: [1.0, 1.0, 2.0, 2.0, 1.0, 1.0,  # 左腿
     1.0, 1.0, 2.0, 2.0, 1.0, 1.0]  # 右腿

# 默认关节位置
default_dof_pos: [0.0, 0.0, -0.5, 1.0, -0.5, 0.0,  # 左腿
                  0.0, 0.0, -0.5, 1.0, -0.5, 0.0]  # 右腿

# 关节限位
dof_pos_limits:
  - [-0.8, 0.8]   # hip_yaw
  - [-0.4, 0.4]   # hip_roll
  - [-1.5, 0.5]   # hip_pitch
  - [0.0, 2.0]    # knee
  - [-0.8, 0.8]   # ankle_pitch
  - [-0.4, 0.4]   # ankle_roll
```

### 4.2 Config类

```python
class Config:
    """配置加载和管理类"""
    
    def __init__(self, config_file):
        with open(config_file, 'r') as f:
            cfg = yaml.safe_load(f)
        
        # 解析配置
        self.robot_name = cfg['robot_name']
        self.policy_path = cfg['policy_path']
        self.num_obs = cfg['num_obs']
        self.num_actions = cfg['num_actions']
        
        # 控制参数
        self.control_dt = cfg['control_dt']
        self.action_scale = cfg['action_scale']
        
        # PD增益
        self.kp = np.array(cfg['kp'])
        self.kd = np.array(cfg['kd'])
        
        # 关节配置
        self.default_dof_pos = torch.tensor(cfg['default_dof_pos'])
        self.dof_pos_limits = np.array(cfg['dof_pos_limits'])
```

## 5. 遥控器集成

### 5.1 RemoteController类

```python
class RemoteController:
    """遥控器输入处理"""
    
    def __init__(self):
        self.joystick = self._init_joystick()
        self.deadzone = 0.1
        
    def get_commands(self):
        """获取速度命令
        
        返回: [vx, vy, wz]
        """
        # 读取摇杆输入
        left_x = self.joystick.get_axis(0)   # 侧向
        left_y = self.joystick.get_axis(1)   # 前进
        right_x = self.joystick.get_axis(3)  # 转向
        
        # 死区处理
        left_x = 0 if abs(left_x) < self.deadzone else left_x
        left_y = 0 if abs(left_y) < self.deadzone else left_y
        right_x = 0 if abs(right_x) < self.deadzone else right_x
        
        # 映射到速度命令
        vx = -left_y * self.max_lin_vel  # 前进速度
        vy = -left_x * self.max_lin_vel  # 侧向速度
        wz = -right_x * self.max_ang_vel # 转向速度
        
        return torch.tensor([vx, vy, wz])
```

**遥控器映射**:

```
遥控器按键映射
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

左摇杆:
  ↑ 前进 (+vx)
  ↓ 后退 (-vx)
  ← 左移 (+vy)
  → 右移 (-vy)

右摇杆:
  ← 左转 (+wz)
  → 右转 (-wz)

按键:
  A: 站立/蹲下切换
  B: 紧急停止
  X: 开始/停止策略
  Y: 切换步态模式
```

## 6. 部署流程

### 6.1 启动流程

```
部署启动流程
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. 硬件准备
   ├─ 机器人进入调试模式
   ├─ 连接以太网线
   └─ 打开电源
   
2. 网络配置
   ├─ 设置静态IP (192.168.123.x)
   └─ 测试连接 (ping机器人)
   
3. 启动控制
   python deploy_real.py eth0 g1.yaml
   
4. 初始化序列
   ├─ 加载策略网络
   ├─ 建立DDS通信
   ├─ 等待机器人状态
   ├─ 零力矩准备
   └─ 站立姿态
   
5. 进入控制循环
   └─ 50Hz实时控制
```

### 6.2 命令行使用

```bash
# 基础部署命令
python deploy/deploy_real/deploy_real.py {网卡} {配置文件}

# 示例：部署G1
python deploy/deploy_real/deploy_real.py enp3s0 g1.yaml

# 示例：部署H1
python deploy/deploy_real/deploy_real.py eth0 h1.yaml

# 调试模式
python deploy/deploy_real/deploy_real.py eth0 g1.yaml --debug
```

## 7. 性能优化

### 7.1 实时性保证

```python
class RTScheduler:
    """实时调度器"""
    
    def __init__(self, frequency=50):
        self.period = 1.0 / frequency
        self.set_rt_priority()
        
    def set_rt_priority(self):
        """设置实时优先级"""
        # Linux实时调度
        os.sched_setscheduler(
            0,
            os.SCHED_FIFO,
            os.sched_param(90)
        )
        
    def wait_for_next_cycle(self, start_time):
        """精确周期控制"""
        elapsed = time.time() - start_time
        sleep_time = self.period - elapsed
        
        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            print(f"Warning: cycle overrun {-sleep_time:.3f}s")
```

### 7.2 延迟优化

```python
def optimize_latency(self):
    """优化控制延迟"""
    
    # 1. 禁用Python GC
    import gc
    gc.disable()
    
    # 2. CPU亲和性
    os.sched_setaffinity(0, {0})  # 绑定到CPU0
    
    # 3. 预分配内存
    self.preallocate_buffers()
    
    # 4. JIT预热
    self.warmup_policy()
```

## 8. 故障诊断

### 8.1 常见问题

```python
class Diagnostics:
    """故障诊断工具"""
    
    def check_communication(self):
        """检查通信状态"""
        if not self.state_subscriber.has_data():
            print("Error: No data from robot")
            print("Check: 1. Network connection")
            print("      2. Robot power on")
            print("      3. Debug mode enabled")
            return False
        return True
    
    def check_policy(self):
        """检查策略网络"""
        try:
            dummy_obs = torch.zeros(1, self.num_obs)
            output = self.policy(dummy_obs)
            assert output.shape == (1, self.num_actions)
            return True
        except:
            print("Error: Policy network incompatible")
            return False
    
    def monitor_performance(self):
        """性能监控"""
        print(f"Control frequency: {self.actual_freq:.1f} Hz")
        print(f"Policy inference: {self.inference_time:.2f} ms")
        print(f"Communication delay: {self.comm_delay:.2f} ms")
```

### 8.2 调试输出

```
部署调试信息
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[INFO] Loading policy from: ../../pre_train/g1/motion.pt
[INFO] Policy loaded successfully
[INFO] Initializing communication...
[INFO] Waiting for robot state...
[INFO] Robot connected! Model: G1
[INFO] Entering zero torque mode...
[INFO] Standing up...
[INFO] Control loop started at 50.0 Hz

[STATUS] Cycle: 1000
├─ Frequency: 49.8 Hz
├─ Commands: [0.5, 0.0, 0.0]
├─ Base height: 0.52 m
├─ Base pitch: 0.02 rad
└─ Power: 120 W
```

## 9. 安全措施

### 9.1 紧急停止

```python
def emergency_stop(self):
    """紧急停止程序"""
    
    print("EMERGENCY STOP TRIGGERED!")
    
    # 1. 立即停止所有电机
    cmd = LowCmd()
    for i in range(12):
        cmd.motor_cmd[i].kp = 0
        cmd.motor_cmd[i].kd = 10  # 仅阻尼
        cmd.motor_cmd[i].tau = 0
    
    # 2. 发送停止命令
    for _ in range(100):  # 确保命令到达
        self.cmd_publisher.write(cmd)
        time.sleep(0.001)
    
    # 3. 退出程序
    sys.exit(1)
```

### 9.2 碰撞检测

```python
def detect_collision(self, state):
    """碰撞检测"""
    
    # 检测异常接触力
    for i in range(4):  # 4条腿
        contact_force = state.foot_force[i]
        if contact_force > self.max_contact_force:
            return True
    
    # 检测异常姿态
    pitch = state.imu.rpy[1]
    roll = state.imu.rpy[0]
    if abs(pitch) > 0.5 or abs(roll) > 0.5:
        return True
    
    return False
```

## 10. 总结

实物部署脚本是仿真到现实转换的关键组件，它：

1. **实现了完整的部署流程** - 从模型加载到实时控制
2. **提供了可靠的通信机制** - 基于DDS的低延迟通信
3. **包含了安全保护** - 多层次的安全检查和限制
4. **支持实时控制** - 50-100Hz的控制频率
5. **易于调试和监控** - 完善的诊断和日志系统

这个脚本展示了如何将深度强化学习策略成功部署到真实机器人系统中，处理了实时性、安全性和可靠性等关键挑战。