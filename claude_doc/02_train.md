# Train.py 训练脚本详细分析

## 1. 文件概述

**文件路径**: `legged_gym/scripts/train.py`

**作用**: 训练脚本是整个强化学习流程的入口点，负责：
- 解析命令行参数
- 创建训练环境
- 初始化PPO算法
- 执行训练循环
- 保存模型和日志

## 2. 主要流程

```
训练脚本执行流程
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

python train.py --task=g1 --headless
         │
         ▼
    ┌─────────────┐
    │  get_args() │ 解析命令行参数
    └──────┬──────┘
           │
    ┌──────▼──────────────┐
    │ task_registry.make_env│ 创建环境
    │   ├─ 获取任务类      │
    │   ├─ 获取配置        │
    │   └─ 实例化环境      │
    └──────┬──────────────┘
           │
    ┌──────▼───────────────────┐
    │ task_registry.make_alg_runner│ 创建算法
    │   ├─ 初始化PPO           │
    │   ├─ 加载checkpoint      │
    │   └─ 设置日志            │
    └──────┬───────────────────┘
           │
    ┌──────▼──────┐
    │ runner.learn()│ 开始训练
    │   │          │
    │   └─[循环]   │
    │      ├─ 收集经验
    │      ├─ 计算优势
    │      └─ PPO更新
    └─────────────┘
```

## 3. 核心函数分析

### 3.1 主函数 `train()`

```python
def train(task, headless=False, **kwargs):
    """训练主函数
    
    参数:
        task: 任务名称 (g1, h1, h1_2, go2)
        headless: 是否无头模式
        **kwargs: 其他参数
    """
    # 1. 创建环境
    env, env_cfg = task_registry.make_env(
        name=task,
        args=args
    )
    
    # 2. 创建算法运行器
    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=task,
        args=args
    )
    
    # 3. 开始训练
    ppo_runner.learn(
        num_learning_iterations=train_cfg.runner.max_iterations,
        init_at_random_ep_len=True
    )
```

### 3.2 参数解析 `get_args()`

```python
def get_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser()
    
    # 核心参数
    parser.add_argument('--task', required=True,
                       help='任务名称: g1, h1, h1_2, go2')
    parser.add_argument('--headless', action='store_true',
                       help='无头模式运行')
    parser.add_argument('--num_envs', type=int,
                       help='并行环境数量')
    
    # 训练参数
    parser.add_argument('--seed', type=int, default=1,
                       help='随机种子')
    parser.add_argument('--max_iterations', type=int,
                       help='最大训练迭代次数')
    
    # 恢复训练
    parser.add_argument('--resume', action='store_true',
                       help='从checkpoint恢复训练')
    parser.add_argument('--experiment_name', type=str,
                       help='实验名称')
    parser.add_argument('--run_name', type=str,
                       help='运行名称')
    parser.add_argument('--load_run', type=str,
                       help='加载的运行名称')
    parser.add_argument('--checkpoint', type=int,
                       help='checkpoint编号')
    
    # 设备选择
    parser.add_argument('--sim_device', type=str, default='cuda:0',
                       help='仿真设备')
    parser.add_argument('--rl_device', type=str, default='cuda:0',
                       help='强化学习设备')
    
    return parser.parse_args()
```

## 4. 环境创建详解

### 4.1 make_env() 流程

```
环境创建流程
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

task_registry.make_env(name="g1", args=args)
    │
    ├─ 1. 获取任务配置
    │    ├─ task_class = registry["g1"]["task_class"]  # G1Robot
    │    ├─ env_cfg = registry["g1"]["env_cfg"]        # G1RoughCfg
    │    └─ train_cfg = registry["g1"]["train_cfg"]    # G1RoughCfgPPO
    │
    ├─ 2. 更新配置
    │    ├─ env_cfg.env.num_envs = args.num_envs or 4096
    │    ├─ env_cfg.sim.headless = args.headless
    │    └─ env_cfg.seed = args.seed
    │
    ├─ 3. 准备仿真参数
    │    ├─ sim_params = parse_sim_params(args, env_cfg)
    │    ├─ physics_engine = gymapi.SIM_PHYSX
    │    └─ sim_device = args.sim_device
    │
    └─ 4. 创建环境实例
         env = task_class(
             cfg=env_cfg,
             sim_params=sim_params,
             physics_engine=physics_engine,
             sim_device=sim_device,
             headless=args.headless
         )
```

### 4.2 配置更新机制

```python
def update_cfg_from_args(env_cfg, cfg_train, args):
    """从命令行参数更新配置"""
    
    # 环境配置
    if args.num_envs:
        env_cfg.env.num_envs = args.num_envs
    
    # 随机种子
    if args.seed:
        env_cfg.seed = args.seed
        cfg_train.seed = args.seed
    
    # 训练配置
    if args.max_iterations:
        cfg_train.runner.max_iterations = args.max_iterations
    
    # 设备配置
    if args.sim_device:
        env_cfg.sim_device = args.sim_device
    if args.rl_device:
        cfg_train.rl_device = args.rl_device
    
    return env_cfg, cfg_train
```

## 5. 算法初始化

### 5.1 make_alg_runner() 流程

```
算法运行器创建流程
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

task_registry.make_alg_runner(env, name="g1", args)
    │
    ├─ 1. 获取训练配置
    │    train_cfg = registry["g1"]["train_cfg"]
    │
    ├─ 2. 设置日志路径
    │    ├─ log_root = "logs/{task_name}"
    │    ├─ log_dir = "{log_root}/{date}_{run_name}"
    │    └─ 创建目录结构
    │
    ├─ 3. 处理恢复训练
    │    if args.resume:
    │        ├─ 查找最新checkpoint
    │        └─ resume_path = get_load_path(...)
    │
    └─ 4. 创建PPO运行器
         runner = OnPolicyRunner(
             env=env,
             train_cfg=train_cfg,
             log_dir=log_dir,
             device=args.rl_device,
             resume=resume_path
         )
```

### 5.2 日志目录结构

```
日志目录结构
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

logs/
└── g1/                             # 任务名称
    └── 2024-01-01_12-00-00_run1/  # 时间戳_运行名
        ├── model_1000.pt           # 模型checkpoint
        ├── model_2000.pt
        ├── model_3000.pt
        ├── config.json             # 配置备份
        └── summaries/              # TensorBoard日志
            └── events.out.tfevents
```

## 6. 训练循环

### 6.1 PPO训练流程

```
PPO训练循环
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ppo_runner.learn(num_iterations)
    │
    └─ for iteration in range(num_iterations):
         │
         ├─ 1. 收集经验 (Rollout)
         │    └─ for step in range(num_steps):
         │         ├─ actions = policy(obs)
         │         ├─ obs, rew, done = env.step(actions)
         │         └─ buffer.add(obs, actions, rew, done)
         │
         ├─ 2. 计算优势和回报
         │    ├─ values = critic(obs)
         │    ├─ advantages = compute_gae(rewards, values)
         │    └─ returns = advantages + values
         │
         ├─ 3. PPO更新
         │    └─ for epoch in range(num_epochs):
         │         └─ for batch in buffer:
         │              ├─ 计算策略损失
         │              ├─ 计算价值损失
         │              ├─ 反向传播
         │              └─ 梯度更新
         │
         ├─ 4. 保存模型
         │    if iteration % save_interval == 0:
         │         torch.save(model, f"model_{iteration}.pt")
         │
         └─ 5. 记录日志
              ├─ mean_reward
              ├─ episode_length
              └─ learning_rate
```

### 6.2 经验收集

```python
def collect_rollouts(self):
    """收集训练数据"""
    
    for step in range(self.num_steps_per_env):
        # 1. 获取动作
        with torch.no_grad():
            actions, values, log_probs = self.actor_critic.act(
                self.obs_buf
            )
        
        # 2. 环境步进
        obs, rewards, dones, infos = self.env.step(actions)
        
        # 3. 存储经验
        self.storage.add_transitions(
            obs, actions, rewards, dones,
            values, log_probs
        )
        
        # 4. 处理终止
        if dones.any():
            self.env.reset_idx(dones.nonzero().squeeze())
```

## 7. 关键配置参数

### 7.1 默认训练参数

| 参数 | 说明 | 默认值 |
|-----|------|-------|
| num_envs | 并行环境数 | 4096 |
| num_steps | 每次收集步数 | 24 |
| max_iterations | 最大迭代次数 | 10000 |
| save_interval | 保存间隔 | 50 |
| experiment_name | 实验名称 | task_name |
| run_name | 运行名称 | 自动生成 |

### 7.2 PPO算法参数

| 参数 | 说明 | 默认值 |
|-----|------|-------|
| learning_rate | 学习率 | 1e-3 |
| num_epochs | PPO更新轮数 | 5 |
| num_mini_batches | 小批量数 | 4 |
| clip_param | PPO裁剪参数 | 0.2 |
| value_loss_coef | 价值损失系数 | 1.0 |
| entropy_coef | 熵系数 | 0.01 |
| max_grad_norm | 梯度裁剪 | 1.0 |
| use_clipped_value_loss | 使用裁剪价值损失 | True |

## 8. 命令行示例

### 8.1 基础训练

```bash
# 训练G1机器人
python legged_gym/scripts/train.py --task=g1

# 无头模式训练（更快）
python legged_gym/scripts/train.py --task=g1 --headless

# 指定环境数量
python legged_gym/scripts/train.py --task=g1 --num_envs=2048

# 指定最大迭代次数
python legged_gym/scripts/train.py --task=g1 --max_iterations=5000
```

### 8.2 恢复训练

```bash
# 从最新checkpoint恢复
python legged_gym/scripts/train.py --task=g1 --resume

# 指定特定运行恢复
python legged_gym/scripts/train.py --task=g1 --resume \
    --experiment_name=g1 \
    --load_run=2024-01-01_run1 \
    --checkpoint=5000
```

### 8.3 多GPU训练

```bash
# 使用不同GPU
python legged_gym/scripts/train.py --task=g1 \
    --sim_device=cuda:0 \
    --rl_device=cuda:1
```

## 9. 训练监控

### 9.1 TensorBoard监控

```bash
# 启动TensorBoard
tensorboard --logdir=logs/g1

# 查看的指标：
# - Episode/mean_reward: 平均回合奖励
# - Episode/mean_length: 平均回合长度
# - Loss/policy_loss: 策略损失
# - Loss/value_loss: 价值损失
# - Learning/learning_rate: 学习率
```

### 9.2 训练输出示例

```
Training Progress
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Iteration 1000/10000
├─ Mean reward: 12.5
├─ Mean episode length: 450
├─ Total timesteps: 4096000
├─ Learning rate: 0.001
├─ Time elapsed: 00:15:30
└─ Saved model: model_1000.pt

Iteration 2000/10000
├─ Mean reward: 18.3
├─ Mean episode length: 520
├─ Total timesteps: 8192000
├─ Learning rate: 0.0008
├─ Time elapsed: 00:31:15
└─ Saved model: model_2000.pt
```

## 10. 训练技巧和最佳实践

### 10.1 性能优化

1. **使用无头模式**: `--headless` 可显著提升训练速度
2. **调整环境数量**: 根据GPU内存调整 `num_envs`
3. **使用混合精度**: 启用自动混合精度训练

### 10.2 训练稳定性

1. **逐步增加难度**: 使用课程学习(curriculum learning)
2. **调整奖励权重**: 平衡各项奖励的贡献
3. **监控梯度**: 避免梯度爆炸或消失

### 10.3 常见问题

1. **内存不足**: 减少 `num_envs` 或使用更小的网络
2. **训练不稳定**: 降低学习率或调整PPO参数
3. **收敛慢**: 增加训练迭代次数或调整奖励设计

## 11. 总结

训练脚本是整个强化学习流程的协调者，它：

1. **提供灵活的命令行接口** - 支持各种训练配置
2. **管理训练流程** - 从环境创建到模型保存
3. **支持断点续训** - 可从checkpoint恢复训练
4. **集成日志系统** - 方便监控训练进度
5. **高度可配置** - 通过参数控制训练各个方面

这个脚本的设计充分考虑了实际训练需求，提供了生产级的训练管理功能。