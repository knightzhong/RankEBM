# ROOT vs GGFMRankEBM 性能差异分析

## 结果对比

### ROOT项目（SOTA结果）
- **100th Percentile (Max)**: ~0.97-0.98
- **80th Percentile**: ~0.93-0.94
- **50th Percentile (Median)**: ~0.91-0.92

### GGFMRankEBM项目（当前结果）
- **100th Percentile (Max)**: 0.943064
- **80th Percentile**: 0.889395
- **50th Percentile (Median)**: 0.883410

**差距**: 100th percentile相差约0.03-0.04，这是一个显著的性能差距。

---

## 关键差异分析

### 1. 数据生成方式（最关键差异）

#### ROOT项目：GP（高斯过程）采样
```python
# 每个epoch从GP生成新的训练数据
data_from_GP = sampling_data_from_GP(
    x_train=self.best_x,  # top 1024个样本
    GP_Model=GP_Model,
    num_functions=8,      # 8个function groups
    num_points=1024,      # 每个group 1024个点
    num_gradient_steps=100,  # 100步梯度优化
    learning_rate=0.001,
    threshold_diff=0.001
)
```

**特点**：
- 使用**GP的mean_posterior**进行梯度上升/下降
- 从**top 1024个样本**（best_x）开始采样
- 每个epoch生成**8×1024=8192个配对**
- GP模型基于**全部离线数据**训练（或15000个样本用于TFBind8）
- 通过改变GP的超参数（lengthscale, variance）增加多样性

#### GGFMRankEBM项目：EBM代理模型采样
```python
# 每个epoch从EBM生成轨迹
trajs_tensor, scores_tensor = generate_trajectory(
    proxy_model,  # Rank-Conditioned EBM
    current_epoch_x,  # 混合池：50% top 2000 + 50% 随机
    step_size=0.01,
    num_steps=100,  # 100步梯度上升
)
```

**特点**：
- 使用**EBM能量函数**进行梯度上升
- 从**混合池**开始（50% top 2000 + 50% 随机）
- 每个epoch生成**2048个轨迹点**
- EBM代理模型基于**离线数据**训练，但可能不够准确
- 没有GP的多样性机制（超参数扰动）

**问题**：
1. **数据质量**：EBM代理模型可能不如GP准确，导致生成的轨迹质量较低
2. **数据量**：2048个轨迹点 vs 8192个配对，数据量更少
3. **起始点**：混合池可能不如ROOT的top 1024样本质量高

---

### 2. 模型架构差异

#### ROOT项目：Brownian Bridge (BBDM)
- **模型类型**：概率桥模型（Probabilistic Bridge）
- **CFG权重**：-1.5（负值增强引导）
- **采样步数**：200步
- **EMA**：使用（ema_decay=0.995）
- **噪声系数**：eta=0.2

#### GGFMRankEBM项目：Flow Matching
- **模型类型**：流匹配模型
- **Velocity Scale**：1.5（外推加速）
- **推理步数**：50步（**比ROOT少4倍**）
- **EMA**：未使用
- **确定性ODE**：无随机性注入

**问题**：
1. **推理步数不足**：50步可能不足以完成从low到high的转换
2. **缺少EMA**：可能导致模型不稳定
3. **缺少随机性**：Flow Matching是确定性的，可能缺少探索能力

---

### 3. 训练数据质量

#### ROOT项目
- **GP模型**：基于全部离线数据（或大量样本）训练，能够准确建模目标函数
- **配对质量**：通过梯度优化确保high和low样本有足够的分数差（threshold_diff=0.001）
- **多样性**：通过改变GP超参数增加多样性

#### GGFMRankEBM项目
- **EBM代理模型**：可能不够准确，特别是在高维空间中
- **轨迹质量**：从混合池开始，可能包含低质量样本
- **验证**：代码中有代理模型质量验证（Spearman correlation），但可能仍然不够准确

---

### 4. 推理策略差异

#### ROOT项目
```python
# 从percentile_sampling=0.2（top 20%）的样本开始
low_candidates, low_scores = sampling_from_offline_data(
    type='highest',  # 或基于percentile_sampling
    percentile_sampling=0.2
)
# 目标分数：normalized_oracle_y_max * alpha (0.8)
high_cond_scores = normalized_oracle_y_max * 0.8
```

#### GGFMRankEBM项目
```python
# 从highest样本开始
high_indices = sorted_indices[-test_q:]  # top 128
X_test_norm = X_train_norm[high_indices]
# 使用velocity_scale=1.5进行外推
opt_X_norm = inference_ode(cfm_model, X_test_norm, velocity_scale=1.5)
```

**问题**：
1. **起始点**：从highest样本开始可能不如从low样本开始效果好（ROOT从low开始）
2. **目标设置**：没有明确的目标分数引导

---

## 改进建议

### 1. 增加推理步数（最重要）
```python
# 当前：50步
INFERENCE_STEPS = 50

# 建议：增加到200步（与ROOT对齐）
INFERENCE_STEPS = 200
```

### 2. 改进数据生成策略
- **选项A**：集成GP采样（与ROOT对齐）
  - 使用GP替代EBM进行数据生成
  - 从top 1024样本开始采样
  - 增加数据量到8192个配对

- **选项B**：改进EBM代理模型
  - 增加EBM训练轮数
  - 使用更大的网络
  - 改进损失函数（增加更多正则化）

### 3. 添加EMA
```python
# 添加EMA机制
from torch.optim.swa_utils import AveragedModel

ema_model = AveragedModel(cfm_model)
# 在训练过程中更新EMA
```

### 4. 改进推理策略
- 从low样本开始（而不是highest）
- 设置明确的目标分数引导
- 使用Classifier-Free Guidance（如果适用）

### 5. 增加训练数据量
- 将PROXY_NUM_POINTS从2048增加到8192
- 确保每个epoch有足够的高质量训练数据

### 6. 改进起始点选择
```python
# 当前：混合池（50% top 2000 + 50% 随机）
# 建议：使用top 1024样本（与ROOT对齐）
top_k_indices = torch.argsort(y_train_tensor.view(-1), descending=True)[:1024]
current_epoch_x = X_train_tensor[top_k_indices]
```

---

## 优先级排序

1. **高优先级**（预期提升0.02-0.03）：
   - 增加推理步数到200
   - 改进起始点选择（使用top 1024）
   - 增加训练数据量到8192

2. **中优先级**（预期提升0.01-0.02）：
   - 添加EMA机制
   - 改进EBM代理模型质量
   - 改进推理策略（从low开始）

3. **低优先级**（预期提升0.005-0.01）：
   - 集成GP采样（如果可能）
   - 添加CFG机制
   - 调整超参数

---

## 代码修改建议

### 修改1：增加推理步数
```python
# src/config.py
INFERENCE_STEPS = 200  # 从50改为200
```

### 修改2：改进起始点选择
```python
# main.py
# 当前代码（第215-220行）
num_high = int(Config.PROXY_NUM_POINTS // 2)
idx_high = top_k_indices[torch.randperm(len(top_k_indices))[:num_high]]
num_rand = Config.PROXY_NUM_POINTS - num_high
idx_rand = all_indices[torch.randperm(len(all_indices))[:num_rand]]
mixed_indices = torch.cat([idx_high, idx_rand])

# 建议改为（与ROOT对齐）
top_k_indices = torch.argsort(y_train_tensor.view(-1), descending=True)[:1024]
current_epoch_x = X_train_tensor[top_k_indices[torch.randperm(len(top_k_indices))[:Config.PROXY_NUM_POINTS]]]
```

### 修改3：增加训练数据量
```python
# src/config.py
PROXY_NUM_POINTS = 8192  # 从2048改为8192
```

### 修改4：添加EMA
```python
# main.py
from torch.optim.swa_utils import AveragedModel

# 初始化EMA
ema_model = AveragedModel(cfm_model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995))

# 在训练循环中更新EMA
if (epoch + 1) % 8 == 0 and epoch >= 4000 // (Config.PROXY_NUM_POINTS // Config.FM_BATCH_SIZE):
    ema_model.update_parameters(cfm_model)

# 推理时使用EMA模型
final_model = ema_model.module if hasattr(ema_model, 'module') else ema_model
```

---

## 总结

主要问题在于：
1. **推理步数不足**（50 vs 200）
2. **数据生成质量**（EBM vs GP）
3. **训练数据量不足**（2048 vs 8192）
4. **缺少EMA机制**

建议优先修复推理步数和数据生成策略，这应该能带来最显著的性能提升。
