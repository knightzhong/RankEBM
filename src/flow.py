# src/flow.py
import torch
import numpy as np
from src.config import Config

def train_cfm_step(model, trajectories, optimizer, device, weights=None):
    """
    对一批在线生成的轨迹执行一次训练更新
    
    Args:
        model: VectorFieldNet 模型
        trajectories: numpy array [N, Steps+1, Dim]
        optimizer: 优化器
        device: torch.device
        weights: 可选，样本权重 numpy array [N,] (Rank-Based Weighting)
    """
    model.train()
    trajs = torch.FloatTensor(trajectories).to(device)

    # 处理权重 (Rank-Based Weighting 核心)
    if weights is not None:
        weights = torch.FloatTensor(weights).to(device).view(-1)  # (N,)

    N, T, Dim = trajs.shape
    M = T - 1 
    
    perm = torch.randperm(N)
    total_loss = 0
    num_batches = 0
    
    for i in range(0, N, Config.FM_BATCH_SIZE):
        indices = perm[i:i+Config.FM_BATCH_SIZE]
        batch_traj = trajs[indices]
        batch_x0 = batch_traj[:, 0, :]

        # 获取当前 batch 的权重
        if weights is not None:
            batch_weights = weights[indices]
        
        # 采样时间段 k
        k = torch.randint(0, M, (len(indices),)).to(device)
        idx_range = torch.arange(len(indices))
        x_k = batch_traj[idx_range, k, :]
        x_k_next = batch_traj[idx_range, k+1, :]
        
        # 线性插值与目标速度计算
        alpha = torch.rand(len(indices), 1).to(device)
        t_global = (k.unsqueeze(1) + alpha) / M
        x_t = (1 - alpha) * x_k + alpha * x_k_next
        # 目标速度：相邻点间的差值（已经是单位步长的速度）
        v_target = (x_k_next - x_k) *M
        
        # 预测与优化
        v_pred = model(x_t, t_global, batch_x0)
        
        # 检查 NaN/Inf
        if torch.any(torch.isnan(v_pred)) or torch.any(torch.isinf(v_pred)):
            print(f"  [Warning] NaN/Inf in v_pred, skipping batch")
            continue
        if torch.any(torch.isnan(v_target)) or torch.any(torch.isinf(v_target)):
            print(f"  [Warning] NaN/Inf in v_target, skipping batch")
            continue
        
        # 🔑 核心修复：限制 v_pred 和 v_target 的范围，防止异常值导致 Loss 爆炸
        # v_target 的典型模长约为 step_size * M = 0.05 * 100 = 5
        # 设置一个合理的上界（比如 20）来 clamp 异常值
        max_velocity = 20.0
        v_pred = torch.clamp(v_pred, min=-max_velocity, max=max_velocity)
        v_target = torch.clamp(v_target, min=-max_velocity, max=max_velocity)
            
        # 🔑 核心修复：使用 Huber Loss (Smooth L1) 代替 MSE
        # Huber Loss 对大误差是线性的，对小误差是平方的，更鲁棒
        # delta=1.0: 误差 < 1 时用 MSE，误差 > 1 时用 L1
        loss_elementwise = torch.nn.functional.smooth_l1_loss(
            v_pred, v_target, reduction='none', beta=1.0
        ).mean(dim=-1)  # (B,)
        
        if weights is not None:
            # 加权平均
            loss = torch.mean(loss_elementwise * batch_weights)
        else:
            # 原始平均
            loss = torch.mean(loss_elementwise)
        
        optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪（作为额外保险）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / max(num_batches, 1)
# def train_cfm(model, trajectories, optimizer, device):
#     """
#     Phase 3: 训练条件流匹配
#     trajectories: numpy array [N, Steps+1, Dim]
#     """
#     model.train()
#     trajs = torch.FloatTensor(trajectories).to(device)
#     N, T, Dim = trajs.shape
#     M = T - 1 # 段数
    
#     print(f"[Flow] Start training on {N} trajectories...")
    
#     for epoch in range(Config.FM_EPOCHS):
#         perm = torch.randperm(N)
#         epoch_loss = 0
        
#         for i in range(0, N, Config.FM_BATCH_SIZE):
#             indices = perm[i:i+Config.FM_BATCH_SIZE]
#             batch_traj = trajs[indices]
#             batch_x0 = batch_traj[:, 0, :]
            
#             # 随机采样时间段 k
#             k = torch.randint(0, M, (len(indices),)).to(device)
            
#             # 获取 x_k, x_{k+1}
#             idx_range = torch.arange(len(indices))
#             x_k = batch_traj[idx_range, k, :]
#             x_k_next = batch_traj[idx_range, k+1, :]
            
#             # 线性插值
#             alpha = torch.rand(len(indices), 1).to(device)
#             t_global = (k.unsqueeze(1) + alpha) / M
#             x_t = (1 - alpha) * x_k + alpha * x_k_next
            
#             # 目标速度：相邻点间的差值
#             v_target = (x_k_next - x_k)* M
            
#             # 预测与 Loss
#             v_pred = model(x_t, t_global, batch_x0)
#             loss = torch.mean((v_pred - v_target) ** 2)
            
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#             epoch_loss += loss.item()
            
#         if (epoch + 1) % 20 == 0:
#             print(f"Epoch {epoch+1} | Loss: {epoch_loss / (N/Config.FM_BATCH_SIZE):.4f}")

def inference_ode(model, x_query, device, velocity_scale=2.0):
    """
    Phase 4: 使用 Euler 法解 ODE，支持速度缩放 (Velocity Scaling)
    
    Args:
        model: Flow Matching 模型
        x_query: 起始点 [N, D]
        device: torch.device
        velocity_scale: 速度缩放因子 (默认 1.0)
            - velocity_scale = 1.0: 标准推理
            - velocity_scale > 1.0: 外推加速 (利用 Rank Weighting 训练的高质量方向)
            - velocity_scale < 1.0: 保守推理
    
    Returns:
        numpy array [N, D]
    
    原理: 利用 Rank Weighting 训练出的高质量方向，直接放大步长进行外推
    """
    model.eval()
    x_curr = torch.FloatTensor(x_query).to(device)
    x_0 = x_curr.clone()  # Condition
    
    steps = Config.INFERENCE_STEPS
    dt = 1.0 / steps
    
    with torch.no_grad():
        for i in range(steps):
            t_val = i / steps
            t_tensor = torch.full((x_curr.shape[0], 1), t_val, device=device)
            
            # 单次 Forward
            velocity = model(x_curr, t_tensor, x_0)
            
            # 速度裁剪，防止数值不稳定
            velocity_norm = torch.norm(velocity, dim=-1, keepdim=True)
            max_velocity = 10.0  # 最大速度限制
            velocity = velocity / torch.clamp(velocity_norm / max_velocity, min=1.0)
            
            # 应用速度缩放
            x_curr = x_curr + (velocity * velocity_scale) * dt
            
            # 检查NaN和Inf
            if torch.any(torch.isnan(x_curr)) or torch.any(torch.isinf(x_curr)):
                print(f"Warning: NaN/Inf detected at ODE step {i}, clipping values")
                x_curr = torch.clamp(x_curr, min=-10.0, max=10.0)
            
    return x_curr.cpu().numpy()