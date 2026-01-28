# src/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class VectorFieldNet(nn.Module):
    """
    条件流匹配网络 v_theta(x_t, t, x_0)
    """
    def __init__(self, input_dim, hidden_dim=256, dropout=0.1):
        super().__init__()
        # 时间嵌入
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # 输入投影 (x_t, x_0 拼接)
        self.input_proj = nn.Linear(input_dim * 2, hidden_dim)
        
        # 主干网络 (Residual MLP)
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout=dropout) for _ in range(6)])
        self.out_proj = nn.Linear(hidden_dim, input_dim)  # 输出速度向量

    def forward(self, x, t, x_0):
        """
        Args:
            x: 当前状态 [B, D]
            t: 时间 [B, 1]
            x_0: 初始状态 [B, D]
        """
        t_emb = self.time_mlp(t)
        x_input = torch.cat([x, x_0], dim=-1)
        x_emb = self.input_proj(x_input)
        h = x_emb + t_emb
        for block in self.blocks:
            h = block(h)
        return self.out_proj(h)


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.net(x))


class EnergyNet(nn.Module):
    """
    Rank-Conditioned EBM 代理模型 f_theta(x)
    输出每个样本的标量能量值 (B, 1)
    """
    def __init__(self, input_dim, hidden_dim=512, num_blocks=6, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.out_proj = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.out_proj(h)


class ProxyLoss(nn.Module):
    """
    L = L_EBM + lambda_rank * L_rank + lambda_smooth * L_smooth
    """
    def __init__(
        self,
        sigma: float = 0.1,
        lambda_rank: float = 1.0,
        lambda_smooth: float = 0.1,
        smooth_delta: float = 0.01,
        max_pairs: int = 8192,
    ):
        super().__init__()
        self.sigma = float(sigma)
        self.lambda_rank = float(lambda_rank)
        self.lambda_smooth = float(lambda_smooth)
        self.smooth_delta = float(smooth_delta)
        self.max_pairs = int(max_pairs) if max_pairs is not None else None

    def forward(self, model: nn.Module, x_batch: torch.Tensor, y_batch: torch.Tensor):
        sigma = max(self.sigma, 1e-6)

        # --- 1) EBM Loss: Denoising Score Matching ---
        eps = torch.randn_like(x_batch)
        x_tilde = (x_batch + sigma * eps).detach().requires_grad_(True)
        energy_tilde = model(x_tilde)
        grad_tilde = torch.autograd.grad(
            outputs=energy_tilde.sum(),
            inputs=x_tilde,
            create_graph=True,
        )[0]
        # grad f(x_tilde) ≈ -eps / sigma
        # 使用更稳定的计算：先归一化再计算loss
        target_grad = -eps / sigma
        # 计算归一化的loss（按维度平均，而不是直接平方）
        grad_diff = grad_tilde - target_grad
        ebm_loss = torch.mean(grad_diff ** 2)
        
        # 可选：添加梯度幅度的正则化，防止梯度爆炸
        grad_norm = torch.norm(grad_tilde, dim=-1)
        grad_reg = 0.01 * torch.mean(grad_norm ** 2)  # 轻微的梯度正则化
        ebm_loss = ebm_loss + grad_reg

        # --- 2) Rank Loss: Pairwise logistic ---
        energy = model(x_batch).view(-1)
        y_flat = y_batch.view(-1)
        rank_loss = self._pairwise_rank_loss(energy, y_flat)

        # --- 3) Smoothness Loss: ||∇f(x+δ) - ∇f(x)||^2 ---
        x_req = x_batch.detach().requires_grad_(True)
        energy_x = model(x_req)
        grad_x = torch.autograd.grad(
            outputs=energy_x.sum(),
            inputs=x_req,
            create_graph=True,
        )[0]
        delta = self.smooth_delta * torch.randn_like(x_req)
        x_delta = (x_req + delta).detach().requires_grad_(True)
        energy_delta = model(x_delta)
        grad_delta = torch.autograd.grad(
            outputs=energy_delta.sum(),
            inputs=x_delta,
            create_graph=True,
        )[0]
        smooth_loss = torch.mean((grad_delta - grad_x) ** 2)

        total = 0.5*ebm_loss + self.lambda_rank * rank_loss + self.lambda_smooth * smooth_loss
        return total, {
            "ebm": ebm_loss.detach(),
            "rank": rank_loss.detach(),
            "smooth": smooth_loss.detach(),
        }

    def _pairwise_rank_loss(self, energy: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        bsz = energy.shape[0]
        if bsz <= 1:
            return energy.new_tensor(0.0)

        if self.max_pairs is None or bsz * (bsz - 1) <= self.max_pairs:
            # 全量 pairwise
            diff_energy = energy[:, None] - energy[None, :]
            diff_y = y[:, None] - y[None, :]
            sign = torch.sign(diff_y)
            mask = sign != 0
            if not torch.any(mask):
                return energy.new_tensor(0.0)
            # log(1 + exp(-diff * sign)) -> softplus(-diff * sign)
            loss = F.softplus(-diff_energy * sign)
            return torch.mean(loss[mask])

        # 随机采样 pairs
        num_pairs = self.max_pairs
        idx_i = torch.randint(0, bsz, (num_pairs,), device=energy.device)
        idx_j = torch.randint(0, bsz, (num_pairs,), device=energy.device)
        valid = idx_i != idx_j
        if not torch.any(valid):
            return energy.new_tensor(0.0)
        idx_i = idx_i[valid]
        idx_j = idx_j[valid]
        sign = torch.sign(y[idx_i] - y[idx_j])
        mask = sign != 0
        if not torch.any(mask):
            return energy.new_tensor(0.0)
        diff = energy[idx_i] - energy[idx_j]
        loss = F.softplus(-diff * sign)
        return torch.mean(loss[mask])


def generate_trajectory(
    model: nn.Module,
    x0: torch.Tensor,
    step_size: float = 0.05,
    num_steps: int = 50,
    grad_clip: float = 1.0, # 这个参数在新逻辑里暂时没用，但保留接口以免报错
):
    model.eval()
    traj = [x0.detach().clone()]
    x = x0.detach().clone()
    
    # 统计信息用于Debug
    total_movement = 0.0
    
    print(f"  [Traj Debug] Start generating: Batch={x0.shape[0]}, Steps={num_steps}, StepSize={step_size}")

    for step in range(num_steps):
        x = x.detach().requires_grad_(True)
        with torch.enable_grad():
            energy = model(x)
            # sum() 是对的，并行计算所有样本梯度
            grad = torch.autograd.grad(energy.sum(), x, create_graph=False)[0]
        
        # --- 🔍 Debug: 查看原始梯度到底有多大 ---
        raw_grad_norm = torch.norm(grad, dim=-1, keepdim=True)
        avg_raw_norm = raw_grad_norm.mean().item()
        
        # --- 🚨 核心修改: 强制归一化 (Force Unit Vector) ---
        # 无论梯度多小，我们都把它变成单位向量 (模长=1)
        # 加上 1e-8 防止除以0
        normalized_grad = grad / (raw_grad_norm + 1e-8)
        
        # --- 🚨 核心修改: 强制移动 (Force Movement) ---
        # 现在每一步的位移模长严格等于 step_size (例如 0.05)
        # 没有任何 clamp 能阻挡它移动
        update = step_size * normalized_grad
        x = x + update
        
        # 统计第一步的情况，看看是不是真的动了
        if step == 0:
            actual_move = torch.norm(update, dim=-1).mean().item()
            print(f"  [Traj Debug] Step 0 | Raw Grad Norm: {avg_raw_norm:.6f} | Actual Update Size: {actual_move:.6f}")
            if actual_move < 1e-6:
                print("  [Traj Debug] ⚠️ CRITICAL: Particle is NOT moving! Check step_size.")

        # 检查NaN
        if torch.any(torch.isnan(x)) or torch.any(torch.isinf(x)):
            print(f"  [Traj Debug] ⚠️ NaN/Inf detected at step {step}, stopping early.")
            break
            
        traj.append(x.detach())

    # 计算总位移
    final_displacement = torch.norm(traj[-1] - traj[0], dim=-1).mean().item()
    print(f"  [Traj Debug] Final Avg Displacement: {final_displacement:.4f}")

    trajectories = torch.stack(traj, dim=1)
    with torch.no_grad():
        scores = model(trajectories[:, -1, :]).view(-1)
    
    return trajectories, scores


def dummy_train_step(
    model: nn.Module,
    loss_fn: ProxyLoss,
    optimizer: torch.optim.Optimizer,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
):
    """
    演示训练步骤：计算代理损失并更新参数
    """
    model.train()
    total_loss, parts = loss_fn(model, x_batch, y_batch)
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    return total_loss.detach(), parts