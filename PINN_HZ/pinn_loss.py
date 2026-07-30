# pinn_loss.py
"""PINN损失函数实现 """

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import math
import yaml
from pinn_network import WSSCalculator

logger = logging.getLogger(__name__)

#
def safe_item(tensor, default=0.0, method='first'):
    """安全获取张量的标量值"""
    if tensor is None:
        return default

    try:
        # 如果已经是标量类型
        if isinstance(tensor, (int, float, np.number)):
            return float(tensor)

        # 如果是torch张量
        if isinstance(tensor, torch.Tensor):
            # 确保不破坏计算图
            if tensor.numel() == 0:
                return default
            # 对于标量张量
            if tensor.dim() == 0:
                return tensor.item()
            elif tensor.dim() == 1 and tensor.shape[0] == 1:
                # 单个元素的1D张量
                return tensor[0].item()
            else:
                # 对于多元素张量，使用均值或其他方法
                with torch.no_grad():  # 使用no_grad避免破坏计算图
                    tensor_np = tensor.detach().cpu().numpy()
                    flattened = tensor_np.flatten()

                    if flattened.size == 0:
                        return default

                    if method == 'first':
                        return float(flattened[0])
                    elif method == 'mean':
                        return float(flattened.mean())
                    elif method == 'sum':
                        return float(flattened.sum())
                    else:
                        return float(flattened[0])
        return float(tensor)
    except Exception as e:
        return default
#
def safe_mean(tensor, default=0.0):
    """安全地计算张量平均值"""
    return safe_item(tensor, default, method='mean')

def safe_sum(tensor, default=0.0):
    """安全地计算张量总和"""
    return safe_item(tensor, default, method='sum')

# 加载配置
def load_config(config_path: str = "config_pinn.yaml"):
    """加载配置文件"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

# 全局配置
CONFIG = load_config()

class PINNLoss:
    """PINN损失函数计算器 """

    def __init__(self, config_path: str = "config_pinn.yaml", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = load_config(config_path)

        # 物理参数
        self.rho = self.config['loss']['rho']
        self.mu = self.config['loss']['mu']

        # 特征量
        self.L_char = self.config['loss']['L_char']
        self.U_char = self.config['loss']['U_char']
        self.P_char = self.config['loss']['P_char']

        logger.info(f"最新特征压力设置: P_char = {self.P_char:.2f} Pa ")
#
        # 计算运动粘度 ν = μ / ρ
        self.nu = self.mu / self.rho

        # 壁面阈值因子
        self.wall_threshold_factor = self.config['loss'].get('wall_threshold_factor', 0.1)

        self.wall_gradient_target_scale = self.config['loss'].get('wall_gradient_target_scale', 0.01)
#
        # WSS相关配置
        wss_config = self.config['loss'].get('wss', {})
        self.use_wss_loss = wss_config.get('enabled', True)
        self.wss_loss_weight = wss_config.get('weight', 1.0)

        # 损失权重
        self.loss_weights = self.config['loss'].get('weights', {})

        # 数据键名配置
        self.key_names = self.config['data'].get('key_names', {
            'coordinates': 'xyz',
            'geometry_params': 'lambda_params',
            'tsc_features': 'tsc_features',
            'velocity': 'velocity',
            'pressure': 'pressure',
            'points': 'points'
        })

        self.epsilon = 1e-8

        # 调试模式和历史记录
        self.debug_mode = False
        self.loss_history = []
        self.epoch_counter = 0

        # 从配置读取几何与流动参数
        self.v_max = self.config['data'].get('v_max', 0.12)  # 入口最大速度
        self.r_max = self.config['geometry'].get('r_max', 0.006)  # 最大半径

        # 入口平均速度（抛物线剖面）
        self.u_in_mean = 0.5 * self.v_max
        # 入口流量（备用）
        self.Q_in = self.u_in_mean * math.pi * self.r_max ** 2
#
        self.coord_std = torch.ones(3, device=self.device)   #

        wss_config = self.config['loss'].get('wss', {})
        self.use_wss_loss = wss_config.get('enabled', True)

        self.wss_calculator = WSSCalculator(mu=self.mu, rho=self.rho, coord_std=self.coord_std)
#
        self.wall_physical_threshold = self.config['loss'].get('wall_physical_threshold', 0.05e-3)
        self.wall_normalized_threshold = self.config['loss'].get('wall_normalized_threshold', 0.001)
#
        logger.info(f"流量控制参数: v_max={self.v_max}, r_max={self.r_max}, "
                    f"u_in_mean={self.u_in_mean:.4f}, Q_in={self.Q_in:.3e}")

        logger.info(f"PINNLoss初始化完成: rho={self.rho}, mu={self.mu}, L_char={self.L_char}, U_char={self.U_char}")
        logger.info(f"损失权重: {self.loss_weights}")
#
    def set_coord_std(self, coord_std: torch.Tensor):
        """
        设置坐标标准差，用于动量损失中的梯度缩放
        Args:
            coord_std: [3] 张量，分别为 x, y, z 方向的标准差
        """
        self.coord_std = coord_std.to(self.device)
        # 同时更新 wss_calculator 中的 coord_std
        if hasattr(self, 'wss_calculator'):
            self.wss_calculator.coord_std = self.coord_std
        logger.info(f"PINNLoss 坐标标准差已更新: {self.coord_std}")
#
    def compute_total_loss(self,
                           predictions: Dict[str, torch.Tensor],
                           inputs: Dict[str, torch.Tensor],
                           boundary_conditions: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """计算总损失 - 整合所有损失分量，支持点级的 u_in_mean"""
        losses = {}

        # 1. 提取数据
        extracted_inputs = self._extract_inputs(inputs)
        extracted_preds = self._extract_predictions(predictions)
        extracted_bc = self._extract_boundary_conditions(boundary_conditions)
        u_pred = extracted_preds['velocity']
        p_pred = extracted_preds['pressure']
        x = extracted_inputs['xyz']
        tsc_features = extracted_inputs.get('tsc_features')

        extracted_inputs = self._extract_inputs(inputs)
        geometry_id = extracted_inputs.get('geometry_id')  # 可能为None
#
        # 提取 d_wall
        d_wall = tsc_features[:, 0] if tsc_features is not None else None

        # 获取 wss（如果存在）
        wss = predictions.get('wss', None)
#
        # 2. 基础物理损失
        losses['continuity'] = self.continuity_loss(u_pred, x)
        losses['momentum_x'] = self.momentum_loss_component(u_pred, p_pred, x, 0)
        losses['momentum_y'] = self.momentum_loss_component(u_pred, p_pred, x, 1)
        losses['momentum_z'] = self.momentum_loss_component(u_pred, p_pred, x, 2)

        # 3. 边界条件损失
        # 3.1 速度边界
        if extracted_bc['inlet_mask'] is not None and extracted_bc['u_inlet'] is not None:
            losses['boundary_velocity'] = self.boundary_velocity_loss(
                u_pred, extracted_bc['u_inlet'], extracted_bc['inlet_mask']
            )
        else:
            losses['boundary_velocity'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)

        # 3.2 出口压力边界
        if extracted_bc['outlet_mask'] is not None:
            p_outlet = extracted_bc['p_outlet'] if extracted_bc['p_outlet'] is not None else torch.zeros_like(p_pred)
            losses['boundary_pressure'] = self.boundary_pressure_loss(
                p_pred, p_outlet, extracted_bc['outlet_mask']
            )
        else:
            losses['boundary_pressure'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
#
        # 3.3 入口压力边界
        if extracted_bc.get('p_inlet_target') is not None and extracted_bc['inlet_mask'] is not None:
            p_inlet_target = extracted_bc['p_inlet_target']  # 形状 [batch_size]
            inlet_mask = extracted_bc['inlet_mask']
            losses['boundary_pressure_inlet'] = self.boundary_pressure_loss(
                p_pred, p_inlet_target, inlet_mask
            )
        elif extracted_bc.get('p_inlet') is not None and extracted_bc['inlet_mask'] is not None:
            # 向后兼容：使用全局 p_inlet 标量
            p_inlet_target = extracted_bc['p_inlet']
            inlet_mask = extracted_bc['inlet_mask']
            losses['boundary_pressure_inlet'] = self.boundary_pressure_loss(
                p_pred, p_inlet_target, inlet_mask
            )
        else:
            losses['boundary_pressure_inlet'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
#
        # 流量控制损失
        u_in_mean = extracted_bc.get('u_in_mean')
        if tsc_features is not None and u_in_mean is not None:
            area_ratio = tsc_features[:, 1]  # 索引1：面积比
            if (extracted_bc.get('cross_section_masks') is not None and
                    isinstance(extracted_bc['cross_section_masks'], list) and
                    len(extracted_bc['cross_section_masks']) > 0):
                first_mask = extracted_bc['cross_section_masks'][0]
                if first_mask is not None:
                    losses['flow_rate_v2'] = self.flow_rate_loss_v2(
                        u_pred, first_mask, area_ratio, u_in_mean, geometry_id=geometry_id
                    )
                else:
                    losses['flow_rate_v2'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)

                if len(extracted_bc['cross_section_masks']) > 1:
                    losses['flow_rate_multi_v2'] = self.flow_rate_loss_multi_section_v2(
                        u_pred, extracted_bc['cross_section_masks'], area_ratio, u_in_mean, geometry_id=geometry_id
                    )
                else:
                    losses['flow_rate_multi_v2'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
            else:
                losses['flow_rate_v2'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
                losses['flow_rate_multi_v2'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
        else:
            losses['flow_rate_v2'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
            losses['flow_rate_multi_v2'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
#
        # 壁面速度损失（按几何体分组）
        if tsc_features is not None:
            d_wall = tsc_features[:, 0]
            losses['wall_velocity'] = self.wall_velocity_loss(
                u_pred, d_wall, geometry_id=geometry_id, wall_threshold=self.wall_normalized_threshold
            )
        else:
            losses['wall_velocity'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
#
        # ========== WSS 物理损失 ==========
        if wss is not None and self.loss_weights.get('wss_physics', 0.0) > 0:
            losses['wss_physics'] = self.wss_physics_loss(
                wss, u_pred, d_wall, geometry_id=geometry_id
            )
        else:
            losses['wss_physics'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
#
        # ========== 壁面梯度损失 ==========
        if tsc_features is not None:
            losses['wall_gradient'] = self.wall_gradient_loss(
                u_pred, x, d_wall, tsc_features,
                geometry_id=extracted_inputs.get('geometry_id')
            )
        else:
            losses['wall_gradient'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
#

        # 5. 计算总损失（使用config中的权重）
        total_loss = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
        for key, loss in losses.items():
            if isinstance(loss, torch.Tensor):
                weight = self.loss_weights.get(key, 1.0)
                if loss.dim() == 0:
                    weighted_loss = weight * loss
                else:
                    weighted_loss = weight * loss.mean()
                total_loss = total_loss + weighted_loss

        losses['total'] = total_loss

        # 6. 记录损失历史
        self._record_loss_history(losses)

        # 7. 验证损失值是否合理
        self._validate_losses(losses)

        return losses
#
    def _wall_gradient_loss_global(self, u, x, d_wall, tsc_features):
        wall_threshold = self.wall_normalized_threshold  # 使用归一化阈值
        wall_mask = (d_wall < wall_threshold).float()

        if wall_mask.sum() < 5:
            return torch.tensor(0.0, device=u.device)

        wall_indices = wall_mask.bool()
        u_wall = u[wall_indices]
        x_wall = x[wall_indices]  # 保持 requires_grad
        tsc_wall = tsc_features[wall_indices]

        # 计算速度梯度张量
        grad_u = self.compute_velocity_gradient_tensor(u_wall, x_wall)

        # 获取精确法向量（假设 self.wss_calculator 已存在）
        normal = self.wss_calculator.compute_wall_normal_simple_v2(tsc_wall, x_wall)

        # 计算法向梯度
        grad_u_dot_n = torch.bmm(grad_u, normal.unsqueeze(-1)).squeeze(-1)
        grad_n = torch.sum(grad_u_dot_n * normal, dim=1)

        # 动态目标梯度
        A_r = tsc_wall[:, 1].clamp(0.1, 10.0)
        R_local = self.r_max * torch.sqrt(A_r)
        u_in_mean = 0.5 * self.v_max  # 或从配置读取
        # G_target = 2 * u_in_mean / R_local
        # G_target_scaled = G_target * self.wall_gradient_target_scale
        G_target = 2 * u_in_mean / R_local * self.wall_gradient_target_scale
        # 损失
        loss = torch.relu(G_target - grad_n).pow(2).mean()
        return loss
#
    def _wall_gradient_loss_global_v1(self, u, x, d_wall, tsc_features):
        """
        对单个几何体计算壁面梯度损失
        Args:
            u: 速度场 [batch, 3]
            x: 坐标 [batch, 3]
            d_wall: 归一化壁面距离 [batch]
            tsc_features: TSC特征 [batch, 14]（用于获取法向量）
        Returns:
            loss: 标量损失
        """
        # 理论壁面梯度目标值（基于泊肃叶流近似）
        U_mean = 0.5 * self.v_max  # 平均速度 ≈ 0.06 m/s
        R = self.r_max  # 最大半径 ≈ 0.006 m
        G_target = 2 * U_mean / R  # 约 20 s⁻¹

        # 识别壁面点（使用归一化阈值）
        wall_threshold = 0.001
        wall_mask = (d_wall < wall_threshold).float()
        if wall_mask.sum() < 5:
            return torch.tensor(0.0, device=u.device)

        wall_indices = wall_mask.bool()
        u_wall = u[wall_indices]
        x_wall = x[wall_indices].detach().requires_grad_(True)  # 需要梯度计算
        tsc_wall = tsc_features[wall_indices]

        # 计算速度梯度张量 ∇u [n_wall, 3, 3]
        grad_u = self.compute_velocity_gradient_tensor(u_wall, x_wall)

        # ---------- 计算壁面法向量（简化版，基于 TSC 特征）----------
        # 提取局部坐标和中心线方向
        r_y = tsc_wall[:, 6]
        r_z = tsc_wall[:, 7]
        c_hat = tsc_wall[:, 3:6]  # 中心线方向，已单位化

        # 构建局部坐标系：需要两个与 c_hat 垂直的单位向量
        # 选择参考向量（不与 c_hat 平行）
        ref = torch.tensor([1.0, 0.0, 0.0], device=u.device).unsqueeze(0).expand_as(c_hat)
        dot = torch.abs(torch.sum(c_hat * ref, dim=1, keepdim=True))
        parallel_mask = dot > 0.99
        if parallel_mask.any():
            ref_alt = torch.tensor([0.0, 1.0, 0.0], device=u.device).unsqueeze(0)
            ref = torch.where(parallel_mask, ref_alt, ref)

        # x_axis = ref × c_hat
        x_axis = torch.cross(ref, c_hat, dim=1)
        x_axis = x_axis / (torch.norm(x_axis, dim=1, keepdim=True) + self.epsilon)

        # y_axis = c_hat × x_axis
        y_axis = torch.cross(c_hat, x_axis, dim=1)
        y_axis = y_axis / (torch.norm(y_axis, dim=1, keepdim=True) + self.epsilon)

        # 全局坐标系下的径向向量 = r_y * x_axis + r_z * y_axis
        radial = r_y.unsqueeze(-1) * x_axis + r_z.unsqueeze(-1) * y_axis

        # 壁面法向量（指向中心线） = -radial / |radial|
        radial_norm = torch.norm(radial, dim=1, keepdim=True) + self.epsilon
        normal = -radial / radial_norm

        # ---------- 计算法向速度梯度 ----------
        # 先计算 (∇u) · n   [n_wall, 3]
        grad_u_dot_n = torch.bmm(grad_u, normal.unsqueeze(-1)).squeeze(-1)
        # 再点乘 n 得到标量法向导数
        grad_n = torch.sum(grad_u_dot_n * normal, dim=1)  # [n_wall]

        # 损失：只惩罚低于目标值的情况
        loss = torch.relu(G_target - grad_n).pow(2).mean()
        return loss
#
    def wall_gradient_loss(self, u, x, d_wall, tsc_features, geometry_id=None):
        """
        按几何体分组的壁面梯度损失
        """
        if geometry_id is None:
            return self._wall_gradient_loss_global(u, x, d_wall, tsc_features)

        unique_ids = torch.unique(geometry_id)
        total_loss = 0.0
        valid_geoms = 0
        for gid in unique_ids:
            geom_mask = (geometry_id == gid)
            if geom_mask.sum() < 10:  # 跳过点数过少的几何体
                continue
            u_geom = u[geom_mask]
            x_geom = x[geom_mask]
            d_wall_geom = d_wall[geom_mask]
            tsc_geom = tsc_features[geom_mask]
            loss_geom = self._wall_gradient_loss_global(u_geom, x_geom, d_wall_geom, tsc_geom)
            total_loss += loss_geom
            valid_geoms += 1

        if valid_geoms == 0:
            return torch.tensor(0.0, device=u.device)
        return total_loss / valid_geoms

#
    def flow_rate_loss_v2(self, u, cross_section_mask, area_ratio, u_in_mean, geometry_id=None):
        # 确保 u_in_mean 是张量
#
        if isinstance(u_in_mean, (float, int)):
            u_in_mean = torch.full_like(area_ratio, u_in_mean)
        elif isinstance(u_in_mean, torch.Tensor) and u_in_mean.dim() == 0:
            u_in_mean = u_in_mean.expand_as(area_ratio)

        # 若无几何体ID，按全局计算（兼容旧模式）
        if geometry_id is None:
            logger.warning("geometry_id is None, using global mode")
            mask_sum = cross_section_mask.sum()
            if mask_sum < 5:
                return torch.tensor(0.0, device=u.device, requires_grad=True)
            u_axial = u[:, 0]
            u_mean = (u_axial * cross_section_mask).sum() / mask_sum
            mean_area_ratio = (area_ratio * cross_section_mask).sum() / mask_sum
            u_in_mean_avg = (u_in_mean * cross_section_mask).sum() / mask_sum
            u_expected = u_in_mean_avg / (mean_area_ratio + self.epsilon)
            rel_error = (u_mean - u_expected) / (torch.abs(u_expected) + self.epsilon)
            return self._huber_loss(rel_error)

        # 按几何体分组
        if isinstance(geometry_id, torch.Tensor):
            unique_ids = torch.unique(geometry_id)
        else:
            unique_ids = set(geometry_id) if isinstance(geometry_id, list) else []

        total_loss = 0.0
        valid_geoms = 0

#        logger.info(f"[flow_rate] unique_ids: {unique_ids}")
        for gid in unique_ids:
            if isinstance(geometry_id, torch.Tensor):
                geom_mask = (geometry_id == gid) & cross_section_mask.bool()
            else:  # 列表情况
                geom_mask = torch.tensor([gid == sid for sid in geometry_id],
                                         device=u.device, dtype=torch.bool) & cross_section_mask.bool()
            mask_sum = geom_mask.sum()
            if mask_sum < 5:
                continue
            u_axial = u[:, 0]
            u_mean = (u_axial * geom_mask).sum() / mask_sum
            mean_area_ratio = (area_ratio * geom_mask).sum() / mask_sum
            u_in_mean_avg = (u_in_mean * geom_mask).sum() / mask_sum
            u_expected = u_in_mean_avg / (mean_area_ratio + self.epsilon)
            rel_error = (u_mean - u_expected) / (torch.abs(u_expected) + self.epsilon)
#
#            logger.info(
#                f"[flow_rate] gid={gid}: u_mean={u_mean.item():.6f}, u_expected={u_expected.item():.6f}, rel_error={rel_error.item():.6f}")
#
            geom_loss = self._huber_loss(rel_error)
            total_loss += geom_loss
            valid_geoms += 1

        if valid_geoms > 0:
            return total_loss / valid_geoms
        else:
            return torch.tensor(0.0, device=u.device, requires_grad=True)
#

    def flow_rate_loss_multi_section_v2(self, u, cross_section_masks, area_ratios, u_in_mean, geometry_id=None):
        if not cross_section_masks:
            return torch.tensor(0.0, device=u.device, requires_grad=True)
        total_loss = 0.0
        valid = 0
        for mask in cross_section_masks:
            if mask is None:
                continue
            loss = self.flow_rate_loss_v2(u, mask, area_ratios, u_in_mean, geometry_id)
            total_loss += loss
            valid += 1
        return total_loss / max(valid, 1)
#

#
    def print_loss_summary(self, losses: Dict[str, torch.Tensor], epoch: int = None):
        """打印损失摘要
        Args:
            losses: 损失字典
            epoch: 当前epoch编号（可选）
        """
        if epoch is not None:
            logger.info(f"\n{'=' * 60}")
            logger.info(f"Loss computation step {epoch} 损失分量摘要:")
            logger.info(f"{'=' * 60}")
        else:
            logger.info(f"\n{'=' * 60}")
            logger.info("损失分量摘要:")
            logger.info(f"{'=' * 60}")

        # 物理损失分量
        logger.info("物理损失:")
        phys_keys = ['continuity', 'momentum_x', 'momentum_y', 'momentum_z']
        for key in phys_keys:
            if key in losses:
                loss_val = safe_item(losses[key])
                weight = self.loss_weights.get(key, 1.0)
                weighted = loss_val * weight
                logger.info(f"  {key:20s}: {loss_val:10.3e} (权重: {weight:.1f}, 加权: {weighted:.3e})")

        # 边界条件损失
        logger.info("\n边界条件损失:")
        bc_keys = ['boundary_velocity', 'boundary_pressure']
        for key in bc_keys:
            if key in losses:
                loss_val = safe_item(losses[key])
                weight = self.loss_weights.get(key, 1.0)
                weighted = loss_val * weight
                logger.info(f"  {key:20s}: {loss_val:10.3e} (权重: {weight:.1f}, 加权: {weighted:.3e})")

        # 流量控制损失
        logger.info("\n流量控制损失:")
        flow_keys = ['flow_rate', 'flow_rate_multi']
        for key in flow_keys:
            if key in losses:
                loss_val = safe_item(losses[key])
                weight = self.loss_weights.get(key, 1.0)
                weighted = loss_val * weight
                logger.info(f"  {key:20s}: {loss_val:10.3e} (权重: {weight:.1f}, 加权: {weighted:.3e})")

        # 壁面相关损失
        logger.info("\n壁面相关损失:")
        wall_keys = ['wall_velocity', 'pressure_smoothness']
        for key in wall_keys:
            if key in losses:
                loss_val = safe_item(losses[key])
                weight = self.loss_weights.get(key, 1.0)
                weighted = loss_val * weight
                logger.info(f"  {key:20s}: {loss_val:10.3e} (权重: {weight:.1f}, 加权: {weighted:.3e})")

        # WSS相关损失
        logger.info("\nWSS相关损失:")
        wss_keys = ['wss_physics', 'wss_distribution', 'wss']
        for key in wss_keys:
            if key in losses:
                loss_val = safe_item(losses[key])
                weight = self.loss_weights.get(key, 1.0)
                weighted = loss_val * weight
                logger.info(f"  {key:20s}: {loss_val:10.3e} (权重: {weight:.1f}, 加权: {weighted:.3e})")

        # 总损失
        if 'total' in losses:
            logger.info(f"\n{'=' * 60}")
            logger.info(f"总损失: {safe_item(losses['total']):.6e}")
            logger.info(f"{'=' * 60}")
#
    def normalize_pressure_enhanced(self, p: torch.Tensor) -> torch.Tensor:
        """增强的压力归一化"""
        p_norm = p / (self.P_char + self.epsilon)
        # 裁剪异常值
        p_norm = torch.clamp(p_norm, -10.0, 10.0)
        return p_norm

    def denormalize_pressure_enhanced(self, p_norm: torch.Tensor) -> torch.Tensor:
        """压力反归一化"""
        return p_norm * self.P_char

    def boundary_pressure_loss_enhanced(self,
                                        p_pred: torch.Tensor,
                                        p_true: torch.Tensor,
                                        mask: torch.Tensor,
                                        area_ratio: torch.Tensor = None) -> torch.Tensor:
        """增强的压力边界损失"""
        if mask.sum() < 3:
            return torch.tensor(0.0, device=p_pred.device, requires_grad=True)

        try:
            # 归一化
            p_pred_norm = self.normalize_pressure_enhanced(p_pred)

            if p_true is not None:
                p_true_norm = self.normalize_pressure_enhanced(p_true)
            else:
                p_true_norm = torch.zeros_like(p_pred_norm)

            # 面积校正
            if area_ratio is not None:
                mask_sum = mask.sum() + self.epsilon
                mean_area_ratio = (area_ratio * mask).sum() / mask_sum
                # 根据面积调整压力期望
                pressure_correction = 0.5 * (1.0 - mean_area_ratio ** 2)
                p_true_norm = p_true_norm - pressure_correction

            # Huber损失
            error = p_pred_norm - p_true_norm
            error_masked = error * mask

            delta = 0.1  # Huber阈值
            abs_error = error_masked.abs()
            loss = torch.where(
                abs_error < delta,
                0.5 * abs_error ** 2,
                delta * (abs_error - 0.5 * delta)
            )

            loss = loss.sum() / (mask.sum() + self.epsilon)
            return loss

        except Exception as e:
            logger.error(f"增强压力边界损失失败: {e}")
            return torch.tensor(self.epsilon, device=p_pred.device, requires_grad=True)

    def pressure_distribution_constraint(self,
                                         p: torch.Tensor,
                                         x: torch.Tensor,
                                         u: torch.Tensor,
                                         d_wall: torch.Tensor) -> torch.Tensor:
        """压力分布物理约束"""
        try:
            # 1. 沿流向压力下降约束
            p_reshaped = p.unsqueeze(1) if p.dim() == 1 else p
            grad_p = self.compute_gradient(p_reshaped, x)

            loss_dp_dx = torch.tensor(0.0, device=p.device)
            if grad_p is not None:
                grad_p_x = grad_p[:, 0, 0] if grad_p.dim() == 3 else grad_p[:, 0]
                # 惩罚正梯度（压力上升）
                loss_dp_dx = torch.relu(grad_p_x + self.epsilon).mean()

            # 2. 壁面压力梯度约束
            wall_mask = (d_wall < 0.05 * self.L_char).float()
            loss_wall_grad = torch.tensor(0.0, device=p.device)

            if wall_mask.sum() > 5:
                wall_indices = wall_mask.bool()
                wall_points = x[wall_indices]
                wall_pressure = p[wall_indices]

                if wall_points.shape[0] > 5:
                    wall_points = wall_points.requires_grad_(True)
                    wall_pressure = wall_pressure.requires_grad_(True)

                    grad_p_wall = self.compute_gradient(wall_pressure.unsqueeze(1), wall_points)
                    if grad_p_wall is not None:
                        grad_mag = torch.norm(grad_p_wall.squeeze(1), dim=1)
                        loss_wall_grad = torch.relu(0.1 - grad_mag.mean()).mean()

            # 3. 总压近似守恒约束
            kinetic_pressure = 0.5 * self.rho * torch.norm(u, dim=1) ** 2
            total_pressure = p + kinetic_pressure

            total_p_reshaped = total_pressure.unsqueeze(1)
            grad_total_p = self.compute_gradient(total_p_reshaped, x)

            loss_total_p = torch.tensor(0.0, device=p.device)
            if grad_total_p is not None:
                grad_total_mag = torch.norm(grad_total_p.squeeze(1), dim=1)
                loss_total_p = grad_total_mag.mean()

            # 加权组合
            loss = (0.3 * loss_dp_dx + 0.4 * loss_wall_grad + 0.3 * loss_total_p)
            return loss

        except Exception as e:
            logger.error(f"压力分布约束失败: {e}")
            return torch.tensor(self.epsilon, device=p.device, requires_grad=True)
#
    def _compute_numerical_gradient(self, f, x, eps=1e-4):
        """数值梯度计算（备选方案）"""
        batch_size = x.shape[0]
        dim = x.shape[1]
        grad = torch.zeros(batch_size, dim, device=x.device)

        for d in range(dim):
            # 创建扰动
            x_plus = x.clone()
            x_minus = x.clone()
            x_plus[:, d] += eps
            x_minus[:, d] -= eps

            # 计算中心差分
            # 注意：这里需要能够计算f在扰动点的值
            # 实际实现需要根据具体场景调整
            f_plus = torch.zeros_like(f)  # 需要替换为实际的函数值
            f_minus = torch.zeros_like(f)
            grad[:, d] = (f_plus - f_minus) / (2 * eps)

        return grad
#
    def _wss_physics_loss_global(self, wss, velocity, d_wall):
        """
        全局 WSS 物理损失（供分组调用）
        """
        try:
            # 1. 识别壁面点
            wall_threshold = self.wall_threshold_factor * self.L_char
            wall_mask = (d_wall < wall_threshold).float()
            wall_count = wall_mask.sum().item()

            if wall_count < 3:
                return torch.tensor(0.0, device=wss.device, requires_grad=True)

            # 2. 提取壁面点数据
            wall_indices = wall_mask.bool()
            wss_wall = wss[wall_indices]
            velocity_wall = velocity[wall_indices]

            # 3. 计算 WSS 大小
            wss_magnitude = torch.norm(wss_wall, dim=1)

            # 4. WSS 与速度的关系（正相关约束）
            velocity_magnitude = torch.norm(velocity_wall, dim=1)

            # 归一化
            wss_norm = (wss_magnitude - wss_magnitude.mean()) / (wss_magnitude.std() + self.epsilon)
            vel_norm = (velocity_magnitude - velocity_magnitude.mean()) / (velocity_magnitude.std() + self.epsilon)

            # 计算相关系数（应为正）
            correlation = (wss_norm * vel_norm).mean()
            correlation_loss = torch.relu(-correlation)  # 惩罚负相关

            # 5. WSS 方向约束（可根据需要注释掉）
            wss_direction = wss_wall / (torch.norm(wss_wall, dim=1, keepdim=True) + self.epsilon)
            velocity_direction = velocity_wall / (torch.norm(velocity_wall, dim=1, keepdim=True) + self.epsilon)
            cos_similarity = torch.sum(wss_direction * velocity_direction, dim=1)
            angle_loss = (cos_similarity.abs() - 0.5).abs().mean()  # 期望夹角约60度

            # 6. 组合损失
            loss = 0.5 * correlation_loss + 0.5 * angle_loss

            if loss.dim() != 0:
                loss = loss.mean()

            return loss

        except Exception as e:
            logger.error(f"WSS物理损失全局计算失败: {e}")
            return torch.tensor(self.epsilon, device=wss.device, requires_grad=True)

    def wss_physics_loss(self, wss, velocity, d_wall, geometry_id=None):
        """
        按几何体分组的 WSS 物理损失
        """
        if geometry_id is None:
            return self._wss_physics_loss_global(wss, velocity, d_wall)

        unique_ids = torch.unique(geometry_id)
        total_loss = 0.0
        valid_geoms = 0
        for gid in unique_ids:
            geom_mask = (geometry_id == gid)
            if geom_mask.sum() < 5:  # 跳过点数过少的几何体
                continue
            wss_geom = wss[geom_mask]
            vel_geom = velocity[geom_mask]
            d_wall_geom = d_wall[geom_mask]
            loss_geom = self._wss_physics_loss_global(wss_geom, vel_geom, d_wall_geom)
            total_loss += loss_geom
            valid_geoms += 1

        if valid_geoms == 0:
            return torch.tensor(0.0, device=wss.device)
        return total_loss / valid_geoms
#
    def wss_distribution_constraint(self,
                                    wss: torch.Tensor,
                                    xyz: torch.Tensor,
                                    area_ratio: torch.Tensor) -> torch.Tensor:
        """WSS分布约束"""
        try:
            # 计算WSS大小
            wss_magnitude = torch.norm(wss, dim=1)

            # WSS与面积比的相关系数（期望负相关）
            wss_norm = (wss_magnitude - wss_magnitude.mean()) / (wss_magnitude.std() + self.epsilon)
            area_norm = (area_ratio - area_ratio.mean()) / (area_ratio.std() + self.epsilon)

            correlation = (wss_norm * area_norm).mean()
            correlation_loss = torch.relu(correlation + 0.1)  # 允许轻微正相关

            # WSS沿流向平滑性
            smoothness_loss = torch.tensor(0.0, device=wss.device)
            x_coords = xyz[:, 0]
            sorted_indices = torch.argsort(x_coords)

            if sorted_indices.shape[0] > 10:
                wss_along_stream = wss_magnitude[sorted_indices]
                wss_diff = torch.diff(wss_along_stream)
                x_diff = torch.diff(x_coords[sorted_indices])

                valid_mask = x_diff.abs() > self.epsilon
                if valid_mask.any():
                    dwss_dx = wss_diff[valid_mask] / x_diff[valid_mask]
                    smoothness_loss = torch.relu(dwss_dx.abs() - 5.0).mean()

            loss = 0.7 * correlation_loss + 0.3 * smoothness_loss
            return loss

        except Exception as e:
            logger.error(f"WSS分布约束失败: {e}")
            return torch.tensor(self.epsilon, device=wss.device, requires_grad=True)

    def compute_basic_losses(self,
                             predictions: Dict[str, torch.Tensor],
                             inputs: Dict[str, torch.Tensor],
                             boundary_conditions: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        计算基础损失（包含所有原始损失项）

        确保包含所有原始损失类型：
        1. 连续性损失
        2. 动量损失（x, y, z三个方向）
        3. 速度边界损失
        4. 压力边界损失
        5. 流量控制损失
        6. 多截面流量控制损失
        7. 壁面速度损失
        8. 压力平滑性损失
        """
        try:
            # 提取数据
            extracted_inputs = self._extract_inputs(inputs)
            extracted_preds = self._extract_predictions(predictions)
            extracted_bc = self._extract_boundary_conditions(boundary_conditions)

            u_pred = extracted_preds['velocity']
            p_pred = extracted_preds['pressure']
            x = extracted_inputs['xyz']
            tsc_features = extracted_inputs['tsc_features']

            # 验证形状
            self._validate_shapes(u_pred, p_pred, x, tsc_features)

            # 提取TSC特征
            d_wall = tsc_features[:, 0]
            area_ratio = tsc_features[:, 1] if tsc_features.shape[1] > 1 else None

            # 初始化损失字典
            losses = {}

            # 1. 连续性损失
            losses['continuity'] = self.continuity_loss(u_pred, x)

            # 2. 动量损失（三个方向）
            losses['momentum_x'] = self.momentum_loss_component(u_pred, p_pred, x, 0)
            losses['momentum_y'] = self.momentum_loss_component(u_pred, p_pred, x, 1)
            losses['momentum_z'] = self.momentum_loss_component(u_pred, p_pred, x, 2)

            # 3. 速度边界损失
            if extracted_bc['inlet_mask'] is not None and extracted_bc['u_inlet'] is not None:
                losses['boundary_velocity'] = self.boundary_velocity_loss(
                    u_pred, extracted_bc['u_inlet'], extracted_bc['inlet_mask']
                )
            else:
                losses['boundary_velocity'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)

            # 4. 压力边界损失
            if extracted_bc['outlet_mask'] is not None:
                p_outlet = extracted_bc['p_outlet'] if extracted_bc['p_outlet'] is not None else torch.zeros_like(
                    p_pred)
                losses['boundary_pressure'] = self.boundary_pressure_loss(
                    p_pred, p_outlet, extracted_bc['outlet_mask']
                )
            else:
                losses['boundary_pressure'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)

            # 5. 流量控制损失（基础版本）
            if extracted_bc['flow_rate_target'] is not None:
                # 检查是否有截面掩码
                if extracted_bc['cross_section_masks'] is not None:
                    cross_section_masks = extracted_bc['cross_section_masks']
                    if isinstance(cross_section_masks, list) and len(cross_section_masks) > 0:
                        # 使用第一个掩码作为基础流量控制
                        mask = cross_section_masks[0]
                        if mask is not None:
                            losses['flow_rate'] = self.flow_rate_loss(
                                u_pred, extracted_bc['flow_rate_target'], mask
                            )
                        else:
                            losses['flow_rate'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
                    else:
                        losses['flow_rate'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
                else:
                    # 如果没有截面掩码，使用基础方法
                    losses['flow_rate'] = self._compute_flow_rate_loss(predictions, inputs, boundary_conditions)
            else:
                losses['flow_rate'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)

            # 6. 多截面流量控制损失（关键修复）
            if (extracted_bc['flow_rate_target'] is not None and
                    extracted_bc['cross_section_masks'] is not None):

                cross_section_masks = extracted_bc['cross_section_masks']

                # 确保是列表且不为空
                if isinstance(cross_section_masks, list) and len(cross_section_masks) > 0:
                    # 如果有多个截面，使用多截面方法
                    if len(cross_section_masks) > 1:
                        losses['flow_rate_multi'] = self.flow_rate_loss_multi_section(
                            u_pred, extracted_bc['flow_rate_target'], cross_section_masks
                        )
                    else:
                        # 只有一个截面，使用基础流量控制
                        mask = cross_section_masks[0]
                        if mask is not None:
                            losses['flow_rate_multi'] = self.flow_rate_loss(
                                u_pred, extracted_bc['flow_rate_target'], mask
                            )
                        else:
                            losses['flow_rate_multi'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
                else:
                    losses['flow_rate_multi'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)
            else:
                losses['flow_rate_multi'] = torch.tensor(0.0, device=u_pred.device, requires_grad=True)

            # 7. 壁面速度损失
            losses['wall_velocity'] = self.wall_velocity_loss(u_pred, d_wall)

            # 8. 压力平滑性损失
            losses['pressure_smoothness'] = self.pressure_smoothness_loss(p_pred, x)

            return losses

        except Exception as e:
            logger.error(f"基础损失计算失败: {e}")
            import traceback
            traceback.print_exc()

            # 返回最小的损失值，避免训练中断
            device = predictions[self.key_names['velocity']].device if 'velocity' in predictions else self.device
            base_loss = torch.tensor(self.epsilon, device=device, requires_grad=True)

            # 返回所有损失项的默认值
            return {
                'continuity': base_loss,
                'momentum_x': base_loss,
                'momentum_y': base_loss,
                'momentum_z': base_loss,
                'boundary_velocity': base_loss,
                'boundary_pressure': base_loss,
                'flow_rate': base_loss,
                'flow_rate_multi': base_loss,
                'wall_velocity': base_loss,
                'pressure_smoothness': base_loss
            }
#
    def compute_gradient_safe(self, f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """安全的梯度计算 - 确保梯度与输入连接"""
        batch_size = x.shape[0]
        device = x.device

        # 确保输入需要梯度
        if not x.requires_grad:
            x = x.requires_grad_(True)
        if not f.requires_grad:
            f = f.requires_grad_(True)

        # 保留梯度
        x.retain_grad()
        f.retain_grad()

        # 处理标量场
        if f.dim() == 1 or (f.dim() == 2 and f.shape[1] == 1):
            if f.dim() == 2 and f.shape[1] == 1:
                f = f.squeeze(1)

            # 创建与f的连接
            connection = f.sum() * 0.0

            try:
                # 计算梯度
                grad_f = torch.autograd.grad(
                    outputs=f,
                    inputs=x,
                    grad_outputs=torch.ones_like(f),
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]

                if grad_f is None:
                    # 创建有连接的零梯度
                    zero_grad = torch.zeros(batch_size, 3, device=device)
                    return zero_grad.unsqueeze(1) + connection

                # 确保梯度与计算图连接
                grad_f = grad_f + connection
                return grad_f.unsqueeze(1)  # [batch, 1, 3]

            except Exception as e:
                if self.debug_mode:
                    logger.warning(f"梯度计算异常: {e}")
                # 创建有连接的零梯度
                zero_grad = torch.zeros(batch_size, 1, 3, device=device)
                return zero_grad + connection

        else:  # 向量场
            f_dim = f.shape[1]
            grads = []

            # 创建与f的连接
            connection = f.sum() * 0.0

            for i in range(f_dim):
                f_i = f[:, i]

                try:
                    grad_i = torch.autograd.grad(
                        outputs=f_i,
                        inputs=x,
                        grad_outputs=torch.ones_like(f_i),
                        create_graph=True,
                        retain_graph=True,
                        allow_unused=True
                    )[0]

                    if grad_i is None:
                        grad_i = torch.zeros_like(x)

                    # 确保梯度与计算图连接
                    grad_i = grad_i + connection
                    grads.append(grad_i.unsqueeze(1))

                except Exception as e:
                    if self.debug_mode:
                        logger.warning(f"梯度分量{i}计算异常: {e}")
                    grad_i = torch.zeros_like(x) + connection
                    grads.append(grad_i.unsqueeze(1))

            return torch.cat(grads, dim=1)  # [batch, f_dim, 3]
#
    def compute_gradient(self, f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """梯度计算方法 - 使用安全版本"""
        return self.compute_gradient_safe(f, x)
#
    def _huber_loss(self, rel_error, delta=0.2):
        abs_error = torch.abs(rel_error)
        loss = torch.where(abs_error < delta,
                           0.5 * rel_error ** 2,
                           delta * (abs_error - 0.5 * delta))
        return loss.mean() if loss.dim() != 0 else loss
#

    def _extract_inputs(self, inputs: Dict) -> Dict:
        """
        提取输入数据，使用统一键名
        Args:
            inputs: 输入字典，可能包含多种键名
        Returns:
            统一键名的输入字典
        """
        extracted = {}

        # 1. 提取坐标（优先级：'xyz' > 'points'）
        if self.key_names['coordinates'] in inputs:
            extracted['xyz'] = inputs[self.key_names['coordinates']]
        elif 'points' in inputs:
            extracted['xyz'] = inputs['points']
        else:
            logger.error("无法提取坐标数据")
            raise ValueError(f"输入中必须包含'{self.key_names['coordinates']}'或'points'键")

        # 2. 提取几何参数（优先级：'lambda_params' > 'lambda'）
        if self.key_names['geometry_params'] in inputs:
            extracted['lambda_params'] = inputs[self.key_names['geometry_params']]
        elif 'lambda' in inputs:
            extracted['lambda_params'] = inputs['lambda']
        elif 'features' in inputs:
            # 从完整特征中提取
            features = inputs['features']
            extracted['xyz'] = features[:, :3]
            extracted['lambda_params'] = features[:, 3:7]
            extracted['tsc_features'] = features[:, 7:]
        else:
            # 尝试从其他可能键名提取
            for key in ['lambda', 'geom_params', 'geometry_params']:
                if key in inputs:
                    extracted['lambda_params'] = inputs[key]
                    break

        # 3. 提取TSC特征（优先级：'tsc_features' > 'tsc'）
        if self.key_names['tsc_features'] in inputs:
            extracted['tsc_features'] = inputs[self.key_names['tsc_features']]
        elif 'tsc' in inputs:
            extracted['tsc_features'] = inputs['tsc']
        elif 'features' in inputs and 'tsc_features' not in extracted:
            # 如果features已经提取，这里不需要再处理
            pass

        # 验证必要数据
        required_keys = ['xyz', 'tsc_features']
        for key in required_keys:
            if key not in extracted:
                logger.error(f"缺失必要数据: {key}")
                logger.error(f"可用键: {list(inputs.keys())}")
                raise ValueError(f"无法提取{key}，请检查输入数据")
        #
        # 提取几何体ID（如果存在）
        if 'geometry_id' in inputs:
            geom_ids = inputs['geometry_id']
            if isinstance(geom_ids, torch.Tensor):
                extracted['geometry_id'] = geom_ids
            else:
                # 如果是 numpy 数组，转换为张量
                try:
                    extracted['geometry_id'] = torch.as_tensor(geom_ids, device=self.device)
                except:
                    extracted['geometry_id'] = None
        else:
            extracted['geometry_id'] = None

        return extracted


    def _extract_predictions(self, predictions: Dict) -> Dict:
        """
        提取预测数据，使用统一键名

        Args:
            predictions: 预测字典

        Returns:
            统一键名的预测字典
        """
        extracted = {}

        # 提取速度
        if self.key_names['velocity'] in predictions:
            extracted['velocity'] = predictions[self.key_names['velocity']]
        elif 'u' in predictions:
            extracted['velocity'] = predictions['u']
        elif 'u_pred' in predictions:
            extracted['velocity'] = predictions['u_pred']
        else:
            logger.warning("未找到速度预测，尝试其他键名")
            for key in ['velocity', 'u', 'u_pred', 'vel']:
                if key in predictions:
                    extracted['velocity'] = predictions[key]
                    break

        # 提取压力
        if self.key_names['pressure'] in predictions:
            extracted['pressure'] = predictions[self.key_names['pressure']]
        elif 'p' in predictions:
            extracted['pressure'] = predictions['p']
        elif 'p_pred' in predictions:
            extracted['pressure'] = predictions['p_pred']
        else:
            logger.warning("未找到压力预测，尝试其他键名")
            for key in ['pressure', 'p', 'p_pred']:
                if key in predictions:
                    extracted['pressure'] = predictions[key]
                    break

        # 验证
        if 'velocity' not in extracted:
            logger.error("无法提取速度预测")
            raise ValueError("预测中必须包含速度数据")

        if 'pressure' not in extracted:
            logger.warning("未找到压力预测，创建零压力场")
            if 'velocity' in extracted:
                batch_size = extracted['velocity'].shape[0]
                extracted['pressure'] = torch.zeros(batch_size, device=extracted['velocity'].device)

        return extracted
#
    def _extract_boundary_conditions_with_areas(self, bc_dict: Dict, tsc_features: torch.Tensor) -> Dict:
        """
        提取边界条件和面积信息
        """
        extracted = self._extract_boundary_conditions(bc_dict)

        # 从TSC特征中提取面积比（特征索引1）
        if tsc_features is not None and tsc_features.shape[1] > 1:
            extracted['area_ratios'] = tsc_features[:, 1]  # A_r: 面积比

        # 为每个截面计算平均面积比
        if 'cross_section_masks' in extracted and extracted['cross_section_masks'] is not None:
            cross_section_masks = extracted['cross_section_masks']
            if isinstance(cross_section_masks, list) and tsc_features is not None:
                section_area_ratios = []
                for mask in cross_section_masks:
                    if mask is not None:
                        # 计算该截面上的平均面积比
                        mask_sum = mask.sum()
                        if mask_sum > 0:
                            mean_area_ratio = (tsc_features[:, 1] * mask).sum() / mask_sum
                            section_area_ratios.append(mean_area_ratio)
                        else:
                            section_area_ratios.append(None)
                    else:
                        section_area_ratios.append(None)
                extracted['section_area_ratios'] = section_area_ratios

        return extracted
#
    def _extract_boundary_conditions(self, bc_dict: Dict) -> Dict:
        """
        提取边界条件，确保键名和数据类型正确 - 修复版本
        """
        extracted = {}
#
        key_mapping = {
            'inlet_mask': ['inlet_mask', 'inlet', 'entrance_mask'],
            'outlet_mask': ['outlet_mask', 'outlet', 'exit_mask'],
            'wall_mask': ['wall_mask', 'wall', 'boundary_mask'],
            'u_inlet': ['u_inlet', 'inlet_velocity', 'u0'],
            'p_outlet': ['p_outlet', 'outlet_pressure', 'p0'],
            'p_inlet': ['p_inlet', 'inlet_pressure', 'p_in'],
            'flow_rate_target': ['flow_rate_target', 'target_flow', 'Q_target'],
            'cross_section_masks': ['cross_section_masks', 'section_masks', 'cross_sections'],
            'd_wall': ['d_wall', 'wall_distance', 'distance_to_wall'],
            # ========== 新增 ==========
            'u_in_mean': ['u_in_mean', 'inlet_mean_velocity', 'U_mean'],  # 添加 u_in_mean 映射
            'p_inlet_target': ['p_inlet_target', 'inlet_pressure_target']   # 新增
            # ==========================
        }
#
        # 提取每个边界条件
        for target_key, possible_keys in key_mapping.items():
            extracted[target_key] = None

            # 尝试每个可能的键名
            for key in possible_keys:
                if key in bc_dict:
                    value = bc_dict[key]

                    # 特殊处理cross_section_masks（可能是张量列表）
                    if target_key == 'cross_section_masks':
                        if isinstance(value, list):
                            # 确保列表中的每个元素都是张量
                            masks = []
                            for mask in value:
                                if isinstance(mask, torch.Tensor):
                                    masks.append(mask)
                                elif mask is not None:
                                    try:
                                        masks.append(torch.as_tensor(mask, dtype=torch.float32))
                                    except Exception as e:
                                        if self.debug_mode:
                                            logger.warning(f"截面掩码转换失败: {e}")
                                        continue
                            if masks:
                                extracted[target_key] = masks
                        else:
                            # 单个张量，包装成列表
                            if isinstance(value, torch.Tensor):
                                extracted[target_key] = [value]
                            elif value is not None:
                                try:
                                    extracted[target_key] = [torch.as_tensor(value, dtype=torch.float32)]
                                except Exception as e:
                                    if self.debug_mode:
                                        logger.warning(f"截面掩码转换失败: {e}")
                        break

                    # 其他边界条件
                    elif value is not None:
                        # 如果已经是张量，直接使用
                        if isinstance(value, torch.Tensor):
                            extracted[target_key] = value
                            break
                        # 如果是标量或列表，尝试转换
                        else:
                            try:
                                # 对于标量
                                if np.isscalar(value):
                                    extracted[target_key] = torch.tensor(value, dtype=torch.float32)
                                # 对于列表/数组
                                else:
                                    extracted[target_key] = torch.as_tensor(value, dtype=torch.float32)
                                break
                            except Exception as e:
                                if self.debug_mode:
                                    logger.warning(f"边界条件{key}转换失败: {e}")
                                continue

        return extracted
#
    def compute_velocity_gradient_tensor(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        计算速度梯度张量 ∇u

        Args:
            u: 速度场 [batch, 3]
            x: 坐标 [batch, 3]

        Returns:
            速度梯度张量 [batch, 3, 3]
        """
        return self.compute_gradient(u, x)  # [batch, 3, 3]
#
    def compute_divergence(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        散度计算方法 - 确保梯度计算正确
        """
        try:
            # 确保输入需要梯度
            if not x.requires_grad:
                x = x.requires_grad_(True)
            if not u.requires_grad:
                u = u.requires_grad_(True)

            # 使用更安全的梯度计算
            batch_size = u.shape[0]
            device = u.device

            # 创建一个有计算图连接的基础张量
            base_connection = u.sum() * 0.0

            # 计算速度梯度
            grad_u = self.compute_velocity_gradient_tensor(u, x)  # [batch, 3, 3]

            # 检查梯度是否存在
            if grad_u is None:
                logger.warning("grad_u is None in compute_divergence")
                # 创建有计算图连接的零散度
                zero_div = torch.zeros(batch_size, device=device)
                return zero_div + base_connection

            # 取对角线元素的和
            divergence = grad_u[:, 0, 0] + grad_u[:, 1, 1] + grad_u[:, 2, 2]

            # 确保与计算图连接
            divergence = divergence + base_connection

            return divergence

        except Exception as e:
            logger.error(f"散度计算失败: {e}")
            # 返回有计算图连接的零散度
            zero_div = torch.zeros(u.shape[0], device=u.device)
            base_connection = u.sum() * 0.0
            return zero_div + base_connection
#
    def compute_vorticity(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        计算涡量 ω = ∇ × u

        Args:
            u: 速度场 [batch, 3]
            x: 坐标 [batch, 3]

        Returns:
            涡量 [batch, 3]
        """
        try:
            grad_u = self.compute_velocity_gradient_tensor(u, x)  # [batch, 3, 3]

            # 涡量分量
            omega_x = grad_u[:, 2, 1] - grad_u[:, 1, 2]  # ∂w/∂y - ∂v/∂z
            omega_y = grad_u[:, 0, 2] - grad_u[:, 2, 0]  # ∂u/∂z - ∂w/∂x
            omega_z = grad_u[:, 1, 0] - grad_u[:, 0, 1]  # ∂v/∂x - ∂u/∂y

            vorticity = torch.stack([omega_x, omega_y, omega_z], dim=1)  # [batch, 3]

            return vorticity

        except Exception as e:
            logger.error(f"涡量计算失败: {e}")
            return torch.zeros(u.shape[0], 3, device=u.device, requires_grad=True)

    def compute_laplacian(self, f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        直接计算拉普拉斯算子 ∇²f = ∂²f/∂x² + ∂²f/∂y² + ∂²f/∂z²
        使用自动微分直接计算二阶导数

        Args:
            f: 标量或向量场
            x: 坐标 [batch, 3]

        Returns:
            拉普拉斯算子
        """
        try:
            if f.dim() == 1 or (f.dim() == 2 and f.shape[1] == 1):  # 标量场
                if f.dim() == 2 and f.shape[1] == 1:
                    f = f.squeeze(1)

                # 计算一阶梯度
                grad_f = self.compute_gradient(f.unsqueeze(1), x).squeeze(1)  # [batch, 3]

                # 对每个空间方向计算二阶导数
                laplacian = torch.zeros_like(f)
                for d in range(3):
                    # 计算 ∂²f/∂x_d²
                    grad_component = grad_f[:, d]
                    grad2 = self.compute_gradient(grad_component.unsqueeze(1), x)  # [batch, 1, 3]

                    if grad2 is not None:
                        # 只取第d个方向的二阶导数
                        laplacian += grad2[:, 0, d]
                    else:
                        # 如果二阶导数为None，忽略该分量
                        pass

                return laplacian

            else:  # 向量场，对每个分量分别计算
                f_dim = f.shape[1]
                laplacians = []

                for i in range(f_dim):
                    f_i = f[:, i:i + 1]  # [batch, 1]
                    laplacian_i = self.compute_laplacian(f_i.squeeze(1), x)  # [batch]
                    laplacians.append(laplacian_i.unsqueeze(1))

                return torch.cat(laplacians, dim=1)  # [batch, f_dim]

        except Exception as e:
            logger.error(f"拉普拉斯计算失败: {e}")
            if f.dim() == 1 or (f.dim() == 2 and f.shape[1] == 1):
                return torch.zeros_like(f) if f.dim() == 1 else torch.zeros(f.shape[0], device=f.device)
            else:
                return torch.zeros_like(f)
#
    def continuity_loss(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """连续性方程损失 """
        try:
            # 确保需要梯度
            if not x.requires_grad:
                x = x.requires_grad_(True)
            if not u.requires_grad:
                u = u.requires_grad_(True)

            # 保留u的梯度
            u.retain_grad()

            # 计算散度
            divergence = self.compute_divergence(u, x)

            if divergence is None or torch.isnan(divergence).any():
                # 散度计算失败
                return torch.tensor(0.1, device=u.device, requires_grad=True)

            # 计算损失
            loss = (divergence ** 2).mean()

            # 确保返回标量
            if loss.dim() != 0:
                loss = loss.mean()

            if self.debug_mode:
                logger.info(f"连续性损失: {loss.item():.3e}, 平均|∇·u|: {divergence.abs().mean().item():.3e}")

            return loss

        except Exception as e:
            logger.warning(f"连续性损失计算失败: {e}")
            return torch.tensor(0.1, device=u.device, requires_grad=True)
#
    def momentum_loss_component(self, u: torch.Tensor, p: torch.Tensor,
                                x: torch.Tensor, component: int) -> torch.Tensor:
        try:
            batch_size = u.shape[0]
            device = u.device
            std = self.coord_std.to(device)  # [3]

            # 确保输入需要梯度
            if not x.requires_grad:
                x = x.requires_grad_(True)
            if not u.requires_grad:
                u = u.requires_grad_(True)
            if not p.requires_grad:
                p = p.requires_grad_(True)

            # 1. 速度梯度（归一化坐标） -> 物理梯度
            grad_u_norm = self.compute_velocity_gradient_tensor(u, x)  # [batch,3,3]
            grad_u_phys = grad_u_norm / std.view(1, 1, 3)  # [batch,3,3]

            # 2. 对流项 (u·∇)u_i
            convective = torch.zeros(batch_size, device=device)
            for j in range(3):
                convective += u[:, j] * grad_u_phys[:, component, j]  # m/s²

            # 3. 压力梯度项 (1/ρ)∇p
            p_reshaped = p.unsqueeze(1) if p.dim() == 1 else p  # [batch,1]
            grad_p_norm = self.compute_gradient(p_reshaped, x)  # [batch,1,3]
            grad_p_norm = grad_p_norm.squeeze(1)  # [batch,3]
            grad_p_phys = grad_p_norm / std  # 物理压力梯度 Pa/m
            pressure_grad = grad_p_phys[:, component] / self.rho  # (1/ρ)∇p, m/s²

            # 4. 粘性项 ν∇²u_i
            laplacian_u_norm = self.compute_laplacian(u, x)  # [batch,3] 归一化拉普拉斯
            # 物理拉普拉斯需要除以 std[component]^2
            laplacian_phys = laplacian_u_norm[:, component] / (std[component] ** 2)
            viscous = self.nu * laplacian_phys  # m/s²

            # 5. NS方程残差（物理单位）
            residual = convective + pressure_grad - viscous

            # 6. 损失（均方误差）
            loss = (residual ** 2).mean()
            loss = torch.clamp(loss, min=self.epsilon, max=10.0)

            return loss

        except Exception as e:
            logger.warning(f"动量损失分量{component}计算失败: {e}")
            return torch.tensor(0.1, device=u.device, requires_grad=True)
#
    def boundary_velocity_loss(self, u_pred: torch.Tensor, u_true: torch.Tensor,
                               mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        速度边界条件损失
        """
        if u_pred is None or u_true is None:
            device = u_pred.device if u_pred is not None else 'cpu'
            return torch.tensor(0.0, device=device, requires_grad=True)

        try:
            # 调试：检查形状
            logger.debug(f"boundary_velocity_loss: u_pred shape={u_pred.shape}, u_true shape={u_true.shape}, "
                         f"mask shape={mask.shape if mask is not None else 'None'}")

            # 如果形状不匹配，调整
            if mask is not None and mask.shape[0] != u_pred.shape[0]:
                logger.warning(f"边界掩码形状不匹配: mask={mask.shape}, u_pred={u_pred.shape}")
                # 如果可能，调整掩码大小
                if mask.shape[0] > u_pred.shape[0]:
                    mask = mask[:u_pred.shape[0]]
                else:
                    mask = torch.zeros(u_pred.shape[0], device=u_pred.device)

            # 计算误差
            error = u_pred - u_true

            # 应用掩码
            if mask is not None:
                # 确保掩码是正确形状
                if mask.dim() == 1:
                    mask_3d = mask.unsqueeze(-1).expand_as(error)
                else:
                    mask_3d = mask

                error = error * mask_3d

            # 计算损失
            loss = (error ** 2).mean()

            # 确保返回标量
            if loss.dim() != 0:
                loss = loss.mean()

            return loss

        except Exception as e:
            logger.error(f"速度边界损失计算失败: {e}")
            device = u_pred.device if u_pred is not None else 'cpu'
            return torch.tensor(self.epsilon, device=device, requires_grad=True)
#
    def boundary_pressure_loss(self, p_pred: torch.Tensor, p_true: torch.Tensor,
                               mask: Optional[torch.Tensor] = None,
                               inlet_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        压力边界条件损失
        """
        if p_pred is None or mask is None:
            device = p_pred.device if p_pred is not None else 'cpu'
            return torch.tensor(0.0, device=device, requires_grad=True)

        try:
            # 确保p_pred是正确形状
            if p_pred.dim() > 1 and p_pred.shape[1] == 1:
                p_pred = p_pred.squeeze(1)

            # 计算掩码内点的数量
            mask_sum = mask.sum()
            if mask_sum < 1:
                return torch.tensor(0.0, device=p_pred.device, requires_grad=True)

            # 使用特征压力进行归一化
            p_norm = self.P_char  # ρ * U²
            epsilon = 1e-8

            # 归一化压力
            p_pred_norm = p_pred / (p_norm + epsilon)

            if p_true is not None:
                # 归一化真实压力
                p_true_norm = p_true / (p_norm + epsilon)
                error = p_pred_norm - p_true_norm
            else:
                # 如果没有真实压力，假设目标压力为0
                error = p_pred_norm

            # 应用掩码
            error_masked = error * mask

            # 计算均方误差
            loss = (error_masked ** 2).sum() / (mask_sum + epsilon)

            # 数值稳定性 - 显著降低上限
            loss = torch.clamp(loss, min=self.epsilon, max=1.0)

            if self.debug_mode:
                logger.debug(f"压力边界损失: {loss.item():.6e}, 有效点: {mask_sum.item()}")

            return loss

        except Exception as e:
            logger.error(f"压力边界损失计算失败: {e}")
            device = p_pred.device if p_pred is not None else 'cpu'
            return torch.tensor(self.epsilon, device=device, requires_grad=True)
#
    def flow_rate_loss(self, u: torch.Tensor, target_flow_rate: float,
                       cross_section_mask: torch.Tensor) -> torch.Tensor:
        """
        流量控制损失
        """
        if cross_section_mask is None:
            return torch.tensor(0.0, device=u.device, requires_grad=True)

        try:
            # 检查形状匹配
            if cross_section_mask.shape[0] != u.shape[0]:
                logger.warning(f"流量控制损失: 掩码形状{tuple(cross_section_mask.shape)}与速度形状{tuple(u.shape)}不匹配")

                # 尝试截断或选择掩码
                if cross_section_mask.shape[0] > u.shape[0]:
                    # 掩码更大，取前u.shape[0]个
                    cross_section_mask = cross_section_mask[:u.shape[0]]
                else:
                    # 掩码更小，无法匹配，返回0损失
                    return torch.tensor(0.0, device=u.device, requires_grad=True)

            # 检查截面掩码的有效性
            mask_sum = cross_section_mask.sum()
            if mask_sum < 5:  # 至少需要5个点
                return torch.tensor(0.0, device=u.device, requires_grad=True)

            # 计算轴向速度（沿x方向）
            u_axial = u[:, 0]

            # 计算截面上的平均速度
            u_mean = (u_axial * cross_section_mask).sum() / mask_sum

            # 计算参考面积（基于特征长度）
            area_ref = math.pi * (self.L_char / 2) ** 2  # 圆形截面面积

            # 计算预测流量
            predicted_flow_rate = u_mean * area_ref

            # 处理不同的目标流量情况
            if abs(target_flow_rate) < 1e-12:
                # 目标流量为零，惩罚任何非零流量
                loss = (predicted_flow_rate / (self.U_char + self.epsilon)) ** 2
            else:
                # 使用相对误差
                relative_error = (predicted_flow_rate - target_flow_rate) / (abs(target_flow_rate) + self.epsilon)

                # Huber损失，对大误差更鲁棒
                delta = 1.0  # Huber阈值
                if relative_error.abs() < delta:
                    loss = 0.5 * relative_error ** 2
                else:
                    loss = delta * (relative_error.abs() - 0.5 * delta)

            # 数值稳定性
            loss = torch.clamp(loss, min=self.epsilon, max=100.0)

            # 确保返回标量
            if loss.dim() != 0:
                loss = loss.mean()

            if self.debug_mode and loss.item() > 0:
                logger.debug(f"流量控制损失: {loss.item():.6e}")
                logger.debug(f"  截面有效点数: {mask_sum.item()}")
                logger.debug(f"  平均轴向速度: {u_mean.item():.6f} m/s")
                logger.debug(f"  预测流量: {predicted_flow_rate.item():.6e} m³/s")
                logger.debug(f"  目标流量: {target_flow_rate:.6e} m³/s")

            return loss

        except Exception as e:
            logger.error(f"流量控制损失计算失败: {e}")
            return torch.tensor(self.epsilon, device=u.device, requires_grad=True)
#
    def _wall_velocity_loss_global(self, u_pred, d_wall, wall_threshold=0.1):
        wall_mask = (d_wall < wall_threshold).float()
        if wall_mask.sum() < 5:
            return torch.tensor(0.0, device=u_pred.device, requires_grad=True)
        wall_vel = u_pred[wall_mask.bool()]
        with torch.no_grad():
            vel_mag = torch.norm(wall_vel, dim=1)
#            logger.info(f"Wall velocity magnitude: mean={vel_mag.mean():.4e}, max={vel_mag.max():.4e}")
        loss = (wall_vel ** 2).mean()
        return loss
#
    def wall_velocity_loss(self, u_pred, d_wall, geometry_id=None, wall_threshold=0.1):
        """
        按几何体分组的壁面速度损失
        """
        if geometry_id is None:
            return self._wall_velocity_loss_global(u_pred, d_wall, wall_threshold)

        unique_ids = torch.unique(geometry_id)
        total_loss = 0.0
        valid_geoms = 0
        for gid in unique_ids:
            geom_mask = (geometry_id == gid)
            u_geom = u_pred[geom_mask]
            d_wall_geom = d_wall[geom_mask]
            loss_geom = self._wall_velocity_loss_global(u_geom, d_wall_geom, wall_threshold)
            total_loss += loss_geom
            valid_geoms += 1
        if valid_geoms == 0:
            return torch.tensor(0.0, device=u_pred.device)
        return total_loss / valid_geoms
#
    def pressure_smoothness_loss(self, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        压力平滑性损失 - 使用归一化压力
        """
        try:
            # 归一化压力
            p_norm = self.P_char  # ρ * U²
            epsilon = 1e-8

            # 确保p是正确形状并归一化
            if p.dim() == 1:
                p_norm_value = p / (p_norm + epsilon)
                p_reshaped = p_norm_value.unsqueeze(1)
            else:
                p_norm_value = p / (p_norm + epsilon)
                p_reshaped = p_norm_value

            # 计算压力梯度
            grad_p = self.compute_gradient(p_reshaped, x)  # [batch, 1, 3] 或 [batch, 3]

            # 计算压力梯度的幅度
            if grad_p.dim() == 3:
                grad_magnitude = torch.norm(grad_p.squeeze(1), dim=1)
            else:
                grad_magnitude = torch.norm(grad_p, dim=1)

            # 损失：压力梯度应该平滑变化
            # 使用相对梯度，避免值过大
            p_mean = p_norm_value.abs().mean() + epsilon
            relative_grad = grad_magnitude / p_mean

            # 使用对数形式的损失，对小变化更敏感
            loss = torch.log(1.0 + relative_grad ** 2).mean()

            # 数值稳定性
            loss = torch.clamp(loss, min=self.epsilon, max=10.0)

            if self.debug_mode:
                logger.debug(f"压力平滑损失: {loss.item():.6e}, 平均|∇p|: {grad_magnitude.mean().item():.6e}")
                logger.debug(f"  压力范围: [{p.min().item():.3f}, {p.max().item():.3f}] Pa")
                logger.debug(f"  归一化压力范围: [{p_norm_value.min().item():.3f}, {p_norm_value.max().item():.3f}]")

            return loss

        except Exception as e:
            logger.error(f"压力平滑损失计算失败: {e}")
            return torch.tensor(self.epsilon, device=p.device, requires_grad=True)
#
    def _validate_shapes(self, u_pred, p_pred, x, tsc_features):
        """验证数据形状"""
        assert u_pred.shape[1] == 3, f"速度场形状错误: {u_pred.shape}"
        assert x.shape[1] == 3, f"坐标形状错误: {x.shape}"
        assert tsc_features.shape[1] == 14, f"TSC特征维度错误: {tsc_features.shape}"

        batch_size = u_pred.shape[0]
        assert x.shape[0] == batch_size, "坐标与速度批大小不匹配"
        assert tsc_features.shape[0] == batch_size, "TSC特征与速度批大小不匹配"

        if self.debug_mode:
            logger.info(f"数据形状验证通过:")
            logger.info(f"  速度: {u_pred.shape}")
            logger.info(f"  压力: {p_pred.shape}")
            logger.info(f"  坐标: {x.shape}")
            logger.info(f"  TSC特征: {tsc_features.shape}")
#
    def _validate_losses(self, losses: Dict[str, torch.Tensor]):
        """验证损失值是否合理 - 修复版本"""
        for key, loss in losses.items():
            if isinstance(loss, torch.Tensor):
                # 检查是否为标量
                if loss.dim() == 0 or (loss.dim() == 1 and loss.shape[0] == 1):
                    # 标量张量，可以安全转换
                    try:
                        loss_val = loss.item()
                    except Exception:
                        # 如果item失败，使用默认值
                        loss_val = self.epsilon
                else:
                    # 非标量张量，取平均值
                    try:
                        loss_val = loss.mean().item()
                    except Exception:
                        loss_val = self.epsilon

                # 检查NaN或Inf
                if math.isnan(loss_val) or math.isinf(loss_val):
                    logger.error(f"损失分量 {key} 包含 NaN 或 Inf: {loss_val}")
                    # 创建一个新的有计算图的损失
                    device = loss.device
                    losses[key] = torch.tensor(self.epsilon, device=device, requires_grad=True)

    def _record_loss_history(self, losses: Dict[str, torch.Tensor]):
        """记录损失历史 """
        loss_dict = {}
        for key, loss in losses.items():
            if isinstance(loss, torch.Tensor):
                # 安全获取标量值，不破坏计算图
                try:
                    if loss.dim() == 0 or (loss.dim() == 1 and loss.shape[0] == 1):
                        loss_dict[key] = loss.item()
                    else:
                        loss_dict[key] = loss.mean().item()
                except Exception:
                    loss_dict[key] = 0.0
            else:
                loss_dict[key] = loss

        self.loss_history.append(loss_dict)
        self.epoch_counter += 1

        # 定期打印摘要
        if self.debug_mode or (self.epoch_counter % 10 == 0):
            logger.info(f"\nLoss computation step {self.epoch_counter} 损失摘要:")
            logger.info("-" * 50)
            for key, loss_val in loss_dict.items():
                weight = self.loss_weights.get(key, 1.0)
                weighted_val = loss_val * weight
                logger.info(f"  {key:20s}: {loss_val:10.3e} (权重: {weight:.3f})")
            logger.info("-" * 50)
#
    def _print_training_summary(self, losses: Dict[str, torch.Tensor]):
        """打印训练摘要"""
        logger.info(f"\nEpoch {self.epoch_counter} 训练摘要:")
        logger.info("-" * 60)

        # 损失分量（确保显示非负值）
        logger.info("损失分量:")
        for key, loss in losses.items():
            if isinstance(loss, torch.Tensor):
                # 使用safe_item
                loss_val = max(0.0, safe_item(loss))
            else:
                loss_val = max(0.0, loss)

            weight = self.loss_weights.get(key, 1.0)
            weighted_val = loss_val * weight
            logger.info(f"  {key:20s}: {loss_val:10.3e} (weight: {weight:.3f}, weighted: {weighted_val:.3e})")

        logger.info("-" * 60)

    def enable_debug_mode(self, enabled: bool = True):
        """启用调试模式"""
        self.debug_mode = enabled
        if enabled:
            logger.info("PINN损失调试模式已启用")

    def disable_debug_mode(self):
        """禁用调试模式"""
        self.debug_mode = False
        logger.info("PINN损失调试模式已禁用")

    def get_loss_statistics(self) -> Dict[str, float]:
        """获取损失统计信息"""
        if not self.loss_history:
            return {}

        stats = {}
        for key in self.loss_history[0].keys():
            if key != 'total':
                values = [h[key] for h in self.loss_history if key in h]
                if values:
                    stats[f'{key}_mean'] = np.mean(values)
                    stats[f'{key}_std'] = np.std(values)
                    stats[f'{key}_min'] = np.min(values)
                    stats[f'{key}_max'] = np.max(values)

        return stats

    def get_loss_history(self) -> List[Dict[str, float]]:
        """获取损失历史"""
        return self.loss_history.copy()

    def get_epoch_counter(self) -> int:
        """获取当前epoch计数"""
        return self.epoch_counter

    def save_loss_history(self, filepath: str):
        """保存损失历史到文件"""
        import json
        try:
            with open(filepath, 'w') as f:
                json.dump(self.loss_history, f, indent=2)
            logger.info(f"损失历史已保存到: {filepath}")
        except Exception as e:
            logger.error(f"保存损失历史失败: {e}")

    def reset(self):
        """重置损失计算器"""
        self.loss_history = []
        self.epoch_counter = 0
        logger.info("PINN损失计算器已重置")


if __name__ == "__main__":
    print("Hello ,World!")
