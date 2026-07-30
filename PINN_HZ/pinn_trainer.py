# pinn_trainer.py
"""
PINN训练器模块 - 实现完整的训练循环、验证、自适应权重调整及结果自动保存
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
import time
import logging
from typing import Dict, List, Tuple, Optional, Any
import json
import matplotlib.pyplot as plt
from datetime import datetime
from pinn_network import MultiCasePINN, MultiCaseWidePINN
from pinn_loss import PINNLoss
from pinn_data import PINNDataLoader
import os
import yaml

logger = logging.getLogger(__name__)

# 加载配置 - 添加容错机制
def load_config(config_path: str = "config_pinn.yaml"):
    """加载配置文件"""
    if not os.path.exists(config_path):
        logger.warning(f"配置文件 {config_path} 不存在，创建默认配置")
        create_default_config(config_path)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

CONFIG = load_config()


class AdaptiveWeightManager:
    """
    自适应权重管理器 - 论文中提到的损失权重调整策略
    """
    def __init__(self,
                 initial_weights: Dict[str, float],
                 update_frequency: int = 1000,
                 alpha: float = 0.9):
        self.initial_weights = initial_weights
        self.current_weights = initial_weights.copy()
        self.update_frequency = update_frequency
        self.alpha = alpha
        self.loss_history = {key: [] for key in initial_weights.keys()}
        self.step_count = 0
        self.moving_averages = {key: 0.0 for key in initial_weights.keys()}

    def update_weights(self, losses: Dict[str, float]) -> Dict[str, float]:
        self.step_count += 1
        for key, loss in losses.items():
            if key in self.loss_history:
                self.loss_history[key].append(loss)
                if self.moving_averages[key] == 0:
                    self.moving_averages[key] = loss
                else:
                    self.moving_averages[key] = (
                            self.alpha * self.moving_averages[key] +
                            (1 - self.alpha) * loss
                    )
        if self.step_count % self.update_frequency == 0:
            self._calculate_new_weights()
        return self.current_weights

    def _calculate_new_weights(self):
        avg_losses = {}
        for key, ma in self.moving_averages.items():
            avg_losses[key] = ma if ma > 0 else 1e-8
        inverse_losses = {}
        for key, loss in avg_losses.items():
            inverse_losses[key] = 1.0 / loss
        total_inverse = sum(inverse_losses.values())
        if total_inverse > 0:
            for key in self.current_weights.keys():
                if key in inverse_losses:
                    self.current_weights[key] = inverse_losses[key] / total_inverse
        logger.debug(f"更新权重: {self.current_weights}")

    def reset(self):
        self.loss_history = {key: [] for key in self.initial_weights.keys()}
        self.moving_averages = {key: 0.0 for key in self.initial_weights.keys()}
        self.step_count = 0
        self.current_weights = self.initial_weights.copy()


class PINNTrainer:
    """
    PINN训练器 - 实现完整的训练流程，并自动保存每个几何体的预测结果
    """

    def __init__(self,
                 model: nn.Module,
                 loss_calculator: PINNLoss,
                 train_loader: PINNDataLoader,
                 val_loader: PINNDataLoader,
                 boundary_conditions: Dict[str, torch.Tensor],
                 output_dir: str = "pinn_training",
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 key_names: Optional[Dict[str, str]] = None,
                 debug_mode: bool = False,
                 config: Optional[Dict] = None,
                 geometry_names: Optional[List[str]] = None):
        """
        初始化训练器
        Args:
            model: PINN模型
            loss_calculator: 损失计算器
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            boundary_conditions: 边界条件（已废弃，保留为兼容）
            output_dir: 输出目录
            device: 计算设备
            key_names: 键名映射
            debug_mode: 调试模式
            config: 配置字典
            geometry_names: 几何体名称列表（与geometry_id顺序一致）
        """
        self.model = model.to(device)
        self.loss_calculator = loss_calculator
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.boundary_conditions = boundary_conditions
        self.device = device
        self.output_dir = Path(output_dir)
        self.config = config or {}
        self.geometry_names = geometry_names or self.config.get('geometry_names', [])
        if not self.geometry_names:
            self.geometry_names = ['unknown_geometry']

        self.debug_mode = debug_mode
        self.key_names = key_names or getattr(model, 'key_names', {
            'coordinates': 'xyz',
            'geometry_params': 'lambda_params',
            'tsc_features': 'tsc_features',
            'velocity': 'velocity',
            'pressure': 'pressure'
        })

        # 创建输出目录
        self.output_dir.mkdir(exist_ok=True)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.log_dir = self.output_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)

        # 新增：用于保存预测结果的目录
        self.results_dir = self.output_dir.parent / "results"
        self.data_dir = self.output_dir.parent / "data"
        self.results_dir.mkdir(exist_ok=True)
        self.data_dir.mkdir(exist_ok=True)

        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=1e-4,
            betas=(0.9, 0.999)
        )

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.9,
            patience=2000,
            min_lr=1e-6
        )

        # 自适应权重管理器
        initial_weights = loss_calculator.loss_weights.copy()
        self.weight_manager = AdaptiveWeightManager(
            initial_weights=initial_weights,
            update_frequency=1000,
            alpha=0.9
        )

        # 训练状态
        self.current_epoch = 0
        self.current_step = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.training_start_time = None

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_loss_components': [],
            'val_loss_components': [],
            'learning_rates': [],
            'weights_history': []
        }
        loss_keys = list(loss_calculator.loss_weights.keys())
        for key in loss_keys:
            self.history[f'train_{key}'] = []
            self.history[f'val_{key}'] = []

        self.validation_freq = None

        self.p_target = CONFIG['boundary_conditions']['p_inlet']

        # 保存一个固定的验证批次（从训练集取第一个批次）
        try:
            self.validation_batch = next(iter(train_loader))
        except StopIteration:
            self.validation_batch = None
            logger.warning("无法获取验证批次，梯度验证将跳过")

        logger.info(f"PINN训练器初始化完成")
        logger.info(f"  设备: {device}")
        logger.info(f"  输出目录: {output_dir}")
        logger.info(f"  几何体列表: {self.geometry_names}")
        logger.info(f"  参数数量: {sum(p.numel() for p in self.model.parameters()):,}")

    def _extract_inputs(self, batch_data: Dict) -> Dict:
        """
        从批次数据中提取输入，返回包含 xyz, lambda_params, tsc_features, geometry_id 的字典
        """
        extracted = {}

        # 提取坐标
        if self.key_names['coordinates'] in batch_data:
            extracted['xyz'] = batch_data[self.key_names['coordinates']]
        elif 'xyz' in batch_data:
            extracted['xyz'] = batch_data['xyz']
        elif 'points' in batch_data:
            extracted['xyz'] = batch_data['points']
        else:
            raise KeyError("无法提取坐标数据")

        # 提取几何参数
        if self.key_names['geometry_params'] in batch_data:
            extracted['lambda_params'] = batch_data[self.key_names['geometry_params']]
        elif 'lambda_params' in batch_data:
            extracted['lambda_params'] = batch_data['lambda_params']
        elif 'lambda' in batch_data:
            extracted['lambda_params'] = batch_data['lambda']
        else:
            # 默认值
            extracted['lambda_params'] = torch.ones((extracted['xyz'].shape[0], 4), device=extracted['xyz'].device)

        # 提取 TSC 特征
        if self.key_names['tsc_features'] in batch_data:
            extracted['tsc_features'] = batch_data[self.key_names['tsc_features']]
        elif 'tsc_features' in batch_data:
            extracted['tsc_features'] = batch_data['tsc_features']
        elif 'tsc' in batch_data:
            extracted['tsc_features'] = batch_data['tsc']
        else:
            raise KeyError("无法提取 TSC 特征")

        # 提取几何体 ID
        if 'geometry_id' in batch_data:
            extracted['geometry_id'] = batch_data['geometry_id']
        else:
            extracted['geometry_id'] = None

        return extracted

    def train_step(self, batch_data):
        self.model.train()

        # 提取输入（现在返回字典，包含 geometry_id）
        inputs = self._extract_inputs(batch_data)

        # 获取 xyz, lambda_params, tsc_features（用于模型前向）
        xyz = inputs[self.key_names['coordinates']]
        lambda_params = inputs[self.key_names['geometry_params']]
        tsc_features = inputs[self.key_names['tsc_features']]

        if not xyz.requires_grad:
            xyz = xyz.requires_grad_(True)

        # 前向传播
        predictions = self.model(xyz, lambda_params, tsc_features, compute_wss=True)

        # 如果模型没有返回 wss，则补零
        if 'wss' not in predictions:
            predictions['wss'] = torch.zeros_like(predictions[self.key_names['velocity']])
            predictions['wss_magnitude'] = torch.zeros(xyz.shape[0], device=xyz.device)

        # 获取边界条件
        batch_boundary_conditions = batch_data.get('boundary_conditions', {})

        # 计算损失（inputs 字典已包含 geometry_id）
        losses = self.loss_calculator.compute_total_loss(
            predictions=predictions,
            inputs=inputs,  # 传递字典，包含 geometry_id
            boundary_conditions=batch_boundary_conditions
        )

        total_loss = losses['total']
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return total_loss.item(), losses

    def validate(self):
        """验证步骤"""
        self.model.eval()
        total_loss = 0.0
        total_components = {}
        total_val_samples = 0
        geometry_wss_val = {}  # 验证集的分组WSS统计

        with torch.no_grad():
            for batch_data in self.val_loader:
                # 提取输入字典
                inputs_dict = self._extract_inputs(batch_data)
                xyz = inputs_dict[self.key_names['coordinates']]
                lambda_params = inputs_dict[self.key_names['geometry_params']]
                tsc_features = inputs_dict[self.key_names['tsc_features']]
                current_batch_size = xyz.shape[0]
                total_val_samples += current_batch_size

                predictions = self.model(xyz, lambda_params, tsc_features, compute_wss=False)
                batch_boundary_conditions = batch_data.get('boundary_conditions', {})

                losses = self.loss_calculator.compute_total_loss(
                    predictions=predictions,
                    inputs=inputs_dict,  # 直接传递字典
                    boundary_conditions=batch_boundary_conditions
                )
                total_loss += losses['total'].item() * current_batch_size
                for key, loss in losses.items():
                    if key not in total_components:
                        total_components[key] = 0.0
                    total_components[key] += loss.item() * current_batch_size
#
                # ... 前向传播和损失计算 ...
                if predictions.get('wss_magnitude') is not None:
                    wss_mag_batch = predictions['wss_magnitude'].cpu()
                    geom_ids_batch = batch_data.get('geometry_id')
                    if geom_ids_batch is not None:
                        geom_ids_batch = geom_ids_batch.cpu()
                        for gid in torch.unique(geom_ids_batch):
                            mask = (geom_ids_batch == gid)
                            wss_g = wss_mag_batch[mask]
                            if wss_g.numel() > 0:
                                gid_int = gid.item()
                                if gid_int not in geometry_wss_val:
                                    geometry_wss_val[gid_int] = []
                                geometry_wss_val[gid_int].append(wss_g)

        # 输出验证集上的WSS统计
        if geometry_wss_val:
            logger.info("\n验证集各几何体WSS统计:")
            for gid, wss_list in geometry_wss_val.items():
                all_wss = torch.cat(wss_list)
                logger.info(f"  几何体 {gid}: 均值={all_wss.mean():.4e}, "
                            f"最大值={all_wss.max():.4e}, 点数={len(all_wss)}")

        #
        avg_loss = total_loss / total_val_samples if total_val_samples > 0 else 0.0
        avg_components = {k: v / total_val_samples for k, v in total_components.items()}
        return avg_loss, avg_components

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_train_samples = 0
        total_components = {}
        velocity_norms, pressures, wss_magnitudes = [], [], []
#
        # 新增：按几何体分组的 WSS 统计
        geometry_wss = {}  # 键为几何体ID，值为列表存储WSS值
#
        for batch_idx, batch_data in enumerate(self.train_loader):
            batch_data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch_data.items()}
            # 提取输入字典
            inputs_dict = self._extract_inputs(batch_data)
            xyz = inputs_dict[self.key_names['coordinates']]
            lambda_params = inputs_dict[self.key_names['geometry_params']]
            tsc_features = inputs_dict[self.key_names['tsc_features']]
            current_batch_size = xyz.shape[0]
            total_train_samples += current_batch_size

            if not xyz.requires_grad:
                xyz = xyz.requires_grad_(True)

            predictions = self.model(xyz, lambda_params, tsc_features, compute_wss=True)
            batch_boundary_conditions = batch_data.get('boundary_conditions', {})

            losses = self.loss_calculator.compute_total_loss(
                predictions=predictions,
                inputs=inputs_dict,  # 直接传递字典
                boundary_conditions=batch_boundary_conditions
            )
            total_batch_loss = losses['total']
            self.optimizer.zero_grad()
            total_batch_loss.backward()
            self.optimizer.step()

            total_loss += total_batch_loss.item() * current_batch_size
            for key, loss in losses.items():
                if key not in total_components:
                    total_components[key] = 0.0
                total_components[key] += loss.item() * current_batch_size

            # 收集统计
            if predictions.get('velocity') is not None:
                velocity_norms.append(torch.norm(predictions['velocity'], dim=1).detach())
            if predictions.get('pressure') is not None:
                pressures.append(predictions['pressure'].detach())
            if predictions.get('wss_magnitude') is not None:
                wss_magnitudes.append(predictions['wss_magnitude'].detach())
            # --按几何体分组统计 WSS ----------
            if predictions.get('wss_magnitude') is not None:
                wss_mag_batch = predictions['wss_magnitude'].detach().cpu()
                geom_ids_batch = batch_data.get('geometry_id')
                if geom_ids_batch is not None:
                    geom_ids_batch = geom_ids_batch.cpu()
                    for gid in torch.unique(geom_ids_batch):
                        mask = (geom_ids_batch == gid)
                        wss_g = wss_mag_batch[mask]
                        if wss_g.numel() > 0:
                            gid_int = gid.item()  # 转换为Python整数
                            if gid_int not in geometry_wss:
                                geometry_wss[gid_int] = []
                            geometry_wss[gid_int].append(wss_g)
#
        avg_loss = total_loss / total_train_samples if total_train_samples > 0 else 0.0
        avg_components = {k: v / total_train_samples for k, v in total_components.items()}

        # 打印汇总
        logger.info(f"\n{'=' * 80}")
        logger.info(f"Epoch {epoch} 汇总统计:")
        logger.info(f"{'=' * 80}")

        # 打印各损失分量的epoch平均值
        logger.info("损失分量平均值:")
        for key, value in avg_components.items():
            if key != 'total':
                weight = self.loss_calculator.loss_weights.get(key, 1.0)
                weighted = value * weight
                logger.info(f"  {key:20s}: {value:10.3e} (权重: {weight:.1f}, 加权: {weighted:.3e})")

        logger.info(f"平均总损失: {avg_loss:.6e}")

        # 计算并记录epoch统计信息
        if velocity_norms:
            velocity_norms = torch.cat(velocity_norms)
            logger.info(f"\n速度统计:")
            logger.info(f"  范围: [{velocity_norms.min():.3e}, {velocity_norms.max():.3e}] m/s")
            logger.info(f"  均值: {velocity_norms.mean():.3e} ± {velocity_norms.std():.3e} m/s")

        if pressures:
            pressures = torch.cat(pressures)
            logger.info(f"\n压力统计:")
            logger.info(f"  范围: [{pressures.min():.3e}, {pressures.max():.3e}] Pa")
            logger.info(f"  均值: {pressures.mean():.3e} ± {pressures.std():.3e} Pa")

        if wss_magnitudes:
            wss_magnitudes = torch.cat(wss_magnitudes)
            # 过滤零值（非壁面点）
            non_zero_wss = wss_magnitudes[wss_magnitudes > 1e-8]
            if len(non_zero_wss) > 0:
                logger.info(f"\nWSS统计:")
                logger.info(
                    f"  非零点: {len(non_zero_wss)}/{len(wss_magnitudes)} ({100 * len(non_zero_wss) / len(wss_magnitudes):.1f}%)")
                logger.info(f"  范围: [{non_zero_wss.min():.3e}, {non_zero_wss.max():.3e}] Pa")
                logger.info(f"  均值: {non_zero_wss.mean():.3e} ± {non_zero_wss.std():.3e} Pa")
            else:
                logger.info(f"\nWSS统计: 所有点WSS为零")
#
        # 在epoch结束后，输出各几何体的WSS统计
        if geometry_wss:
            logger.info("\n各几何体WSS统计:")
            for gid, wss_list in geometry_wss.items():
                all_wss = torch.cat(wss_list)
                logger.info(f"  几何体 {gid}: 均值={all_wss.mean():.4e}, "
                            f"最大值={all_wss.max():.4e}, 点数={len(all_wss)}")
#
        logger.info(f"{'=' * 80}")

        return avg_loss, avg_components

    def _verify_gradient_conversion(self, batch_data, eps=1e-6):
        """
        验证梯度转换的正确性，使用有限差分与自动微分梯度比较
        Args:
            batch_data: 一个批次的数据字典
            eps: 有限差分步长（在归一化坐标空间）
        Returns:
            float: 平均绝对误差
        """
        self.model.eval()
        inputs_dict = self._extract_inputs(batch_data)
        xyz = inputs_dict[self.key_names['coordinates']]
        lambda_params = inputs_dict[self.key_names['geometry_params']]
        tsc_features = inputs_dict[self.key_names['tsc_features']]
        xyz = xyz.detach().requires_grad_(True)

        # 前向传播获取速度
        predictions = self.model(xyz, lambda_params, tsc_features, compute_wss=False)
        velocity = predictions[self.key_names['velocity']]

        # 检查是否支持梯度转换验证
        if not hasattr(self.model, 'wss_calculator') or not hasattr(self.model.wss_calculator, 'coord_std'):
            logger.warning("模型没有 wss_calculator 或 coord_std，跳过梯度验证")
            return None

        coord_std = self.model.wss_calculator.coord_std  # shape (3,)

        # 计算转换后的物理梯度 (自动微分法)
        grad_converted = self.model.wss_calculator.compute_velocity_gradient(xyz, velocity)  # [batch,3,3]

        # 有限差分计算对归一化坐标的梯度
        grad_fd_norm = torch.zeros_like(grad_converted)  # 存储 dV/dx_norm
        batch_size = xyz.shape[0]

        for i in range(3):  # 速度分量
            for j in range(3):  # 坐标分量
                # 对第 j 个坐标施加扰动
                xyz_plus = xyz.clone()
                xyz_minus = xyz.clone()
                xyz_plus[:, j] += eps
                xyz_minus[:, j] -= eps

                with torch.no_grad():
                    pred_plus = self.model(xyz_plus, lambda_params, tsc_features, compute_wss=False)
                    pred_minus = self.model(xyz_minus, lambda_params, tsc_features, compute_wss=False)
                    v_plus = pred_plus[self.key_names['velocity']][:, i]
                    v_minus = pred_minus[self.key_names['velocity']][:, i]

                dv_dx_norm = (v_plus - v_minus) / (2 * eps)
                grad_fd_norm[:, i, j] = dv_dx_norm

        # 将有限差分的 dV/dx_norm 转换为物理梯度
        coord_std_expanded = coord_std.view(1, 1, 3)
        grad_fd_phys = grad_fd_norm / coord_std_expanded

        # 计算平均绝对误差
        error = torch.abs(grad_converted - grad_fd_phys).mean().item()
        logger.info(f"梯度转换验证误差: {error:.6e}")
        return error

    def log_statistics(self, predictions, batch_idx, epoch=None, phase='train'):
        """记录详细统计信息

        Args:
            predictions: 模型预测结果
            batch_idx: 批次索引
            epoch: epoch编号（可选）
            phase: 训练阶段（'train'或'val'）
        """
        # 构建日志前缀
        if epoch is not None:
            prefix = f"[{phase} Epoch {epoch} Batch {batch_idx}]"
        else:
            prefix = f"[{phase} Batch {batch_idx}]"

        if predictions.get('velocity') is not None:
            velocity = predictions['velocity']
            velocity_norm = torch.norm(velocity, dim=1)

            logger.info(f"{prefix} 速度统计:")
            logger.info(f"  总速度: 范围=[{velocity_norm.min():.3e}, {velocity_norm.max():.3e}], "
                        f"均值={velocity_norm.mean():.3e}")

        if predictions.get('pressure') is not None:
            pressure = predictions['pressure']
            logger.info(f"{prefix} 压力统计:")
            logger.info(f"  范围=[{pressure.min():.3e}, {pressure.max():.3e}], "
                        f"均值={pressure.mean():.3e}, 标准差={pressure.std():.3e}")

        if predictions.get('wss_magnitude') is not None:
            wss_mag = predictions['wss_magnitude']
            # 统计非零WSS（壁面点）
            wall_mask = wss_mag > 1e-8
            wall_wss_count = wall_mask.sum().item()
            total_points = wss_mag.shape[0]

            if wall_wss_count > 0:
                wall_wss = wss_mag[wall_mask]
                logger.info(f"{prefix} WSS统计:")
                logger.info(f"  壁面点: {wall_wss_count}/{total_points} ({100 * wall_wss_count / total_points:.1f}%)")
                logger.info(f"  大小范围: [{wall_wss.min():.3e}, {wall_wss.max():.3e}] Pa")
                logger.info(f"  平均WSS: {wall_wss.mean():.3e} Pa")

    def _collect_predictions(self, loader: PINNDataLoader, return_geometry_ids: bool = False) -> Dict[str, np.ndarray]:
        """
        遍历数据加载器，收集所有点的预测结果
        """
        self.model.eval()

        all_points = []
        all_velocity = []
        all_pressure = []
        all_wss = []
        all_tsc_features = []
        all_geometry_ids = [] if return_geometry_ids else None

        # 使用 enable_grad 以允许计算梯度（用于 WSS）
        with torch.enable_grad():
            for batch_data in loader:
                inputs_dict = self._extract_inputs(batch_data)
                xyz = inputs_dict[self.key_names['coordinates']]
                lambda_params = inputs_dict[self.key_names['geometry_params']]
                tsc_features = inputs_dict[self.key_names['tsc_features']]
                # 确保 xyz 需要梯度
                if not xyz.requires_grad:
                    xyz = xyz.requires_grad_(True)
                predictions = self.model(xyz, lambda_params, tsc_features, compute_wss=True)

                all_points.append(xyz.cpu().numpy())
                all_velocity.append(predictions[self.key_names['velocity']].cpu().numpy())
                all_pressure.append(predictions[self.key_names['pressure']].cpu().numpy())

                wss = predictions.get('wss')
                if wss is not None:
                    all_wss.append(wss.cpu().numpy())
                else:
                    all_wss.append(np.zeros_like(xyz.cpu().numpy()))

                if tsc_features is not None:
                    all_tsc_features.append(tsc_features.cpu().numpy())

                if return_geometry_ids and 'geometry_id' in batch_data:
                    geom_ids = batch_data['geometry_id']
                    if isinstance(geom_ids, torch.Tensor):
                        geom_ids = geom_ids.cpu().numpy()
                    all_geometry_ids.append(geom_ids)

        points = np.concatenate(all_points, axis=0)
        velocity = np.concatenate(all_velocity, axis=0)
        pressure = np.concatenate(all_pressure, axis=0).flatten()
        wss = np.concatenate(all_wss, axis=0)

        result = {
            'points': points,
            'velocity': velocity,
            'pressure': pressure,
            'wss': wss,
            'wss_magnitude': np.linalg.norm(wss, axis=1),
            'velocity_magnitude': np.linalg.norm(velocity, axis=1),
        }
        if all_tsc_features:
            result['tsc_features'] = np.concatenate(all_tsc_features, axis=0)
        if return_geometry_ids and all_geometry_ids:
            result['geometry_ids'] = np.concatenate(all_geometry_ids, axis=0)

        return result

    def predict_full_geometry(self, geometry_name: str, batch_size: int = 2000) -> Dict[str, np.ndarray]:
        """
        对指定几何体的所有点进行预测（分批处理，避免显存溢出）
        Args:
            geometry_name: 几何体名称
            batch_size: 每批处理的点数
        Returns:
            predictions_dict: 包含所有点预测结果的字典
        """
        logger.info(f"Predicting full geometry: {geometry_name}, data_dir={self.data_dir}")
        geometry_path = self.data_dir / geometry_name
        logger.info(f"Geometry path: {geometry_path}")
        if not geometry_path.exists():
            raise FileNotFoundError(f"Geometry directory not found: {geometry_path}")

        points_file = geometry_path / 'points.npz'
        if not points_file.exists():
            raise FileNotFoundError(f"Points file not found: {points_file}")

        logger.info(f"Loading points from {points_file}")
        data = np.load(points_file)
        points = data['points']
        tsc_features = data['tsc_features']
        n_points = len(points)
        logger.info(f"Loaded {n_points} points, tsc_features shape: {tsc_features.shape}")

        # 加载几何参数
        geometry_info_path = geometry_path / 'geometry_info.json'
        if geometry_info_path.exists():
            with open(geometry_info_path, 'r') as f:
                info = json.load(f)
            params = info['parameters']
            lambda_params = np.array([[params['S1'], params['S3'], params['S4'], params['A']]], dtype=np.float32)
            logger.info(f"Loaded geometry parameters: {params}")
        else:
            lambda_params = np.array([[5.0, 4.0, 1.0, 0.5]], dtype=np.float32)
            logger.warning(f"geometry_info.json not found, using default params: {lambda_params}")

        self.model.eval()
        logger.info(f"Starting batched forward pass with batch_size={batch_size}...")

        all_velocity = []
        all_pressure = []
        all_wss = []

        with torch.enable_grad():
            for i in range(0, n_points, batch_size):
                end = min(i + batch_size, n_points)
                batch_points = points[i:end]
                batch_tsc = tsc_features[i:end]
                current_batch_size = end - i

                # 为当前批次构造几何参数张量
                batch_lambda = np.tile(lambda_params, (current_batch_size, 1))

                points_t = torch.FloatTensor(batch_points).to(self.device)
                lambda_t = torch.FloatTensor(batch_lambda).to(self.device)
                tsc_t = torch.FloatTensor(batch_tsc).to(self.device)
                points_t.requires_grad_(True)

                # 前向传播
                predictions = self.model(points_t, lambda_t, tsc_t, compute_wss=True)

                # 收集结果
                all_velocity.append(predictions[self.key_names['velocity']].detach().cpu().numpy())
                all_pressure.append(predictions[self.key_names['pressure']].detach().cpu().numpy().flatten())
                wss = predictions.get('wss')
                if wss is not None:
                    all_wss.append(wss.detach().cpu().numpy())
                else:
                    all_wss.append(np.zeros_like(batch_points))

                # 每10批打印一次进度
                if (i // batch_size) % 10 == 0:
                    logger.info(f"Processed {end}/{n_points} points")

        # 拼接所有批次
        velocity = np.concatenate(all_velocity, axis=0)
        pressure = np.concatenate(all_pressure, axis=0)
        wss = np.concatenate(all_wss, axis=0)

        result = {
            'points': points,
            'velocity': velocity,
            'pressure': pressure,
            'wss': wss,
            'wss_magnitude': np.linalg.norm(wss, axis=1),
            'velocity_magnitude': np.linalg.norm(velocity, axis=1),
            'tsc_features': tsc_features,
        }
        # 计算壁面掩码
        d_wall = tsc_features[:, 0]
        result['wall_mask'] = d_wall < 0.1

        logger.info(f"Prediction completed: velocity range [{velocity.min():.3f}, {velocity.max():.3f}], "
                    f"pressure range [{pressure.min():.1f}, {pressure.max():.1f}]")
        return result

    def save_training_predictions(self,
                                  geometry_name: str,
                                  predictions: Dict[str, np.ndarray],
                                  geometry_metadata: Optional[Dict] = None,
                                  model_metadata: Optional[Dict] = None) -> Path:
        """
        保存单个几何体的训练预测数据
        Args:
            geometry_name: 几何体名称
            predictions: 预测数据字典（必须包含 'points', 'velocity', 'pressure', 'wss_magnitude'）
            geometry_metadata: 几何体元数据
            model_metadata: 模型元数据
        Returns:
            保存的文件路径
        """
        vis_config = self.config.get('visualization', {})

        # 创建几何体结果目录
        geometry_result_dir = self.results_dir / geometry_name
        geometry_result_dir.mkdir(exist_ok=True)

        logger.info(f"Saving predictions to {geometry_result_dir}")

        # 检查预测数据
        required_keys = ['velocity', 'pressure', 'wss_magnitude']
        missing = [k for k in required_keys if k not in predictions]
        if missing:
            logger.error(f"Missing required prediction keys: {missing}")
            raise ValueError(f"Missing keys: {missing}")

        # 尝试加载原始几何数据（优先使用原始点坐标）
        geometry_data_dir = self.data_dir / geometry_name
        original_points = None
        original_tsc_features = None
        try:
            if geometry_data_dir.exists():
                points_file = geometry_data_dir / 'points.npz'
                if points_file.exists():
                    points_data = np.load(points_file)
                    original_points = points_data['points']
                    if 'tsc_features' in points_data:
                        original_tsc_features = points_data['tsc_features']
        except Exception as e:
            logger.warning(f"Failed to load original geometry data: {e}")

        # 准备要保存的数据
        save_data = {}

        # 1. 预测数据（必须）
        for key in required_keys:
            if key in predictions:
                save_data[key] = predictions[key]
            else:
                logger.warning(f"Missing required prediction key: {key}")

        # 2. 点数据（优先使用原始点数据）
        if original_points is not None:
            save_data['points'] = original_points
        elif 'points' in predictions:
            save_data['points'] = predictions['points']
        else:
            raise ValueError("No point data available for saving")

        # 3. TSC特征（优先使用原始TSC特征）
        if original_tsc_features is not None:
            save_data['tsc_features'] = original_tsc_features
        elif 'tsc_features' in predictions:
            save_data['tsc_features'] = predictions['tsc_features']

        # 4. 其他预测数据
        optional_keys = ['velocity_magnitude', 'wss', 'wall_mask']
        for key in optional_keys:
            if key in predictions:
                save_data[key] = predictions[key]

        # 5. 计算壁面掩码（如果不存在）
        if 'wall_mask' not in save_data and 'tsc_features' in save_data:
            d_wall = save_data['tsc_features'][:, 0]  # 假设第一个特征是 d_wall
            wall_mask = d_wall < 0.1
            save_data['wall_mask'] = wall_mask

        # 保存为npz文件
        compression = vis_config.get('output', {}).get('compression', True)
        npz_path = geometry_result_dir / 'predictions.npz'
        if compression:
            np.savez_compressed(npz_path, **save_data)
        else:
            np.savez(npz_path, **save_data)

        logger.info(f"Predictions saved to: {npz_path}")

        # 保存元数据
        if vis_config.get('output', {}).get('save_metadata', True):
            metadata = {
                'geometry_name': geometry_name,
                'save_time': np.datetime64('now').astype(str),
                'data_shape': {k: v.shape for k, v in save_data.items()},
                'config': vis_config,
                'geometry_metadata': geometry_metadata or {},
                'model_metadata': model_metadata or {},
                'file_info': {
                    'format': 'npz',
                    'compression': compression
                }
            }
            metadata_path = geometry_result_dir / 'prediction_metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Metadata saved to: {metadata_path}")

        # 保存统计信息
        self._save_prediction_statistics(geometry_name, save_data, geometry_result_dir)

        return npz_path

    def _save_prediction_statistics(self,
                                    geometry_name: str,
                                    predictions: Dict[str, np.ndarray],
                                    output_dir: Path):
        """
        保存预测统计信息
        """
        try:
            stats = {
                'geometry_name': geometry_name,
                'basic_stats': {}
            }

            for key, data in predictions.items():
                if isinstance(data, np.ndarray):
                    stats['basic_stats'][key] = {
                        'shape': list(data.shape),
                        'dtype': str(data.dtype),
                        'size': data.size,
                        'memory_bytes': data.nbytes
                    }
                    if np.issubdtype(data.dtype, np.number):
                        if data.ndim == 1:
                            stats['basic_stats'][key].update({
                                'min': float(np.min(data)),
                                'max': float(np.max(data)),
                                'mean': float(np.mean(data)),
                                'std': float(np.std(data)),
                                'median': float(np.median(data))
                            })
                        elif data.ndim == 2 and data.shape[1] == 3:
                            magnitude = np.linalg.norm(data, axis=1)
                            stats['basic_stats'][key].update({
                                'magnitude_min': float(np.min(magnitude)),
                                'magnitude_max': float(np.max(magnitude)),
                                'magnitude_mean': float(np.mean(magnitude)),
                                'magnitude_std': float(np.std(magnitude))
                            })

            # 物理量统计
            if 'velocity_magnitude' in predictions:
                vel_mag = predictions['velocity_magnitude']
                stats['velocity_stats'] = {
                    'mean': float(np.mean(vel_mag)),
                    'max': float(np.max(vel_mag)),
                    'min': float(np.min(vel_mag)),
                    'std': float(np.std(vel_mag))
                }
            if 'pressure' in predictions:
                pressure = predictions['pressure']
                stats['pressure_stats'] = {
                    'mean': float(np.mean(pressure)),
                    'max': float(np.max(pressure)),
                    'min': float(np.min(pressure)),
                    'std': float(np.std(pressure))
                }
            if 'wss_magnitude' in predictions:
                wss_mag = predictions['wss_magnitude']
                non_zero_mask = wss_mag > 0
                if np.any(non_zero_mask):
                    non_zero_wss = wss_mag[non_zero_mask]
                    stats['wss_stats'] = {
                        'mean': float(np.mean(non_zero_wss)),
                        'max': float(np.max(non_zero_wss)),
                        'min': float(np.min(non_zero_wss)),
                        'std': float(np.std(non_zero_wss)),
                        'wall_points_count': int(np.sum(non_zero_mask)),
                        'wall_points_ratio': float(np.mean(non_zero_mask))
                    }
            if 'wall_mask' in predictions:
                wall_mask = predictions['wall_mask']
                stats['wall_stats'] = {
                    'wall_points_count': int(np.sum(wall_mask)),
                    'wall_points_ratio': float(np.mean(wall_mask)),
                    'internal_points_count': int(np.sum(~wall_mask))
                }

            # 保存为 JSON
            stats_path = output_dir / 'prediction_statistics.json'
            with open(stats_path, 'w') as f:
                json.dump(stats, f, indent=2)
            logger.info(f"Statistics saved to: {stats_path}")

            # 保存为文本摘要
            txt_path = output_dir / 'statistics_summary.txt'
            with open(txt_path, 'w') as f:
                f.write(f"Prediction Statistics - {geometry_name}\n")
                f.write("=" * 60 + "\n\n")
                f.write("Basic Information:\n")
                for key, info in stats['basic_stats'].items():
                    f.write(f"  {key}:\n")
                    for k, v in info.items():
                        f.write(f"    {k}: {v}\n")
                if 'velocity_stats' in stats:
                    f.write("\nVelocity Statistics:\n")
                    for k, v in stats['velocity_stats'].items():
                        f.write(f"  {k}: {v}\n")
                if 'pressure_stats' in stats:
                    f.write("\nPressure Statistics:\n")
                    for k, v in stats['pressure_stats'].items():
                        f.write(f"  {k}: {v}\n")
                if 'wss_stats' in stats:
                    f.write("\nWSS Statistics:\n")
                    for k, v in stats['wss_stats'].items():
                        f.write(f"  {k}: {v}\n")
                if 'wall_stats' in stats:
                    f.write("\nWall Point Statistics:\n")
                    for k, v in stats['wall_stats'].items():
                        f.write(f"  {k}: {v}\n")
            logger.info(f"Text statistics saved to: {txt_path}")

        except Exception as e:
            logger.error(f"Failed to save statistics: {e}")

    def batch_save_predictions(self,
                               predictions_by_geometry: Dict[str, Dict[str, np.ndarray]],
                               model_metadata: Optional[Dict] = None):
        """
        批量保存多个几何体的预测数据
        Args:
            predictions_by_geometry: 字典，键为几何体名称，值为该几何体的预测数据字典
            model_metadata: 模型元数据
        """
        for geom_name, pred_data in predictions_by_geometry.items():
            try:
                self.save_training_predictions(
                    geometry_name=geom_name,
                    predictions=pred_data,
                    geometry_metadata=None,
                    model_metadata=model_metadata
                )
                logger.info(f"Saved predictions for {geom_name}")
            except Exception as e:
                logger.error(f"Failed to save predictions for {geom_name}: {e}")

    def train(self,
              num_epochs: int = 10000,
              validation_freq: int = 100,
              checkpoint_freq: int = 100,
              early_stopping_patience: int = 1000,
              geometry_names: Optional[List[str]] = None):
        """
        主训练循环 - 训练完成后自动保存每个几何体的完整预测结果
        """
        self.validation_freq = validation_freq
        self.loss_calculator.enable_debug_mode(False)
        logger.info(f"开始训练，共{num_epochs}个epoch")
        start_time = time.time()
        self.training_start_time = start_time

        start_epoch = self.current_epoch
        for epoch_offset in range(num_epochs):
            epoch = start_epoch + epoch_offset + 1
            self.current_epoch = epoch
            train_loss, train_component_losses = self.train_epoch(epoch)

            # 新增：每 100 个 epoch 验证梯度转换
            if epoch % 100 == 0 and self.validation_batch is not None:
                self._verify_gradient_conversion(self.validation_batch)

            self.history['train_loss'].append(train_loss)
            self.history['train_loss_components'].append(train_component_losses)
            self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            self.history['weights_history'].append(self.weight_manager.current_weights.copy())

            for key, value in train_component_losses.items():
                history_key = f'train_{key}'
                if history_key in self.history:
                    self.history[history_key].append(value)

            if self.current_epoch % validation_freq == 0:
                val_loss, val_component_losses = self.validate()
                self.history['val_loss'].append(val_loss)
                self.history['val_loss_components'].append(val_component_losses)
                for key, value in val_component_losses.items():
                    history_key = f'val_{key}'
                    if history_key in self.history:
                        self.history[history_key].append(value)

                self.scheduler.step(val_loss)
                logger.info(
                    f"\nEpoch {self.current_epoch:4d}/{num_epochs} 验证结果: 训练损失={train_loss:.6f}, 验证损失={val_loss:.6f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint('best_model.pth')
                    self.patience_counter = 0
                    logger.info(f"✅ 保存最佳模型")
                else:
                    self.patience_counter += validation_freq

                if self.patience_counter >= early_stopping_patience:
                    logger.info(f"⏹️ 早停触发")
                    break

            if self.current_epoch % checkpoint_freq == 0:
                self.save_checkpoint(f'checkpoint_epoch_{self.current_epoch}.pth')

        total_time = time.time() - start_time
        logger.info(f"\n训练完成，总时间: {total_time:.1f}s")
        self.save_checkpoint('final_model.pth')
        self.save_training_history()
        self.plot_training_history()

        # ========== 训练完成后自动保存每个几何体的完整预测结果 ==========
        logger.info("Collecting full predictions for all geometries...")
        model_metadata = {
            'model_type': self.model.__class__.__name__,
            'epoch': self.current_epoch,
            'best_val_loss': float(self.best_val_loss),
            'key_names': self.key_names,
        }

        import traceback
        for geom_name in self.geometry_names:
            try:
                logger.info(f"Predicting full geometry: {geom_name}")
                # 使用分批预测，避免显存不足，batch_size可根据需要调整
                pred_data = self.predict_full_geometry(geom_name, batch_size=2000)
                self.save_training_predictions(
                    geometry_name=geom_name,
                    predictions=pred_data,
                    geometry_metadata=None,
                    model_metadata=model_metadata
                )
                logger.info(f"Saved full predictions for {geom_name}")
            except Exception as e:
                logger.error(f"Failed to save full predictions for {geom_name}: {e}")
                logger.error(traceback.format_exc())

        return self.best_val_loss

    def save_checkpoint(self, filename: str):
        """保存检查点"""
        checkpoint_path = self.checkpoint_dir / filename
        checkpoint = {
            'epoch': self.current_epoch,
            'step': self.current_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'weight_manager_state': {
                'current_weights': self.weight_manager.current_weights,
                'moving_averages': self.weight_manager.moving_averages,
                'step_count': self.weight_manager.step_count
            },
            'history': self.history,
            'validation_freq': self.validation_freq,
            'key_names': self.key_names,
            'config': self.config,
            'input_mean': self.model.input_mean.cpu() if hasattr(self.model, 'input_mean') else None,
            'input_std': self.model.input_std.cpu() if hasattr(self.model, 'input_std') else None,
            'output_mean': self.model.output_mean.cpu() if hasattr(self.model, 'output_mean') else None,
            'output_std': self.model.output_std.cpu() if hasattr(self.model, 'output_std') else None
        }
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"检查点保存: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.current_step = checkpoint['step']
        self.best_val_loss = checkpoint['best_val_loss']
        wms = checkpoint.get('weight_manager_state', {})
        if wms:
            self.weight_manager.current_weights = wms['current_weights']
            self.weight_manager.moving_averages = wms['moving_averages']
            self.weight_manager.step_count = wms['step_count']
        self.history = checkpoint.get('history', self.history)
        self.validation_freq = checkpoint.get('validation_freq', None)
        self.key_names = checkpoint.get('key_names', self.key_names)
        self.config = checkpoint.get('config', self.config)
#
        if 'input_mean' in checkpoint and checkpoint['input_mean'] is not None:
            self.model.input_mean = checkpoint['input_mean'].to(self.device)
            self.model.input_std = checkpoint['input_std'].to(self.device)
            self.model.output_mean = checkpoint['output_mean'].to(self.device)
            self.model.output_std = checkpoint['output_std'].to(self.device)
        logger.info(f"加载检查点: {checkpoint_path}, 当前epoch: {self.current_epoch}")

    def save_training_history(self):
        """保存训练历史为JSON"""
        history_path = self.output_dir / "training_history.json"
        serializable_history = {}
        for key, value in self.history.items():
            if isinstance(value, list):
                if key in ['train_loss_components', 'val_loss_components', 'weights_history']:
                    serializable_history[key] = []
                    for item in value:
                        if isinstance(item, dict):
                            serializable_history[key].append(
                                {k: float(v) if isinstance(v, (int, float)) else v for k, v in item.items()}
                            )
                        else:
                            serializable_history[key].append(float(item))
                else:
                    serializable_history[key] = [float(v) for v in value]
            else:
                serializable_history[key] = value
        serializable_history['metadata'] = {
            'total_epochs': self.current_epoch,
            'total_steps': self.current_step,
            'best_val_loss': float(self.best_val_loss),
            'validation_freq': self.validation_freq,
            'key_names': self.key_names,
            'config': self.config,
            'save_time': datetime.now().isoformat()
        }
        with open(history_path, 'w') as f:
            json.dump(serializable_history, f, indent=2)
        logger.info(f"训练历史保存: {history_path}")

    def plot_training_history(self):
        """绘制训练历史曲线"""
        try:
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            epochs = list(range(1, len(self.history['train_loss']) + 1))
            ax1 = axes[0, 0]
            ax1.semilogy(epochs, self.history['train_loss'], label='Train Loss')
            if self.history['val_loss']:
                if self.validation_freq is not None:
                    val_epochs = [i * self.validation_freq + 1 for i in range(len(self.history['val_loss']))]
                else:
                    val_epochs = list(range(1, len(self.history['val_loss']) * self.validation_freq + 1, self.validation_freq))
                ax1.semilogy(val_epochs, self.history['val_loss'], label='Val Loss', marker='o')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('Training and Validation Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            ax2 = axes[0, 1]
            lr_epochs = list(range(1, len(self.history['learning_rates']) + 1))
            ax2.plot(lr_epochs, self.history['learning_rates'])
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Learning Rate')
            ax2.set_title('Learning Rate Schedule')
            ax2.grid(True, alpha=0.3)

            ax3 = axes[0, 2]
            if self.history['train_loss_components']:
                last_comps = self.history['train_loss_components'][-1]
                names = list(last_comps.keys())
                values = list(last_comps.values())
                ax3.bar(range(len(names)), values)
                ax3.set_xticks(range(len(names)))
                ax3.set_xticklabels(names, rotation=45, ha='right')
                ax3.set_ylabel('Loss Value')
                ax3.set_title('Loss Components (Last Epoch)')
                ax3.grid(True, alpha=0.3)

            ax4 = axes[1, 0]
            if self.history['weights_history']:
                wh = self.history['weights_history']
                wnames = list(wh[0].keys())
                for name in wnames:
                    vals = [w[name] for w in wh]
                    ax4.plot(vals, label=name)
                ax4.set_xlabel('Update Step')
                ax4.set_ylabel('Weight Value')
                ax4.set_title('Adaptive Weights History')
                ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                ax4.grid(True, alpha=0.3)

            ax5 = axes[1, 1]
            if self.history['train_loss_components']:
                key_comps = ['continuity', 'momentum_x', 'momentum_y', 'momentum_z', 'boundary_velocity']
                for comp in key_comps:
                    if self.history['train_loss_components'][0].get(comp) is not None:
                        vals = [lc.get(comp, 0) for lc in self.history['train_loss_components']]
                        ax5.semilogy(epochs, vals, label=comp)
                ax5.set_xlabel('Epoch')
                ax5.set_ylabel('Loss Value')
                ax5.set_title('Key Loss Components Trend')
                ax5.legend()
                ax5.grid(True, alpha=0.3)

            ax6 = axes[1, 2]
            if self.history['val_loss_components'] and self.history['train_loss_components']:
                train_comps = self.history['train_loss_components'][-1]
                val_comps = self.history['val_loss_components'][-1]
                common_keys = set(train_comps.keys()) & set(val_comps.keys())
                if common_keys:
                    train_vals = [train_comps[k] for k in common_keys]
                    val_vals = [val_comps[k] for k in common_keys]
                    x = np.arange(len(common_keys))
                    width = 0.35
                    ax6.bar(x - width/2, train_vals, width, label='Train')
                    ax6.bar(x + width/2, val_vals, width, label='Val')
                    ax6.set_xticks(x)
                    ax6.set_xticklabels(list(common_keys), rotation=45, ha='right')
                    ax6.set_ylabel('Loss Value')
                    ax6.set_title('Train vs Val Loss Components')
                    ax6.legend()
                    ax6.grid(True, alpha=0.3)

            plt.suptitle(f'PINN Training History - {self.model.__class__.__name__}', fontsize=14)
            plt.tight_layout()
            plot_path = self.output_dir / "training_history.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"训练历史图保存: {plot_path}")
        except Exception as e:
            logger.error(f"绘制训练历史图失败: {e}")

    def compute_statistics(self):
        """
        计算当前模型的预测统计信息（速度、压力、WSS）
        """
        self.model.eval()

        # 用于收集统计信息
        velocity_magnitudes = []
        pressure_values = []
        wss_magnitudes = []

        # 使用 torch.enable_grad() 来临时启用梯度计算
        with torch.enable_grad():
            # 取第一个验证批次进行计算
            for batch_idx, batch_data in enumerate(self.val_loader):
                if batch_idx >= 1:  # 只取第一个批次以减少计算量
                    break

                # 提取输入数据
                inputs_dict = self._extract_inputs(batch_data)
                xyz = inputs_dict[self.key_names['coordinates']]
                lambda_params = inputs_dict[self.key_names['geometry_params']]
                tsc_features = inputs_dict[self.key_names['tsc_features']]
                batch_size = xyz.shape[0]

                # 在计算WSS时需要梯度
                xyz.requires_grad_(True)

                # 前向传播（计算WSS）
                predictions = self.model(
                    xyz=xyz,
                    lambda_params=lambda_params,
                    tsc_features=tsc_features,
                    compute_wss=True
                )

                # 提取预测结果
                velocity = predictions[self.key_names['velocity']]
                pressure = predictions[self.key_names['pressure']]
                wss = predictions.get('wss')

                # 分离变量以避免梯度累积
                velocity = velocity.detach()
                pressure = pressure.detach()

                # 计算速度大小
                velocity_mag = torch.norm(velocity, dim=1)
                velocity_magnitudes.extend(velocity_mag.cpu().numpy())

                # 收集压力值
                pressure_values.extend(pressure.cpu().numpy().flatten())

                # 如果有WSS，收集WSS大小
                if wss is not None:
                    wss = wss.detach()
                    wss_mag = torch.norm(wss, dim=1)
                    wss_magnitudes.extend(wss_mag.cpu().numpy())

                # 清理梯度
                xyz.requires_grad_(False)

        # 转换为numpy数组
        velocity_magnitudes = np.array(velocity_magnitudes)
        pressure_values = np.array(pressure_values)

        # 计算统计信息
        stats = {
            'velocity': {
                'mean': float(np.mean(velocity_magnitudes)),
                'std': float(np.std(velocity_magnitudes)),
                'min': float(np.min(velocity_magnitudes)),
                'max': float(np.max(velocity_magnitudes)),
                'median': float(np.median(velocity_magnitudes))
            },
            'pressure': {
                'mean': float(np.mean(pressure_values)),
                'std': float(np.std(pressure_values)),
                'min': float(np.min(pressure_values)),
                'max': float(np.max(pressure_values)),
                'median': float(np.median(pressure_values))
            }
        }

        # 如果有WSS，计算WSS统计
        if wss_magnitudes:
            wss_magnitudes = np.array(wss_magnitudes)
            stats['wss'] = {
                'mean': float(np.mean(wss_magnitudes)),
                'std': float(np.std(wss_magnitudes)),
                'min': float(np.min(wss_magnitudes)),
                'max': float(np.max(wss_magnitudes)),
                'median': float(np.median(wss_magnitudes))
            }
        else:
            stats['wss'] = None

        return stats

    def evaluate_on_test_set(self, test_loader: PINNDataLoader) -> Dict[str, float]:
        """
        在测试集上评估模型

         Args:
            test_loader: 测试集数据加载器

        Returns:
            metrics: 评估指标
        """
        self.model.eval()

        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch_data in test_loader:
                # 提取输入数据
                inputs_dict = self._extract_inputs(batch_data)
                xyz = inputs_dict[self.key_names['coordinates']]
                lambda_params = inputs_dict[self.key_names['geometry_params']]
                tsc_features = inputs_dict[self.key_names['tsc_features']]

                # 前向传播
                predictions = self.model(
                    xyz=xyz,
                    lambda_params=lambda_params,
                    tsc_features=tsc_features,
                    compute_wss=True
                )

                all_predictions.append(predictions)

        # 计算评估指标
        metrics = {}

        return metrics

    def export_predictions(self, data_loader: PINNDataLoader, output_file: str):
        """
        导出预测结果

        Args:
            data_loader: 数据加载器
            output_file: 输出文件路径
        """
        self.model.eval()

        all_predictions = []
        all_inputs = []

        with torch.no_grad():
            for batch_data in data_loader:
                # 提取输入数据
                inputs_dict = self._extract_inputs(batch_data)
                xyz = inputs_dict[self.key_names['coordinates']]
                lambda_params = inputs_dict[self.key_names['geometry_params']]
                tsc_features = inputs_dict[self.key_names['tsc_features']]

                # 前向传播
                predictions = self.model(
                    xyz=xyz,
                    lambda_params=lambda_params,
                    tsc_features=tsc_features,
                    compute_wss=True
                )

                # 收集数据
                batch_predictions = {
                    'velocity': predictions[self.key_names['velocity']].cpu().numpy(),
                    'pressure': predictions[self.key_names['pressure']].cpu().numpy(),
                    'wss': predictions.get('wss',
                                           torch.zeros_like(predictions[self.key_names['velocity']])).cpu().numpy()
                }

                batch_inputs = {
                    'xyz': xyz.cpu().numpy(),
                    'lambda_params': lambda_params.cpu().numpy(),
                    'tsc_features': tsc_features.cpu().numpy()
                }

                all_predictions.append(batch_predictions)
                all_inputs.append(batch_inputs)

            # 合并所有批次
        export_data = {
            'inputs': all_inputs,
            'predictions': all_predictions,
            'metadata': {
                'model_type': self.model.__class__.__name__,
                'epoch': self.current_epoch,
                'key_names': self.key_names,
                'export_time': datetime.now().isoformat()
            }
        }

        # 保存为npz
        output_path = self.output_dir / output_file
        np.savez(output_path, **export_data)

        logger.info(f"预测结果导出: {output_path}")

        return output_path