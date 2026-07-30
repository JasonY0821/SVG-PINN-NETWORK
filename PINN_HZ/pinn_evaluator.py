#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pinn_evaluator.py - PINN 模型评估器（优化版）
功能：
  - 加载 CFD 数据（支持带表头、自动识别分隔符）
  - 加载 PINN 模型（用户可选择从检查点读取网络配置或手动输入）
  - 在 CFD 点坐标上运行 PINN 推理（自动匹配 TSC 特征）
  - 计算误差指标（RMSE, R², 相对 L2, 最大绝对误差）
  - 生成简化可视化（散点对比、误差直方图、轴向趋势图）
  - 输出多页 PDF 报告（含指标表格和图表）
  - 提供交互式菜单，支持文件自动搜索与选择
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional, Union
import json
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')  # 无头模式
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import argparse
import sys
import re
import warnings
warnings.filterwarnings('ignore')

# 自定义模块（需与项目保持一致）
from pinn_network import MultiCasePINN, MultiCaseWidePINN

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PINNEvaluator:
    """PINN 模型评估器（优化版）"""

    def __init__(self, config: Optional[Dict] = None, work_dir: Optional[Path] = None):
        """
        Args:
            config: 配置字典（可选）
            work_dir: 工作目录（默认当前目录）
        """
        self.config = config or {}
        self.work_dir = Path(work_dir) if work_dir else Path.cwd()

        # 默认目录设置
        self.default_cfd_dir = self.work_dir / "cfd_data"
        self.default_model_dir = self.work_dir / "pinn_results" / "training" / "checkpoints"
        self.default_geom_dir = self.work_dir /  "pinn_results"/"data"
        self.default_output_dir = self.work_dir / "pinn_results" / "evaluation"

        # 确保目录存在
        for d in [self.default_cfd_dir, self.default_model_dir, self.default_geom_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # 存储当前会话数据
        self.cfd_data = None          # CFD 数据字典
        self.model = None              # 加载的 PINN 模型
        self.geometry_name = None      # 当前几何体名称
        self.geom_data = None          # 几何数据（含 TSC 特征）
        self.pinn_predictions = None   # PINN 预测结果
        self.metrics = {}               # 计算指标
        # 评估配置
        self.eval_config = self.config.get('evaluation', {})
        self.default_sample_size = self.eval_config.get('cfd_sample_size', 15000)

        # 设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")

    # ------------------------------------------------------------------
    # 文件搜索与交互选择
    # ------------------------------------------------------------------
    def search_files(self, directory: Path, pattern: str = "*", recursive: bool = False) -> List[Path]:
        """搜索目录下符合模式的文件"""
        if not directory.exists():
            return []
        if recursive:
            return list(directory.rglob(pattern))
        else:
            return list(directory.glob(pattern))

    def interactive_select_file(self, file_list: List[Path], prompt: str = "请选择文件") -> Optional[Path]:
        """交互式选择文件（列表编号）"""
        if not file_list:
            print("未找到任何文件。")
            return None
        print(f"\n{prompt}:")
        for i, f in enumerate(file_list, 1):
            print(f"  {i}. {f.name}")
        print("  A. 手动输入路径")
        print("  Q. 返回")

        choice = input("请输入选项: ").strip()
        if choice.upper() == 'Q':
            return None
        if choice.upper() == 'A':
            path_str = input("请输入完整路径: ").strip()
            p = Path(path_str)
            return p if p.exists() else None
        if choice.isdigit():
            idx = int(choice) - 1
            if 0 <= idx < len(file_list):
                return file_list[idx]
        print("无效选择。")
        return None

    # ------------------------------------------------------------------
    # 数据加载
    # ------------------------------------------------------------------
    def load_cfd_data(self, file_path: Path, has_wss: bool = True) -> Dict[str, np.ndarray]:
        """
        加载 CFD 数据文件，支持两种格式：
        1. 带表头且列名可识别（推荐）：至少包含 x,y,z, pressure, vx,vy,vz（或 u,v,w），可选 wss。
        2. 无表头且列顺序固定（兼容旧版）：[节点号, x, y, z, 压力, u, v, w, (wss)]
        """
        logger.info(f"加载 CFD 数据: {file_path}")
        try:
            # 先尝试用 pandas 读取并保留表头（自动识别分隔符）
            # 尝试用逗号分隔
            df = pd.read_csv(file_path, skipinitialspace=True)
            # 如果列数过少，尝试用空白分隔
            if df.shape[1] <= 2:
                df = pd.read_csv(file_path, sep='\s+', skipinitialspace=True, engine='python')

            # 检查是否成功读取且列数足够
            if df is not None and len(df.columns) >= 7:
                # 尝试通过列名匹配
                col_map = {}
                # 坐标列
                for coord in ['x', 'y', 'z']:
                    if coord in df.columns:
                        col_map[coord] = coord
                    elif coord.upper() in df.columns:
                        col_map[coord] = coord.upper()
                    else:
                        raise KeyError(f"Missing column: {coord}")
                # 压力列
                if 'pressure' in df.columns:
                    col_map['pressure'] = 'pressure'
                elif 'Pressure' in df.columns:
                    col_map['pressure'] = 'Pressure'
                else:
                    raise KeyError("Missing pressure column")
                # 速度分量列（支持 vx,vy,vz 或 u,v,w）
                vel_cols = []
                for pattern in [['vx', 'vy', 'vz'], ['u', 'v', 'w'], ['velocity_x', 'velocity_y', 'velocity_z']]:
                    if all(p in df.columns for p in pattern):
                        vel_cols = pattern
                        break
                if not vel_cols:
                    raise KeyError("Missing velocity components (vx/vy/vz or u/v/w)")
                # WSS 列（可选）
                wss_col = None
                if 'wss' in df.columns:
                    wss_col = 'wss'
                elif 'WSS' in df.columns:
                    wss_col = 'WSS'
                elif has_wss and 'wall_shear_stress' in df.columns:
                    wss_col = 'wall_shear_stress'

                # 提取数据
                points = df[[col_map['x'], col_map['y'], col_map['z']]].values.astype(float)
                pressure = df[col_map['pressure']].values.astype(float)
                velocity = df[vel_cols].values.astype(float)
                if wss_col is not None:
                    wss = df[wss_col].values.astype(float)
                else:
                    wss = np.zeros(len(points))
                    if has_wss:
                        logger.warning("CFD 文件中未找到 WSS 列，将填充为零。")

                logger.info(f"加载成功（通过列名匹配）：{len(points)} 个点")
                cfd_dict = {
                    'points': points,
                    'pressure': pressure,
                    'velocity': velocity,
                    'wss': wss,
                    'velocity_magnitude': np.linalg.norm(velocity, axis=1)
                }
                return cfd_dict

        except (KeyError, Exception) as e:
            logger.info(f"列名匹配失败，尝试回退到固定列顺序格式: {e}")

        # ========== 回退方案：固定列顺序（兼容旧格式） ==========
        try:
            # 先尝试逗号分隔（跳过第一行表头）
            df = pd.read_csv(file_path, skiprows=1, header=None, engine='python')
            if df.shape[1] < 3:
                # 使用正则空白分隔（兼容旧版 pandas）
                df = pd.read_csv(file_path, skiprows=1, header=None, sep='\s+', engine='python')
            n_cols = df.shape[1]

            if n_cols == 10:  # 有 WSS 且可能多一列 axial_velocity，我们取最后9列或固定索引
                # 如果列数10，通常最后一列是 WSS，但需根据文件内容判断。
                # 安全做法：取第2-4列为坐标，第5列为压力，第6-8列为速度，第10列为WSS（若存在）
                points = df.iloc[:, 1:4].values.astype(float)
                pressure = df.iloc[:, 4].values.astype(float)
                velocity = df.iloc[:, 5:8].values.astype(float)
                # 尝试第10列（索引9）作为WSS，否则第9列
                if n_cols >= 10:
                    wss = df.iloc[:, 9].values.astype(float)
                elif n_cols == 9:
                    wss = df.iloc[:, 8].values.astype(float)
                else:
                    wss = np.zeros(len(points))
            elif n_cols == 9:  # 有 WSS
                points = df.iloc[:, 1:4].values.astype(float)
                pressure = df.iloc[:, 4].values.astype(float)
                velocity = df.iloc[:, 5:8].values.astype(float)
                wss = df.iloc[:, 8].values.astype(float)
            elif n_cols == 8:  # 无 WSS
                points = df.iloc[:, 1:4].values.astype(float)
                pressure = df.iloc[:, 4].values.astype(float)
                velocity = df.iloc[:, 5:8].values.astype(float)
                wss = np.zeros(len(points))
                if has_wss:
                    logger.warning("CFD 文件仅有 8 列，WSS 将填充为零。")
            else:
                raise ValueError(f"不支持的数据列数: {n_cols}，且无法通过列名匹配。")

            cfd_dict = {
                'points': points,
                'pressure': pressure,
                'velocity': velocity,
                'wss': wss,
                'velocity_magnitude': np.linalg.norm(velocity, axis=1)
            }
            logger.info(f"加载成功（固定列顺序格式）：{len(points)} 个点")
            return cfd_dict

        except Exception as e:
            logger.error(f"加载 CFD 数据失败: {e}")
            raise
#
    def load_pinn_model(self, checkpoint_path: Path, use_checkpoint_config: bool = True,
                        hidden_dim: Optional[int] = None, num_layers: Optional[int] = None,
                        model_type: str = 'standard'):
        """
        从检查点加载 PINN 模型
        参数:
            use_checkpoint_config: 是否从检查点读取网络配置（若存在）
            hidden_dim, num_layers, model_type: 当 use_checkpoint_config=False 时使用
        """
        logger.info(f"加载模型: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 解析配置
        if use_checkpoint_config and 'config' in checkpoint:
            model_config = checkpoint['config'].get('model', {})
            hidden_dim = model_config.get('hidden_dim', 128)
            num_layers = model_config.get('num_layers', 3)
            model_type = model_config.get('type', 'standard')
            logger.info(f"从检查点读取配置: hidden_dim={hidden_dim}, num_layers={num_layers}, type={model_type}")
        else:
            if hidden_dim is None or num_layers is None:
                raise ValueError("使用自定义配置时必须提供 hidden_dim 和 num_layers")

        # 构建模型
        if model_type == 'wide':
            self.model = MultiCaseWidePINN(
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                use_hard_boundary=model_config.get('use_hard_boundary', True)
            )
        else:
            self.model = MultiCasePINN(
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                use_hard_boundary=model_config.get('use_hard_boundary', True)
            )

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        # 恢复归一化参数
        if 'input_mean' in checkpoint:
            self.model.input_mean = checkpoint['input_mean'].to(self.device)
            self.model.input_std = checkpoint['input_std'].to(self.device)
            self.model.output_mean = checkpoint['output_mean'].to(self.device)
            self.model.output_std = checkpoint['output_std'].to(self.device)
        else:
            logger.warning("检查点中无归一化参数，预测可能未缩放。")

        logger.info("模型加载完成。")

    def load_geometry_data(self, geom_dir: Path) -> Dict:
        """加载几何体数据（points.npz 和 geometry_info.json）"""
        logger.info(f"加载几何数据: {geom_dir}")

        points_file = geom_dir / 'points.npz'
        if not points_file.exists():
            raise FileNotFoundError(f"未找到 {points_file}")

        points_data = np.load(points_file)
        tsc_features = points_data['tsc_features']

        info_file = geom_dir / 'geometry_info.json'
        if info_file.exists():
            with open(info_file, 'r') as f:
                geom_info = json.load(f)
            params = geom_info['parameters']
            lambda_params = np.array([params['S1'], params['S3'], params['S4'], params['A']])
        else:
            # 若没有 info 文件，尝试从名称解析或提示用户输入
            logger.warning("geometry_info.json 不存在，需要用户提供几何参数。")
            print("\n无法从文件获取几何参数，请手动输入：")
            S1 = float(input("S1: ") or 5.0)
            S3 = float(input("S3: ") or 4.0)
            S4 = float(input("S4: ") or 1.0)
            A = float(input("A: ") or 0.5)
            lambda_params = np.array([S1, S3, S4, A])
            geom_info = {'parameters': {'S1': S1, 'S3': S3, 'S4': S4, 'A': A}}

        return {
            'points': points_data['points'],
            'tsc_features': tsc_features,
            'lambda_params': lambda_params,
            'info': geom_info
        }

    def _match_tsc_features(self, cfd_points: np.ndarray) -> np.ndarray:
        """为每个 CFD 点匹配最近的几何点的 TSC 特征"""
        geom_points = self.geom_data['points']
        geom_tsc = self.geom_data['tsc_features']

        tree = cKDTree(geom_points)
        distances, indices = tree.query(cfd_points, k=1)
        max_dist = distances.max()
        if max_dist > 1e-4:
            logger.warning(f"最大匹配距离 {max_dist:.6f} m，某些点可能未对齐。")
        return geom_tsc[indices]
#
    def sample_cfd_data(self, n_samples: int = 15000, random_seed: int = 42) -> Dict[str, np.ndarray]:
        """
        对当前加载的 CFD 数据进行随机下采样。

        Args:
            n_samples: 目标采样点数（默认 15000）
            random_seed: 随机种子，保证可重复性

        Returns:
            采样后的 CFD 数据字典（结构与 self.cfd_data 相同）
        """
        if self.cfd_data is None:
            raise ValueError("请先加载 CFD 数据")

        total_points = len(self.cfd_data['points'])
        if total_points <= n_samples:
            logger.info(f"CFD 点数 ({total_points}) 小于等于目标采样数 ({n_samples})，不进行采样。")
            return self.cfd_data

        np.random.seed(random_seed)
        indices = np.random.choice(total_points, n_samples, replace=False)
        indices.sort()  # 保持原始顺序（可选）

        sampled = {
            'points': self.cfd_data['points'][indices],
            'pressure': self.cfd_data['pressure'][indices],
            'velocity': self.cfd_data['velocity'][indices],
            'wss': self.cfd_data['wss'][indices],
            'velocity_magnitude': self.cfd_data['velocity_magnitude'][indices]
        }
        logger.info(f"CFD 数据已采样: {total_points} -> {n_samples} 点 (随机种子 {random_seed})")
        return sampled
    # ------------------------------------------------------------------
    # PINN 推理（修正版：启用梯度，使用 detach）
    # ------------------------------------------------------------------
    def generate_pinn_predictions(self, points: np.ndarray, batch_size: int = 10000) -> Dict[str, np.ndarray]:
        """
        在给定坐标点上运行 PINN 推理（启用梯度以支持 WSS，但分批处理避免内存溢出）

        Args:
            points: (N, 3) 坐标数组
            batch_size: 每批处理的点数，根据内存调整（默认 10000）

        Returns:
            预测结果字典
        """
        if self.geom_data is None:
            raise ValueError("未加载几何数据，请先调用 load_geometry_data")

        matched_tsc = self._match_tsc_features(points)
        n_points = len(points)
        logger.info(f"开始分批推理，总点数 {n_points}，批大小 {batch_size}")

        all_velocity = []
        all_pressure = []
        all_wss = []

        for start in range(0, n_points, batch_size):
            end = min(start + batch_size, n_points)
            batch_points = points[start:end]
            batch_tsc = matched_tsc[start:end]

            # 准备张量，启用梯度（模型 compute_wss=True 需要）
            points_tensor = torch.FloatTensor(batch_points).to(self.device)
            points_tensor.requires_grad_(True)

            lambda_params = torch.FloatTensor(self.geom_data['lambda_params']).unsqueeze(0).repeat(len(batch_points), 1).to(self.device)
            tsc_tensor = torch.FloatTensor(batch_tsc).to(self.device)

            with torch.enable_grad():
                predictions = self.model(
                    xyz=points_tensor,
                    lambda_params=lambda_params,
                    tsc_features=tsc_tensor,
                    compute_wss=True
                )

            velocity = predictions['velocity'].detach().cpu().numpy()
            pressure = predictions['pressure'].detach().cpu().numpy().flatten()

            wss_magnitude = predictions.get('wss_magnitude')
            if wss_magnitude is not None:
                wss_magnitude = wss_magnitude.detach().cpu().numpy().flatten()
            else:
                wss = predictions.get('wss')
                if wss is not None:
                    wss_magnitude = np.linalg.norm(wss.detach().cpu().numpy(), axis=1)
                else:
                    wss_magnitude = np.zeros(len(batch_points))

            all_velocity.append(velocity)
            all_pressure.append(pressure)
            all_wss.append(wss_magnitude)

            # 可选：打印进度
            if (start // batch_size) % 10 == 0:
                logger.info(f"推理进度: {end}/{n_points} 点")

        # 合并所有批次
        velocity = np.vstack(all_velocity)
        pressure = np.concatenate(all_pressure)
        wss_magnitude = np.concatenate(all_wss)

        self.pinn_predictions = {
            'velocity': velocity,
            'pressure': pressure,
            'wss': wss_magnitude,
            'velocity_magnitude': np.linalg.norm(velocity, axis=1)
        }
        logger.info(f"推理完成，生成 {n_points} 个点的预测。")
        return self.pinn_predictions
#
    # ------------------------------------------------------------------
    # 指标计算
    # ------------------------------------------------------------------
    def compute_metrics(self) -> Dict:
        """计算各项误差指标"""
        if self.cfd_data is None or self.pinn_predictions is None:
            raise ValueError("CFD 数据或 PINN 预测未加载")

        cfd = self.cfd_data
        pinn = self.pinn_predictions

        metrics = {}
        # 压力
        metrics['pressure'] = self._calc_metrics_for_field(cfd['pressure'], pinn['pressure'])
        # 速度幅值
        metrics['velocity_magnitude'] = self._calc_metrics_for_field(
            cfd['velocity_magnitude'], pinn['velocity_magnitude'])
        # 速度分量
        metrics['velocity_x'] = self._calc_metrics_for_field(cfd['velocity'][:, 0], pinn['velocity'][:, 0])
        metrics['velocity_y'] = self._calc_metrics_for_field(cfd['velocity'][:, 1], pinn['velocity'][:, 1])
        metrics['velocity_z'] = self._calc_metrics_for_field(cfd['velocity'][:, 2], pinn['velocity'][:, 2])
        # WSS
        metrics['wss'] = self._calc_metrics_for_field(cfd['wss'], pinn['wss'])

        self.metrics = metrics
        return metrics

    def _calc_metrics_for_field(self, cfd_field, pinn_field):
        diff = pinn_field - cfd_field
        rmse = np.sqrt(np.mean(diff**2))
        rel_l2 = np.linalg.norm(diff) / (np.linalg.norm(cfd_field) + 1e-12)
        max_ae = np.max(np.abs(diff))
        ss_res = np.sum(diff**2)
        ss_tot = np.sum((cfd_field - np.mean(cfd_field))**2)
        r2 = 1 - ss_res / (ss_tot + 1e-12)
        return {'rmse': rmse, 'rel_l2': rel_l2, 'max_ae': max_ae, 'r2': r2}

    # ------------------------------------------------------------------
    # 简化可视化（Matplotlib）
    # ------------------------------------------------------------------
    def plot_scatter_comparison(self, field_name: str, cfd_values: np.ndarray,
                                 pinn_values: np.ndarray, ax: plt.Axes):
        """散点对比图：预测值 vs 真实值"""
        ax.scatter(cfd_values, pinn_values, s=2, alpha=0.3, c='blue', edgecolors='none')
        min_val = min(cfd_values.min(), pinn_values.min())
        max_val = max(cfd_values.max(), pinn_values.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
        ax.set_xlabel('CFD')
        ax.set_ylabel('PINN')
        ax.set_title(f'{field_name} (R²={self.metrics[field_name]["r2"]:.3f})')
        ax.grid(True, alpha=0.3)
        ax.axis('equal')

    def plot_error_histogram(self, field_name: str, cfd_values: np.ndarray,
                              pinn_values: np.ndarray, ax: plt.Axes):
        """误差分布直方图"""
        diff = pinn_values - cfd_values
        ax.hist(diff, bins=50, color='blue', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Error (PINN - CFD)')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{field_name} Error Distribution')
        ax.grid(True, alpha=0.3)
        # 标注均值和标准差
        mean_err = np.mean(diff)
        std_err = np.std(diff)
        ax.axvline(mean_err, color='red', linestyle='--', label=f'Mean: {mean_err:.2e}')
        ax.axvline(mean_err + std_err, color='orange', linestyle=':', label=f'±1σ')
        ax.axvline(mean_err - std_err, color='orange', linestyle=':')
        ax.legend(fontsize=8)

    def plot_x_trend_comparison(self, ax: plt.Axes):
        """沿 X 轴的趋势对比（分箱平均）"""
        points = self.cfd_data['points']
        x = points[:, 0]
        fields = [
            ('velocity_magnitude', 'Velocity (m/s)'),
            ('pressure', 'Pressure (Pa)'),
            ('wss', 'WSS (Pa)')
        ]

        n_bins = 50
        x_edges = np.linspace(x.min(), x.max(), n_bins + 1)
        x_centers = (x_edges[:-1] + x_edges[1:]) / 2

        for field, ylabel in fields:
            cfd_vals = self.cfd_data[field]
            pinn_vals = self.pinn_predictions[field]
            cfd_mean = []
            pinn_mean = []
            for i in range(n_bins):
                mask = (x >= x_edges[i]) & (x < x_edges[i+1])
                if np.any(mask):
                    cfd_mean.append(np.mean(cfd_vals[mask]))
                    pinn_mean.append(np.mean(pinn_vals[mask]))
                else:
                    cfd_mean.append(np.nan)
                    pinn_mean.append(np.nan)
            ax.plot(x_centers, cfd_mean, 'b-', label='CFD' if field == 'velocity_magnitude' else None)
            ax.plot(x_centers, pinn_mean, 'r--', label='PINN' if field == 'velocity_magnitude' else None)

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Field Value')
        ax.set_title('X-axis Trends (Binned Mean)')
        ax.legend(['CFD', 'PINN'])
        ax.grid(True, alpha=0.3)

    # ------------------------------------------------------------------
    # PDF 报告生成
    # ------------------------------------------------------------------
    def generate_pdf_report(self, output_path: Path):
        """生成多页 PDF 报告，包含指标表格和所有图表"""
        if self.metrics is None:
            raise ValueError("请先运行 compute_metrics()")

        with PdfPages(output_path) as pdf:
            # 第一页：指标表格
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.axis('off')
            ax.axis('tight')
            # 整理表格数据
            table_data = []
            headers = ['Field', 'RMSE', 'Rel L2', 'Max AE', 'R²']
            for field, m in self.metrics.items():
                row = [
                    field,
                    f"{m['rmse']:.3e}",
                    f"{m['rel_l2']:.3e}",
                    f"{m['max_ae']:.3e}",
                    f"{m['r2']:.4f}"
                ]
                table_data.append(row)
            table = ax.table(cellText=table_data, colLabels=headers, loc='center', cellLoc='left')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.5)
            ax.set_title(f"Evaluation Metrics - {self.geometry_name}", fontsize=14, pad=20)
            pdf.savefig(fig)
            plt.close(fig)

            # 第二页：散点对比图（四合一）
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fields_plot = [
                ('velocity_magnitude', 'Velocity Magnitude'),
                ('pressure', 'Pressure'),
                ('wss', 'WSS'),
                ('velocity_x', 'Velocity X')
            ]
            for ax, (field, title) in zip(axes.flat, fields_plot):
                if field in self.metrics:
                    # 注意：velocity_x 需要特殊处理，因为它在 metrics 中但不在原始数据中作为单独字段
                    if field == 'velocity_x':
                        cfd_vals = self.cfd_data['velocity'][:, 0]
                        pinn_vals = self.pinn_predictions['velocity'][:, 0]
                    else:
                        cfd_vals = self.cfd_data[field]
                        pinn_vals = self.pinn_predictions[field]
                    self.plot_scatter_comparison(field, cfd_vals, pinn_vals, ax)
                    ax.set_title(title)
                else:
                    ax.text(0.5, 0.5, f"No {field} data", ha='center', va='center')
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

            # 第三页：误差直方图（三合一）
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            hist_fields = ['velocity_magnitude', 'pressure', 'wss']
            for ax, field in zip(axes, hist_fields):
                if field in self.metrics:
                    self.plot_error_histogram(field,
                                               self.cfd_data[field],
                                               self.pinn_predictions[field],
                                               ax)
                else:
                    ax.text(0.5, 0.5, f"No {field} data", ha='center', va='center')
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

            # 第四页：轴向趋势
            fig, ax = plt.subplots(figsize=(10, 6))
            self.plot_x_trend_comparison(ax)
            pdf.savefig(fig)
            plt.close(fig)

            # 附加信息页
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.axis('off')
            info_text = f"""
            Geometry: {self.geometry_name}
            CFD Points: {len(self.cfd_data['points'])}
            PINN Inference Points: {len(self.pinn_predictions['velocity'])}
            Device: {self.device}
            """
            ax.text(0.1, 0.5, info_text, fontsize=12, verticalalignment='center')
            pdf.savefig(fig)
            plt.close(fig)

        logger.info(f"PDF 报告已生成: {output_path}")

    # ------------------------------------------------------------------
    # 完整评估流程
    # ------------------------------------------------------------------
    def run_evaluation(self,
                       cfd_file: Path,
                       model_file: Path,
                       geom_dir: Path,
                       has_wss: bool,
                       use_checkpoint_config: bool,
                       hidden_dim: Optional[int] = None,
                       num_layers: Optional[int] = None,
                       model_type: str = 'standard',
                       output_dir: Optional[Path] = None,
                       cfd_sample_size: int = 15000):
        # 输出目录
        if output_dir is None:
            output_dir = self.default_output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        self.geometry_name = geom_dir.name

        # 1. 加载 CFD 数据
        self.cfd_data = self.load_cfd_data(cfd_file, has_wss)

        # 2. 采样（如果需要）
        if cfd_sample_size > 0 and len(self.cfd_data['points']) > cfd_sample_size:
            self.cfd_data = self.sample_cfd_data(n_samples=cfd_sample_size)

        # 3. 加载 PINN 模型
        self.load_pinn_model(model_file, use_checkpoint_config, hidden_dim, num_layers, model_type)

        # 4. 加载几何数据
        self.geom_data = self.load_geometry_data(geom_dir)

        # 5. 生成 PINN 预测（采样后点数已减少，批处理可作为保险）
        self.generate_pinn_predictions(self.cfd_data['points'], batch_size=10000)

        # 6. 计算指标
        self.compute_metrics()

        # 7. 生成 PDF 报告
        report_path = output_dir / f"{self.geometry_name}_evaluation_report.pdf"
        self.generate_pdf_report(report_path)

        # 8. 打印摘要
        print("\n" + "="*60)
        print("评估完成！")
        print(f"几何体: {self.geometry_name}")
        print(f"报告: {report_path}")
        print("="*60)

        return self.metrics
#
# ------------------------------------------------------------------
# 交互式菜单
# ------------------------------------------------------------------
def run_interactive():
    """交互式主菜单"""
    evaluator = PINNEvaluator(work_dir=Path.cwd())

    while True:
        print("\n" + "="*60)
        print("PINN 评估器主菜单")
        print("="*60)
        print("1. 单次评估")
        print("2. 批量评估（待实现）")
        print("3. 配置默认目录")
        print("4. 退出")
        print("="*60)

        choice = input("请选择 (1-4): ").strip()

        if choice == '1':
            # 单次评估
            print("\n--- 单次评估 ---")

            # 选择 CFD 文件
            cfd_files = evaluator.search_files(evaluator.default_cfd_dir, "*.txt")
            cfd_file = evaluator.interactive_select_file(cfd_files, "选择 CFD 文件")
            if cfd_file is None:
                continue

            # 询问是否有 WSS 列
            has_wss = input("CFD 文件中是否包含 WSS 列？(y/n, 默认 y): ").strip().lower()
            has_wss = has_wss != 'n'

            # 选择模型文件
            model_files = evaluator.search_files(evaluator.default_model_dir, "*.pth") + \
                         evaluator.search_files(evaluator.default_model_dir, "*.pt") + \
                         evaluator.search_files(evaluator.default_model_dir, "*.ckpt")
            model_file = evaluator.interactive_select_file(model_files, "选择模型检查点")
            if model_file is None:
                continue

            # 网络配置选择
            use_checkpoint = input("是否从检查点读取网络配置？(y/n, 默认 y): ").strip().lower()
            use_checkpoint = use_checkpoint != 'n'
            hidden_dim = None
            num_layers = None
            model_type = 'standard'
            if not use_checkpoint:
                hidden_dim = int(input("输入隐藏层维度 (默认 128): ") or 128)
                num_layers = int(input("输入网络层数 (默认 3): ") or 3)
                model_type = input("输入模型类型 (standard/wide, 默认 standard): ") or 'standard'

            # 选择几何数据目录
            geom_dirs = [d for d in evaluator.default_geom_dir.iterdir() if d.is_dir()]
            geom_dir = evaluator.interactive_select_file(geom_dirs, "选择几何数据目录")
            if geom_dir is None:
                continue
#
            # 输出目录（可选）
            out_dir = input(f"输出目录 (默认 {evaluator.default_output_dir}): ").strip()
            if out_dir:
                out_dir = Path(out_dir)
            else:
                out_dir = evaluator.default_output_dir

            # 新增：采样点数
            sample_size_str = input("CFD 采样点数 (默认 15000，输入 0 表示不采样): ").strip()
            sample_size = 15000
            if sample_size_str:
                try:
                    sample_size = int(sample_size_str)
                except:
                    sample_size = 15000

            # 执行评估
            try:
                evaluator.run_evaluation(
                    cfd_file=cfd_file,
                    model_file=model_file,
                    geom_dir=geom_dir,
                    has_wss=has_wss,
                    use_checkpoint_config=use_checkpoint,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    model_type=model_type,
                    output_dir=out_dir,
                    cfd_sample_size=sample_size
                )
            except Exception as e:
                logger.error(f"评估失败: {e}")
                import traceback
                traceback.print_exc()

            input("\n按回车键继续...")

        elif choice == '2':
            print("批量评估功能正在开发中...")
            input("按回车键继续...")

        elif choice == '3':
            print("\n--- 配置默认目录 ---")
            new_cfd = input(f"CFD 数据目录 (当前: {evaluator.default_cfd_dir}): ").strip()
            if new_cfd:
                evaluator.default_cfd_dir = Path(new_cfd)
            new_model = input(f"模型目录 (当前: {evaluator.default_model_dir}): ").strip()
            if new_model:
                evaluator.default_model_dir = Path(new_model)
            new_geom = input(f"几何数据目录 (当前: {evaluator.default_geom_dir}): ").strip()
            if new_geom:
                evaluator.default_geom_dir = Path(new_geom)
            new_out = input(f"输出目录 (当前: {evaluator.default_output_dir}): ").strip()
            if new_out:
                evaluator.default_output_dir = Path(new_out)
            print("目录已更新。")

        elif choice == '4':
            print("退出程序。")
            break
        else:
            print("无效选择，请重新输入。")


# ------------------------------------------------------------------
# 命令行接口
# ------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="PINN 评估器")
    parser.add_argument('--cfd', type=str, help='CFD 数据文件路径')
    parser.add_argument('--model', type=str, help='模型检查点路径')
    parser.add_argument('--geom', type=str, help='几何数据目录路径')
    parser.add_argument('--output', type=str, help='输出目录')
    parser.add_argument('--has-wss', action='store_true', help='CFD 数据包含 WSS 列')
    parser.add_argument('--no-wss', action='store_true', help='CFD 数据不含 WSS 列')
    parser.add_argument('--use-checkpoint-config', action='store_true', help='从检查点读取网络配置')
    parser.add_argument('--no-checkpoint-config', action='store_true', help='不使用检查点配置')
    parser.add_argument('--hidden-dim', type=int, help='隐藏层维度（当不使用检查点配置时）')
    parser.add_argument('--num-layers', type=int, help='网络层数（当不使用检查点配置时）')
    parser.add_argument('--model-type', type=str, default='standard', choices=['standard', 'wide'],
                        help='模型类型')
    parser.add_argument('--interactive', '-i', action='store_true', help='启动交互式菜单')
    return parser.parse_args()


def main():
    args = parse_args()

    # 交互模式优先
    if args.interactive or len(sys.argv) == 1:
        run_interactive()
        return

    # 命令行模式
    evaluator = PINNEvaluator(work_dir=Path.cwd())

    # 参数校验
    if not args.cfd or not args.model or not args.geom:
        print("错误：命令行模式必须提供 --cfd, --model, --geom")
        return

    cfd_file = Path(args.cfd)
    model_file = Path(args.model)
    geom_dir = Path(args.geom)
    output_dir = Path(args.output) if args.output else evaluator.default_output_dir

    # WSS 存在性（默认有）
    has_wss = not args.no_wss
    if args.has_wss:
        has_wss = True

    # 网络配置
    use_checkpoint = not args.no_checkpoint_config
    hidden_dim = args.hidden_dim
    num_layers = args.num_layers
    model_type = args.model_type

    try:
        evaluator.run_evaluation(
            cfd_file=cfd_file,
            model_file=model_file,
            geom_dir=geom_dir,
            has_wss=has_wss,
            use_checkpoint_config=use_checkpoint,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            model_type=model_type,
            output_dir=output_dir
        )
    except Exception as e:
        logger.error(f"评估失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()