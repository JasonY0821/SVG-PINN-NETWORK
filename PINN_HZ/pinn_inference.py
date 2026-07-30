# pinn_inference.py
"""
模型推理模块 - 独立的推理功能实现
用于加载训练好的PINN模型进行流体动力学预测
适配新的网络结构 pinn_network.py，并实现高质量可视化
增强版本：支持默认目录选择、高质量3D可视化、统计图、CSV导出，并可处理任意弯曲血管STL（自动参数估计）
"""

import numpy as np
import torch
import json
import trimesh
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging
import time
import traceback
import pandas as pd
from scipy.spatial import KDTree
from scipy.optimize import curve_fit
import plotly.graph_objects as go
import argparse
import re
import sys

# 尝试导入pyvista用于高质量3D可视化
try:
    import pyvista as pv
    _HAS_PYVISTA = True
except ImportError:
    _HAS_PYVISTA = False
    print("警告: pyvista未安装，将跳过3D可视化。如需使用请安装: pip install pyvista")

# 导入新的网络结构
from pinn_network import MultiCasePINN, MultiCaseWidePINN, PulsatilePINN

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# PINNModelLoader (保持不变)
# ----------------------------------------------------------------------
class PINNModelLoader:
    """PINN模型加载器 - 加载训练好的模型（适配 MultiCasePINN）"""

    def __init__(self, device: str = None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model = None
        self.config = {}
        self.key_names = {}
        logger.info(f"PINN模型加载器初始化完成，设备: {self.device}")

    def load_model_from_checkpoint(self, checkpoint_path: str) -> bool:
        """从检查点加载模型（自动检测模型类型和结构）"""
        try:
            checkpoint_path = Path(checkpoint_path)
            if not checkpoint_path.exists():
                logger.error(f"检查点文件不存在: {checkpoint_path}")
                return False

            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            config = checkpoint.get('config', {})
            model_config = config.get('model', {})
            model_type = model_config.get('type', 'standard')
            state_dict = checkpoint['model_state_dict']

            # 从状态字典推断网络结构
            first_layer_key = 'domain_fcnn.network.0.weight'
            if first_layer_key in state_dict:
                first_layer_shape = state_dict[first_layer_key].shape
                hidden_dim = first_layer_shape[0]
                input_dim = first_layer_shape[1]

                layer_keys = [k for k in state_dict.keys() if 'domain_fcnn.network.' in k and 'weight' in k]
                num_layers = len(layer_keys)

                logger.info(f"从检查点检测到: hidden_dim={hidden_dim}, num_layers={num_layers}, input_dim={input_dim}")

                if hidden_dim >= 1024:
                    self.model = MultiCaseWidePINN(
                        hidden_dim=hidden_dim,
                        num_layers=num_layers,
                        use_hard_boundary=model_config.get('use_hard_boundary', True),
                        hard_boundary_power=model_config.get('hard_boundary_power', 8),
                        use_initial_field=model_config.get('use_initial_field', True)
                    )
                else:
                    self.model = MultiCasePINN(
                        hidden_dim=hidden_dim,
                        num_layers=num_layers,
                        use_hard_boundary=model_config.get('use_hard_boundary', True),
                        hard_boundary_power=model_config.get('hard_boundary_power', 8),
                        use_initial_field=model_config.get('use_initial_field', True)
                    )
            else:
                logger.warning("无法从检查点推断网络结构，使用默认配置")
                self.model = MultiCasePINN(
                    hidden_dim=model_config.get('hidden_dim', 128),
                    num_layers=model_config.get('num_layers', 3),
                    use_hard_boundary=model_config.get('use_hard_boundary', True),
                    hard_boundary_power=model_config.get('hard_boundary_power', 8),
                    use_initial_field=model_config.get('use_initial_field', True)
                )

            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()

            self.config = config
            self.key_names = checkpoint.get('key_names', {})

            logger.info(f"模型加载成功: {checkpoint_path}")
            logger.info(f"模型类型: {self.model.__class__.__name__}")
            return True

        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            traceback.print_exc()
            return False


# ----------------------------------------------------------------------
# GeometryParameterEstimator (保持不变，但新增解析文件名方法)
# ----------------------------------------------------------------------
class GeometryParameterEstimator:
    """几何参数估计器 - 从STL文件或文件名估算 lambda_params (S1, S3, S4, A)"""

    def __init__(self):
        self.default_params = {
            'S1': 5.0,
            'S3': 4.0,
            'S4': 1.0,
            'A': 0.5
        }

    def parse_from_filename(self, filename: str) -> Optional[Dict[str, float]]:
        pattern = r'vessel_S1([\d.]+)_S3([\d.]+)_A([\d.]+)'
        match = re.search(pattern, filename)
        if match:
            return {
                'S1': float(match.group(1)),
                'S3': float(match.group(2)),
                'A': float(match.group(3)),
                'S4': 1.0
            }
        return None

    def estimate_from_stl(self, mesh: trimesh.Trimesh) -> Dict[str, float]:
        logger.warning("无法从STL准确估计几何参数，使用默认值。请通过命令行或菜单提供参数。")
        return self.default_params.copy()

    def get_params(self, stl_path: Path, user_params: Optional[List[float]] = None) -> Dict[str, float]:
        if user_params and len(user_params) == 4:
            return {
                'S1': user_params[0],
                'S3': user_params[1],
                'S4': user_params[2],
                'A': user_params[3]
            }
        filename = stl_path.name
        parsed = self.parse_from_filename(filename)
        if parsed:
            logger.info(f"从文件名解析到几何参数: {parsed}")
            return parsed
        logger.warning("未提供几何参数，使用默认值。推理结果可能不准确。")
        return self.default_params.copy()


# ----------------------------------------------------------------------
# STLGeometryProcessor (增强版：支持通用STL参数估计)
# ----------------------------------------------------------------------
class STLGeometryProcessor:
    """STL几何体处理器 - 处理外部STL文件，计算内部点和TSC特征，支持参数化和通用几何"""

    def __init__(self):
        self.mesh = None
        self.points = None
        self.normals = None
        self.centerline = None
        self.r_max = 0.006
        self.length = 0.3

    def load_stl_file(self, stl_path: str) -> bool:
        try:
            stl_path = Path(stl_path)
            if not stl_path.exists():
                logger.error(f"STL文件不存在: {stl_path}")
                return False

            self.mesh = trimesh.load_mesh(str(stl_path))
            logger.info(f"原始网格 - 顶点: {len(self.mesh.vertices):,}, 面: {len(self.mesh.faces):,}")

            if self.mesh.volume < 0:
                logger.warning("体积为负，反转法线方向...")
                self.mesh.invert()

            self.points = self.mesh.vertices
            self.normals = self.mesh.vertex_normals

            bounds = self.mesh.bounds
            self.length = bounds[1][0] - bounds[0][0]
            self.r_max = max(bounds[1][1] - bounds[0][1], bounds[1][2] - bounds[0][2]) / 2

            logger.info(f"STL文件加载成功: {stl_path}")
            logger.info(f"顶点数: {len(self.points):,}")
            logger.info(f"水密性: {self.mesh.is_watertight}")
            logger.info(f"估算长度: {self.length:.3f} m, 最大半径: {self.r_max:.4f} m")
            return True

        except Exception as e:
            logger.error(f"加载STL文件失败: {e}")
            traceback.print_exc()
            return False

    # -------------------- 参数化STL专用方法 --------------------
    def _compute_tsc_features_parametric(self, points: np.ndarray, geometry_params: Dict[str, float]) -> np.ndarray:
        """基于参数化公式计算TSC特征（原compute_tsc_features）"""
        n_points = len(points)
        tsc_features = np.zeros((n_points, 14))

        S1 = geometry_params.get('S1', 5.0)
        S3 = geometry_params.get('S3', 4.0)
        S4 = geometry_params.get('S4', 1.0)
        A = geometry_params.get('A', 0.5)
        r_max = geometry_params.get('r_max', self.r_max)
        length = geometry_params.get('length', self.length)
        x_min = -length / 2
        x_max = length / 2

        try:
            c_x = np.linspace(x_min, x_max, 500)
            c_y = 0.006 * (S1 * np.sin(c_x * np.pi / 0.15) - np.sin(2 * c_x * np.pi / 0.15))
            c_z = 0.006 * (S3 * np.sin(c_x * np.pi / 0.15) + S4 * np.sin(2 * c_x * np.pi / 0.15))
            centerline_points = np.column_stack([c_x, c_y, c_z])
            centerline_tree = KDTree(centerline_points)

            directions = []
            for i in range(len(c_x)):
                if i < len(c_x) - 1:
                    tangent = centerline_points[i+1] - centerline_points[i]
                else:
                    tangent = centerline_points[i] - centerline_points[i-1]
                norm = np.linalg.norm(tangent)
                directions.append(tangent / norm if norm > 0 else np.array([1, 0, 0]))
            directions = np.array(directions)

            for i, point in enumerate(points):
                dist, idx = centerline_tree.query(point)
                cx = c_x[idx]
                cy = c_y[idx]
                cz = c_z[idx]
                c_hat = directions[idx]

                if abs(np.dot(c_hat, [0, 0, 1])) < 0.9:
                    ref = np.array([0, 0, 1])
                else:
                    ref = np.array([0, 1, 0])
                n1 = np.cross(c_hat, ref)
                n1_norm = np.linalg.norm(n1)
                if n1_norm > 0:
                    n1 = n1 / n1_norm
                else:
                    n1 = np.array([1, 0, 0])
                n2 = np.cross(c_hat, n1)
                n2_norm = np.linalg.norm(n2)
                if n2_norm > 0:
                    n2 = n2 / n2_norm
                else:
                    n2 = np.array([0, 1, 0])

                r_vec = point - np.array([cx, cy, cz])
                r_y = np.dot(r_vec, n1)
                r_z = np.dot(r_vec, n2)

                radius = r_max * (1 - A * np.exp(-cx**2 / 0.045))
                if radius < 1e-8:
                    radius = r_max

                d_wall = 1.0 - (r_y**2 + r_z**2) / (radius**2 + 1e-8)
                d_wall = np.clip(d_wall, 0.0, 1.0)

                A_r = (radius / r_max) ** 2
                d_cl = (cx - x_min) / (x_max - x_min)
                d_cl = np.clip(d_cl, 0.0, 1.0)

                tsc_features[i, 0] = d_wall
                tsc_features[i, 1] = A_r
                tsc_features[i, 2] = d_cl
                tsc_features[i, 3:6] = c_hat
                tsc_features[i, 6] = r_y
                tsc_features[i, 7] = r_z
                tsc_features[i, 8] = d_cl * d_wall
                tsc_features[i, 9] = r_y * d_wall
                tsc_features[i, 10] = r_z * d_wall
                tsc_features[i, 11] = d_cl * r_y
                tsc_features[i, 12] = d_cl * r_z
                tsc_features[i, 13] = d_cl ** 2

            logger.info(f"参数化TSC特征计算完成，d_wall范围: [{tsc_features[:,0].min():.3f}, {tsc_features[:,0].max():.3f}]")
            return tsc_features

        except Exception as e:
            logger.error(f"参数化TSC特征计算失败: {e}")
            traceback.print_exc()
            return tsc_features

    # -------------------- 通用STL处理方法 --------------------
    def is_parametric_stl(self, stl_path: Path) -> bool:
        """通过文件名判断是否可能为参数化生成的STL"""
        pattern = r'vessel_S1[\d.]+_S3[\d.]+_A[\d.]+\.stl'
        return re.search(pattern, stl_path.name) is not None

    def extract_centerline(self, n_points: int = 100) -> np.ndarray:
        """提取中心线（简化版：沿X轴切片取重心）"""
        if self.mesh is None:
            raise RuntimeError("未加载STL网格")
        bounds = self.mesh.bounds
        x_min, x_max = bounds[0][0], bounds[1][0]
        x_vals = np.linspace(x_min, x_max, n_points)
        centerline = []
        for x in x_vals:
            slice_mesh = self.mesh.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
            if slice_mesh is not None and len(slice_mesh.vertices) > 0:
                center = slice_mesh.vertices.mean(axis=0)
            else:
                # 找不到切片，使用插值（简单取中点）
                center = [x, 0, 0]
            centerline.append(center)
        return np.array(centerline)

    def compute_radii_at_centerline(self, centerline: np.ndarray) -> np.ndarray:
        """为每个中心线点估计半径（到最近表面点的距离）"""
        surface_points = self.mesh.vertices
        tree = KDTree(surface_points)
        radii = []
        for pt in centerline:
            dist, _ = tree.query(pt)
            radii.append(dist)
        return np.array(radii)

    def estimate_parameters_from_stl(self) -> Dict[str, float]:
        """从STL网格估计几何参数 (S1, S3, S4, A)"""
        # 1. 提取中心线
        centerline = self.extract_centerline(n_points=100)
        c_x = centerline[:, 0]
        c_y = centerline[:, 1]
        c_z = centerline[:, 2]

        # 2. 拟合中心线公式
        def y_func(x, S1):
            return 0.006 * (S1 * np.sin(x * np.pi / 0.15) - np.sin(2 * x * np.pi / 0.15))

        def z_func(x, S3, S4):
            return 0.006 * (S3 * np.sin(x * np.pi / 0.15) + S4 * np.sin(2 * x * np.pi / 0.15))

        # 拟合S1
        try:
            popt_y, _ = curve_fit(y_func, c_x, c_y, p0=[5.0])
            S1 = popt_y[0]
        except Exception as e:
            S1 = 5.0
            logger.warning(f"S1拟合失败，使用默认值5.0: {e}")

        # 拟合S3, S4
        try:
            popt_z, _ = curve_fit(z_func, c_x, c_z, p0=[4.0, 1.0])
            S3, S4 = popt_z
        except Exception as e:
            S3, S4 = 4.0, 1.0
            logger.warning(f"S3/S4拟合失败，使用默认值: {e}")

        # 3. 估计狭窄参数A
        radii = self.compute_radii_at_centerline(centerline)
        R_max = radii.max()
        R_min = radii.min()
        A = 1.0 - R_min / R_max if R_max > 0 else 0.5
        A = np.clip(A, 0.1, 0.9)

        params = {
            'S1': float(S1),
            'S3': float(S3),
            'S4': float(S4),
            'A': float(A),
            'r_max': float(R_max),
            'length': float(c_x.max() - c_x.min())
        }
        logger.info(f"从STL估计的几何参数: {params}")
        return params

    def compute_tsc_features_from_stl(self, points: np.ndarray) -> np.ndarray:
        """基于STL实际几何计算TSC特征，不依赖参数化公式"""
        # 提取精细中心线
        centerline = self.extract_centerline(n_points=200)
        radii = self.compute_radii_at_centerline(centerline)

        # 计算切向量
        directions = []
        for i in range(len(centerline)):
            if i < len(centerline)-1:
                tan = centerline[i+1] - centerline[i]
            else:
                tan = centerline[i] - centerline[i-1]
            norm = np.linalg.norm(tan)
            directions.append(tan / norm if norm > 0 else np.array([1,0,0]))
        directions = np.array(directions)

        # 构建中心线KD树
        center_tree = KDTree(centerline)

        n_points = len(points)
        tsc = np.zeros((n_points, 14))
        x_min, x_max = centerline[:,0].min(), centerline[:,0].max()

        for i, pt in enumerate(points):
            dist, idx = center_tree.query(pt)
            cx, cy, cz = centerline[idx]
            c_hat = directions[idx]
            R = radii[idx]

            # 局部坐标系构建
            if abs(np.dot(c_hat, [0,0,1])) < 0.9:
                ref = np.array([0,0,1])
            else:
                ref = np.array([0,1,0])
            n1 = np.cross(c_hat, ref)
            n1_norm = np.linalg.norm(n1)
            if n1_norm > 0:
                n1 = n1 / n1_norm
            else:
                n1 = np.array([1,0,0])
            n2 = np.cross(c_hat, n1)
            n2_norm = np.linalg.norm(n2)
            if n2_norm > 0:
                n2 = n2 / n2_norm
            else:
                n2 = np.array([0,1,0])

            r_vec = pt - [cx, cy, cz]
            r_y = np.dot(r_vec, n1)
            r_z = np.dot(r_vec, n2)

            d_wall = 1.0 - (r_y**2 + r_z**2) / (R**2 + 1e-8)
            d_wall = np.clip(d_wall, 0.0, 1.0)

            A_r = (R / radii.max()) ** 2
            d_cl = (cx - x_min) / (x_max - x_min)
            d_cl = np.clip(d_cl, 0.0, 1.0)

            tsc[i, 0] = d_wall
            tsc[i, 1] = A_r
            tsc[i, 2] = d_cl
            tsc[i, 3:6] = c_hat
            tsc[i, 6] = r_y
            tsc[i, 7] = r_z
            tsc[i, 8] = d_cl * d_wall
            tsc[i, 9] = r_y * d_wall
            tsc[i, 10] = r_z * d_wall
            tsc[i, 11] = d_cl * r_y
            tsc[i, 12] = d_cl * r_z
            tsc[i, 13] = d_cl ** 2

        logger.info(f"实测TSC特征计算完成，d_wall范围: [{tsc[:,0].min():.3f}, {tsc[:,0].max():.3f}]")
        return tsc

    def compute_tsc_features(self, points: np.ndarray, geometry_params: Dict[str, float], mode: str = 'parametric') -> np.ndarray:
        """统一接口，根据模式选择计算方法"""
        if mode == 'parametric':
            return self._compute_tsc_features_parametric(points, geometry_params)
        elif mode == 'measured':
            return self.compute_tsc_features_from_stl(points)
        else:
            raise ValueError(f"未知模式: {mode}")

    # -------------------- 内部点生成 (保持不变) --------------------
    def generate_internal_points_smart(self, n_points: int = 5000) -> np.ndarray:
        if self.mesh is None:
            logger.error("未加载STL文件")
            return np.array([])

        try:
            logger.info(f"智能生成 {n_points:,} 个内部点...")
            points = self._sample_from_faces(n_points * 2)

            if len(points) > 0:
                for i in range(min(len(points), 5000)):
                    distances = np.sqrt(np.sum((self.points - points[i]) ** 2, axis=1))
                    nearest_idx = np.argmin(distances)
                    normal = self.normals[nearest_idx] if nearest_idx < len(self.normals) else np.array([1, 0, 0])
                    points[i] -= normal * 0.001

            if len(points) < n_points:
                additional = n_points - len(points)
                bounds = self.mesh.bounds
                box_points = []
                attempts = 0
                while len(box_points) < additional and attempts < 10:
                    batch = np.random.uniform(low=bounds[0], high=bounds[1], size=(additional * 2, 3))
                    try:
                        inside = self.mesh.contains(batch)
                        box_points.extend(batch[inside])
                    except:
                        box_points.extend(batch)
                    attempts += 1
                if box_points:
                    box_points = np.array(box_points)[:additional]
                    points = np.vstack([points, box_points]) if len(points) > 0 else box_points

            if len(points) > n_points:
                indices = np.random.choice(len(points), n_points, replace=False)
                points = points[indices]
            elif len(points) < n_points:
                logger.warning(f"只能生成 {len(points):,} 个点，少于目标 {n_points:,}")

            logger.info(f"成功生成 {len(points):,} 个内部点")
            return points

        except Exception as e:
            logger.error(f"智能点生成失败: {e}")
            traceback.print_exc()
            return self._generate_simple_grid(n_points)

    def _sample_from_faces(self, n_points: int) -> np.ndarray:
        if self.mesh is None or len(self.mesh.faces) == 0:
            return np.array([])
        faces = self.mesh.faces
        vertices = self.mesh.vertices
        areas = self.mesh.area_faces
        total_area = np.sum(areas)
        if total_area == 0:
            return np.array([])

        probabilities = areas / total_area
        face_indices = np.random.choice(len(faces), n_points, p=probabilities)

        r1 = np.random.random(n_points)
        r2 = np.random.random(n_points)
        mask = r1 + r2 > 1
        r1[mask] = 1 - r1[mask]
        r2[mask] = 1 - r2[mask]
        r3 = 1 - r1 - r2

        triangles = vertices[faces[face_indices]]
        points = (
                r1[:, np.newaxis] * triangles[:, 0] +
                r2[:, np.newaxis] * triangles[:, 1] +
                r3[:, np.newaxis] * triangles[:, 2]
        )

        if hasattr(self.mesh, 'face_normals'):
            normals = self.mesh.face_normals[face_indices]
            points -= normals * 0.001

        return points

    def _generate_simple_grid(self, n_points: int) -> np.ndarray:
        bounds = self.mesh.bounds if self.mesh is not None else [[-0.1, -0.1, -0.1], [0.1, 0.1, 0.1]]
        n_per_axis = int(np.cbrt(n_points))
        n_per_axis = max(5, n_per_axis)
        x = np.linspace(bounds[0][0], bounds[1][0], n_per_axis)
        y = np.linspace(bounds[0][1], bounds[1][1], n_per_axis)
        z = np.linspace(bounds[0][2], bounds[1][2], n_per_axis)
        xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
        points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
        if len(points) > n_points:
            indices = np.random.choice(len(points), n_points, replace=False)
            points = points[indices]
        return points


# ----------------------------------------------------------------------
# InferenceEngine (保持不变)
# ----------------------------------------------------------------------
class InferenceEngine:
    """推理引擎 - 执行模型推理和结果处理"""

    def __init__(self, model_loader: PINNModelLoader):
        self.model_loader = model_loader
        self.results = {}

    def predict(self, points: np.ndarray, tsc_features: np.ndarray,
                lambda_params: np.ndarray) -> Dict:
        if self.model_loader.model is None:
            logger.error("未加载模型")
            return {}

        model = self.model_loader.model
        device = self.model_loader.device

        try:
            with torch.no_grad():
                start_time = time.time()

                xyz_tensor = torch.FloatTensor(points).to(device)
                tsc_tensor = torch.FloatTensor(tsc_features).to(device)

                if lambda_params.ndim == 1:
                    lambda_tensor = torch.FloatTensor(lambda_params).to(device)
                    lambda_tensor = lambda_tensor.unsqueeze(0).expand(len(points), -1)
                else:
                    lambda_tensor = torch.FloatTensor(lambda_params).to(device)

                with torch.enable_grad():
                    xyz_tensor.requires_grad_(True)
                    predictions = model(
                        xyz=xyz_tensor,
                        lambda_params=lambda_tensor,
                        tsc_features=tsc_tensor,
                        compute_wss=True
                    )

                velocity = predictions['velocity'].cpu().numpy()
                pressure = predictions['pressure'].cpu().numpy().flatten()
                wss = predictions.get('wss')
                wss_magnitude = predictions.get('wss_magnitude')
                if wss_magnitude is not None:
                    wss_magnitude = wss_magnitude.cpu().numpy().flatten()
                else:
                    wss_magnitude = np.zeros(len(points))

                velocity_magnitude = np.linalg.norm(velocity, axis=1)
                d_wall = tsc_features[:, 0]
                wall_threshold = np.percentile(d_wall, 5)
                wall_mask = d_wall <= wall_threshold

                pressure = pressure - np.mean(pressure)

                inference_time = time.time() - start_time

                v_max = velocity_magnitude.max()
                v_mean = velocity_magnitude.mean()
                target_v_max = self.model_loader.config.get('data', {}).get('v_max', 0.12)

                logger.info(f"推理完成: {len(points):,} 点, 耗时: {inference_time:.3f}秒")
                logger.info(f"速度统计 - 最大: {v_max:.4f} m/s, 平均: {v_mean:.4f} m/s")

                if v_max > target_v_max * 1.5:
                    logger.warning(f"⚠️ 预测速度异常高！目标: {target_v_max:.4f} m/s, 实际: {v_max:.4f} m/s")

                result = {
                    'points': points,
                    'velocity': velocity,
                    'velocity_magnitude': velocity_magnitude,
                    'pressure': pressure,
                    'wss_magnitude': wss_magnitude,
                    'wall_mask': wall_mask,
                    'tsc_features': tsc_features,
                    'inference_time': inference_time,
                    'velocity_stats': {
                        'max': float(v_max),
                        'mean': float(v_mean),
                        'std': float(velocity_magnitude.std()),
                        'target_max': float(target_v_max)
                    }
                }

                result['statistics'] = self._compute_detailed_statistics(result)
                self.results = result
                return result

        except Exception as e:
            logger.error(f"推理失败: {e}")
            traceback.print_exc()
            return {}

    def _compute_detailed_statistics(self, result: Dict) -> Dict:
        stats = {
            'velocity': {
                'max': float(np.max(result['velocity_magnitude'])),
                'min': float(np.min(result['velocity_magnitude'])),
                'mean': float(np.mean(result['velocity_magnitude'])),
                'std': float(np.std(result['velocity_magnitude'])),
                'median': float(np.median(result['velocity_magnitude']))
            },
            'pressure': {
                'max': float(np.max(result['pressure'])),
                'min': float(np.min(result['pressure'])),
                'mean': float(np.mean(result['pressure'])),
                'std': float(np.std(result['pressure'])),
                'median': float(np.median(result['pressure']))
            },
            'wss': {
                'max': float(np.max(result['wss_magnitude'])) if np.any(result['wss_magnitude'] > 0) else 0.0,
                'mean': float(np.mean(result['wss_magnitude'])) if np.any(result['wss_magnitude'] > 0) else 0.0,
                'wall_max': float(np.max(result['wss_magnitude'][result['wall_mask']])) if np.any(result['wall_mask']) else 0.0,
                'wall_mean': float(np.mean(result['wss_magnitude'][result['wall_mask']])) if np.any(result['wall_mask']) else 0.0
            },
            'geometry': {
                'n_points': len(result['points']),
                'n_wall_points': int(np.sum(result['wall_mask'])),
                'wall_ratio': float(np.mean(result['wall_mask']))
            }
        }
        return stats

    def save_results(self, output_dir: str, geometry_name: str = "inference_result") -> Optional[Path]:
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)

            result_dir = output_dir / geometry_name
            result_dir.mkdir(exist_ok=True)

            np.savez_compressed(
                result_dir / 'predictions.npz',
                points=self.results['points'],
                velocity=self.results['velocity'],
                velocity_magnitude=self.results['velocity_magnitude'],
                pressure=self.results['pressure'],
                wss_magnitude=self.results['wss_magnitude'],
                wall_mask=self.results['wall_mask'],
                tsc_features=self.results['tsc_features']
            )

            with open(result_dir / 'statistics.json', 'w') as f:
                json.dump(self.results['statistics'], f, indent=2)

            report = {
                'geometry_name': geometry_name,
                'inference_date': time.strftime('%Y-%m-%d %H:%M:%S'),
                'model_config': self.model_loader.config,
                'n_points': len(self.results['points']),
                'inference_time': self.results.get('inference_time', 0),
                'velocity_stats': self.results.get('velocity_stats', {}),
                'summary': self._generate_summary()
            }
            with open(result_dir / 'report.json', 'w') as f:
                json.dump(report, f, indent=2)

            logger.info(f"推理结果已保存至: {result_dir}")
            return result_dir

        except Exception as e:
            logger.error(f"保存结果失败: {e}")
            return None

    def _generate_summary(self) -> str:
        stats = self.results.get('statistics', {})
        v_stats = stats.get('velocity', {})
        p_stats = stats.get('pressure', {})
        w_stats = stats.get('wss', {})

        summary = f"""
        Inference Results Summary:
        ========================
        Velocity Field:
          Maximum Velocity: {v_stats.get('max', 0):.4f} m/s
          Mean Velocity: {v_stats.get('mean', 0):.4f} m/s
          Velocity Std Dev: {v_stats.get('std', 0):.4f} m/s

        Pressure Field:
          Maximum Pressure: {p_stats.get('max', 0):.2f} Pa
          Minimum Pressure: {p_stats.get('min', 0):.2f} Pa
          Mean Pressure: {p_stats.get('mean', 0):.2f} Pa

        Wall Shear Stress:
          Maximum WSS: {w_stats.get('max', 0):.4f} Pa
          Wall Mean WSS: {w_stats.get('wall_mean', 0):.4f} Pa

        Geometry Information:
          Total Points: {stats.get('geometry', {}).get('n_points', 0):,}
          Wall Points: {stats.get('geometry', {}).get('n_wall_points', 0):,}

        Inference Time: {self.results.get('inference_time', 0):.3f} seconds
        ========================
        """
        return summary


# ----------------------------------------------------------------------
# InferenceVisualizer (修正了目录创建问题)
# ----------------------------------------------------------------------
class InferenceVisualizer:
    """推理可视化器 - 高质量可视化 + CSV导出"""

    def __init__(self, output_dir: str = "inference_visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.vis_subdir = self.output_dir / "visualizations"
        self.vis_subdir.mkdir(exist_ok=True, parents=True)
        logger.info(f"可视化目录已创建: {self.vis_subdir}")

    def create_3d_velocity_plot(self, results: Dict, geometry_name: str) -> Optional[Path]:
        if not _HAS_PYVISTA:
            logger.warning("PyVista未安装，跳过3D速度图")
            return None
        try:
            self.vis_subdir.mkdir(exist_ok=True, parents=True)
            points = results['points']
            velocity_mag = results['velocity_magnitude']

            if len(points) > 5000:
                idx = np.random.choice(len(points), 5000, replace=False)
                points = points[idx]
                velocity_mag = velocity_mag[idx]

            cloud = pv.PolyData(points)
            cloud["velocity"] = velocity_mag

            plotter = pv.Plotter(off_screen=True, window_size=[1200, 900])
            plotter.add_points(cloud, scalars="velocity", cmap='jet', point_size=5,
                               render_points_as_spheres=True, show_scalar_bar=True,
                               scalar_bar_args={'title': 'Velocity (m/s)'})
            plotter.set_background('black')
            plotter.add_title(f"Velocity Field - {geometry_name}", font_size=16)
            plotter.add_axes()
            out_path = self.vis_subdir / f"{geometry_name}_3d_velocity.png"
            plotter.show(screenshot=str(out_path))
            logger.info(f"3D速度图已保存: {out_path}")
            return out_path
        except Exception as e:
            logger.warning(f"生成3D速度图失败: {e}")
            return None

    def create_3d_pressure_plot(self, results: Dict, geometry_name: str) -> Optional[Path]:
        if not _HAS_PYVISTA:
            return None
        try:
            self.vis_subdir.mkdir(exist_ok=True, parents=True)
            points = results['points']
            pressure = results['pressure']
            if len(points) > 5000:
                idx = np.random.choice(len(points), 5000, replace=False)
                points = points[idx]
                pressure = pressure[idx]
            cloud = pv.PolyData(points)
            cloud["pressure"] = pressure
            plotter = pv.Plotter(off_screen=True, window_size=[1200, 900])
            plotter.add_points(cloud, scalars="pressure", cmap='plasma', point_size=5,
                               render_points_as_spheres=True, show_scalar_bar=True,
                               scalar_bar_args={'title': 'Pressure (Pa)'})
            plotter.set_background('black')
            plotter.add_title(f"Pressure Field - {geometry_name}", font_size=16)
            plotter.add_axes()
            out_path = self.vis_subdir / f"{geometry_name}_3d_pressure.png"
            plotter.show(screenshot=str(out_path))
            logger.info(f"3D压力图已保存: {out_path}")
            return out_path
        except Exception as e:
            logger.warning(f"生成3D压力图失败: {e}")
            return None

    def create_3d_wss_plot(self, results: Dict, geometry_name: str) -> Optional[Path]:
        if not _HAS_PYVISTA:
            return None
        try:
            self.vis_subdir.mkdir(exist_ok=True, parents=True)
            points = results['points']
            wss = results['wss_magnitude']
            wall_mask = results['wall_mask']
            if not np.any(wall_mask):
                logger.warning("无壁面点，跳过WSS图")
                return None
            wall_points = points[wall_mask]
            wall_wss = wss[wall_mask]
            if len(wall_points) > 5000:
                idx = np.random.choice(len(wall_points), 5000, replace=False)
                wall_points = wall_points[idx]
                wall_wss = wall_wss[idx]
            cloud = pv.PolyData(wall_points)
            cloud["wss"] = wall_wss
            plotter = pv.Plotter(off_screen=True, window_size=[1200, 900])
            plotter.add_points(cloud, scalars="wss", cmap='hot', point_size=6,
                               render_points_as_spheres=True, show_scalar_bar=True,
                               scalar_bar_args={'title': 'WSS (Pa)'})
            plotter.set_background('black')
            plotter.add_title(f"WSS Distribution - {geometry_name}", font_size=16)
            plotter.add_axes()
            out_path = self.vis_subdir / f"{geometry_name}_3d_wss.png"
            plotter.show(screenshot=str(out_path))
            logger.info(f"3D WSS图已保存: {out_path}")
            return out_path
        except Exception as e:
            logger.warning(f"生成3D WSS图失败: {e}")
            return None

    def create_statistics_plots(self, results: Dict, geometry_name: str) -> List[Path]:
        paths = []
        try:
            self.vis_subdir.mkdir(exist_ok=True, parents=True)

            points = results['points']
            x = points[:, 0]
            vel = results['velocity_magnitude']
            pres = results['pressure']
            wss = results['wss_magnitude']
            wall_mask = results['wall_mask']

            # 直方图
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            axes = axes.flatten()

            axes[0].hist(vel, bins=50, alpha=0.7, color='blue', edgecolor='black')
            axes[0].set_xlabel('Velocity (m/s)')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Velocity Distribution')
            axes[0].grid(True, alpha=0.3)

            axes[1].hist(pres, bins=50, alpha=0.7, color='red', edgecolor='black')
            axes[1].set_xlabel('Pressure (Pa)')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Pressure Distribution')
            axes[1].grid(True, alpha=0.3)

            axes[2].hist(wss[wall_mask] if np.any(wall_mask) else wss, bins=50,
                         alpha=0.7, color='orange', edgecolor='black')
            axes[2].set_xlabel('WSS (Pa)')
            axes[2].set_ylabel('Frequency')
            axes[2].set_title('WSS Distribution (wall points)')
            axes[2].grid(True, alpha=0.3)

            axes[3].axis('off')
            stats = results.get('statistics', {})
            text = f"Velocity: max={stats['velocity']['max']:.3f}, mean={stats['velocity']['mean']:.3f}\n" \
                   f"Pressure: max={stats['pressure']['max']:.1f}, min={stats['pressure']['min']:.1f}\n" \
                   f"WSS: max={stats['wss']['max']:.3f}, wall mean={stats['wss']['wall_mean']:.3f}\n" \
                   f"Points: total={stats['geometry']['n_points']}, wall={stats['geometry']['n_wall_points']}"
            axes[3].text(0.1, 0.5, text, transform=axes[3].transAxes, fontsize=12,
                         verticalalignment='center', fontfamily='monospace')

            plt.suptitle(f'Field Statistics - {geometry_name}', fontsize=14)
            plt.tight_layout()
            hist_path = self.vis_subdir / f"{geometry_name}_histograms.png"
            plt.savefig(hist_path, dpi=150, bbox_inches='tight')
            plt.close()
            paths.append(hist_path)

            # 沿X轴趋势图
            fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
            n_bins = 50
            bin_edges = np.linspace(x.min(), x.max(), n_bins+1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:])/2
            vel_means = []
            pres_means = []
            wss_means = []
            for i in range(n_bins):
                mask = (x >= bin_edges[i]) & (x < bin_edges[i+1])
                vel_means.append(np.mean(vel[mask]) if np.any(mask) else np.nan)
                pres_means.append(np.mean(pres[mask]) if np.any(mask) else np.nan)
                wss_means.append(np.mean(wss[mask & wall_mask]) if np.any(mask & wall_mask) else np.nan)

            axes[0].plot(bin_centers, vel_means, 'b-', linewidth=2)
            axes[0].set_ylabel('Velocity (m/s)')
            axes[0].set_title('Velocity along X (binned mean)')
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(bin_centers, pres_means, 'r-', linewidth=2)
            axes[1].set_ylabel('Pressure (Pa)')
            axes[1].set_title('Pressure along X')
            axes[1].grid(True, alpha=0.3)

            axes[2].plot(bin_centers, wss_means, 'orange', linewidth=2)
            axes[2].set_xlabel('X (m)')
            axes[2].set_ylabel('WSS (Pa)')
            axes[2].set_title('WSS along X (wall points only)')
            axes[2].grid(True, alpha=0.3)

            plt.suptitle(f'X-Axis Trends - {geometry_name}', fontsize=14)
            plt.tight_layout()
            trend_path = self.vis_subdir / f"{geometry_name}_x_trends.png"
            plt.savefig(trend_path, dpi=150, bbox_inches='tight')
            plt.close()
            paths.append(trend_path)

            logger.info(f"统计图已保存: {paths}")
            return paths
        except Exception as e:
            logger.error(f"生成统计图失败: {e}")
            return paths

    def create_all_visualizations(self, results: Dict, geometry_name: str) -> Dict:
        vis_files = {}
        vis_files['3d_velocity'] = self.create_3d_velocity_plot(results, geometry_name)
        vis_files['3d_pressure'] = self.create_3d_pressure_plot(results, geometry_name)
        vis_files['3d_wss'] = self.create_3d_wss_plot(results, geometry_name)
        vis_files['statistics'] = self.create_statistics_plots(results, geometry_name)
        return vis_files

    def export_to_csv(self, results: Dict, geometry_name: str, output_dir: Path) -> Optional[Path]:
        try:
            points = results['points']
            velocity = results['velocity']
            vel_mag = results['velocity_magnitude']
            pressure = results['pressure']
            wss_mag = results['wss_magnitude']
            wall_mask = results['wall_mask']

            df = pd.DataFrame({
                'x': points[:, 0],
                'y': points[:, 1],
                'z': points[:, 2],
                'u': velocity[:, 0],
                'v': velocity[:, 1],
                'w': velocity[:, 2],
                'velocity_magnitude': vel_mag,
                'pressure': pressure,
                'wss_magnitude': wss_mag,
                'wall_mask': wall_mask.astype(int)
            })
            csv_path = output_dir / f"{geometry_name}_predictions.csv"
            df.to_csv(csv_path, index=False)
            logger.info(f"CSV已导出: {csv_path}")
            return csv_path
        except Exception as e:
            logger.error(f"导出CSV失败: {e}")
            return None


# ----------------------------------------------------------------------
# InferenceManager (整合通用STL支持)
# ----------------------------------------------------------------------
class InferenceManager:
    """推理管理器 - 整合各组件，支持默认目录和交互"""

    def __init__(self, output_base: str = "pinn_results/inference"):
        self.output_base = Path(output_base)
        self.output_base.mkdir(exist_ok=True, parents=True)

        self.default_stl_dir = Path("pinn_results/stl_output/stl_files")
        self.default_model_dir = Path("pinn_results/training/checkpoints")
        self.default_results_dir = Path("pinn_results/results")

        self.model_loader = PINNModelLoader()
        self.geometry_processor = STLGeometryProcessor()
        self.param_estimator = GeometryParameterEstimator()
        self.inference_engine = None
        self.visualizer = InferenceVisualizer(str(self.output_base))

        logger.info("推理管理器初始化完成")

    def _save_estimated_params(self, params: Dict, base_name: str, output_dir: Path):
        """将估计的几何参数保存为CSV"""
        df = pd.DataFrame([params])
        csv_path = output_dir / f"{base_name}_estimated_params.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"估计的几何参数已保存: {csv_path}")

    def run_inference_on_stl(self,
                             stl_file: str,
                             model_checkpoint: str,
                             output_dir: Optional[str] = None,
                             geometry_params: Optional[List[float]] = None,
                             geometry_name: str = None,
                             stl_type: str = 'auto') -> Dict:
        """
        在STL文件上运行推理
        stl_type: 'parametric', 'generic', 'auto'
        """
        try:
            if geometry_name is None:
                geometry_name = Path(stl_file).stem

            if output_dir is None:
                output_dir = self.output_base
            else:
                output_dir = Path(output_dir)
                output_dir.mkdir(exist_ok=True, parents=True)

            print(f"\n{'='*60}")
            print(f"开始推理: {geometry_name}")
            print(f"{'='*60}")
            print(f"STL文件: {stl_file}")
            print(f"模型检查点: {model_checkpoint}")
            print(f"输出目录: {output_dir}")

            # 加载模型
            print("\n[1/6] 加载模型...")
            if not self.model_loader.load_model_from_checkpoint(model_checkpoint):
                logger.error("模型加载失败")
                return {}

            # 处理STL
            print("[2/6] 处理STL几何体...")
            if not self.geometry_processor.load_stl_file(stl_file):
                logger.error("STL文件处理失败")
                return {}

            # 确定几何参数和TSC模式
            if geometry_params is not None:
                params = self.param_estimator.get_params(Path(stl_file), geometry_params)
                mode = 'parametric'
                logger.info("用户提供几何参数，使用参数化模式")
            else:
                # 自动判断类型
                if stl_type == 'auto':
                    is_parametric = self.geometry_processor.is_parametric_stl(Path(stl_file))
                    if is_parametric:
                        mode = 'parametric'
                        params = self.param_estimator.get_params(Path(stl_file), None)
                        logger.info("检测为参数化STL，使用文件名解析参数")
                    else:
                        mode = 'measured'
                        logger.info("检测为通用STL，将从几何估计参数")
                        params = self.geometry_processor.estimate_parameters_from_stl()
                        self._save_estimated_params(params, geometry_name, output_dir)
                elif stl_type == 'parametric':
                    mode = 'parametric'
                    params = self.param_estimator.get_params(Path(stl_file), None)
                else:  # 'generic'
                    mode = 'measured'
                    params = self.geometry_processor.estimate_parameters_from_stl()
                    self._save_estimated_params(params, geometry_name, output_dir)

            # 将估算的r_max和length加入params
            if 'r_max' not in params:
                params['r_max'] = self.geometry_processor.r_max
                params['length'] = self.geometry_processor.length

            print(f"   几何参数: S1={params['S1']:.3f}, S3={params['S3']:.3f}, S4={params['S4']:.3f}, A={params['A']:.3f}")

            # 生成内部点
            print("[3/6] 生成内部采样点...")
            points = self.geometry_processor.generate_internal_points_smart(n_points=5000)
            if len(points) < 100:
                logger.error(f"点生成失败，仅生成 {len(points)} 个点")
                return {}
            print(f"  已生成 {len(points):,} 个采样点")

            # 计算TSC
            print("[4/6] 计算TSC特征...")
            tsc_features = self.geometry_processor.compute_tsc_features(points, params, mode=mode)
            d_wall = tsc_features[:, 0]
            print(f"  d_wall范围: [{d_wall.min():.3f}, {d_wall.max():.3f}]")
            print(f"  壁面点比例: {np.mean(d_wall < 0.1):.1%}")

            # 推理
            print("[5/6] 执行模型推理...")
            lambda_params = np.array([params['S1'], params['S3'], params['S4'], params['A']])
            self.inference_engine = InferenceEngine(self.model_loader)
            results = self.inference_engine.predict(points, tsc_features, lambda_params)

            if not results:
                logger.error("推理失败")
                return {}

            # 保存结果和可视化
            print("[6/6] 保存结果和可视化...")
            save_dir = self.inference_engine.save_results(output_dir, geometry_name)
            if save_dir:
                self.visualizer.create_all_visualizations(results, geometry_name)
                self.visualizer.export_to_csv(results, geometry_name, save_dir)

            self._print_final_summary(results, geometry_name, save_dir)
            return results

        except Exception as e:
            logger.error(f"推理流程失败: {e}")
            traceback.print_exc()
            return {}

    def run_inference_on_existing_prediction(self, prediction_file: str, output_dir: Optional[str] = None) -> Dict:
        """分析现有预测文件，重新生成可视化并导出CSV"""
        try:
            prediction_file = Path(prediction_file)
            if not prediction_file.exists():
                logger.error(f"预测文件不存在: {prediction_file}")
                return {}

            geometry_name = prediction_file.parent.name
            if output_dir is None:
                output_dir = self.output_base / "analysis"
            else:
                output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True, parents=True)

            print(f"\n分析现有预测: {prediction_file}")
            print(f"输出目录: {output_dir}")

            data = np.load(prediction_file)
            results = {
                'points': data['points'],
                'velocity': data['velocity'],
                'velocity_magnitude': data['velocity_magnitude'],
                'pressure': data['pressure'].flatten() if 'pressure' in data else None,
                'wss_magnitude': data['wss_magnitude'] if 'wss_magnitude' in data else np.zeros(len(data['points'])),
                'wall_mask': data['wall_mask'] if 'wall_mask' in data else None,
                'tsc_features': data['tsc_features'] if 'tsc_features' in data else None
            }

            if results['pressure'] is None:
                results['pressure'] = np.zeros(len(results['points']))
            if results['wall_mask'] is None:
                if 'tsc_features' in results and results['tsc_features'] is not None:
                    d_wall = results['tsc_features'][:, 0]
                    results['wall_mask'] = d_wall < np.percentile(d_wall, 5)
                else:
                    results['wall_mask'] = np.zeros(len(results['points']), dtype=bool)

            inference_engine = InferenceEngine(self.model_loader)
            results['statistics'] = inference_engine._compute_detailed_statistics(results)

            self.visualizer.create_all_visualizations(results, geometry_name)
            self.visualizer.export_to_csv(results, geometry_name, output_dir)

            print(f"\n分析完成！")
            print(f"几何体: {geometry_name}")
            print(f"可视化已保存至: {self.visualizer.vis_subdir}")
            print(f"CSV已保存至: {output_dir}")

            return results

        except Exception as e:
            logger.error(f"分析失败: {e}")
            traceback.print_exc()
            return {}

    def _print_final_summary(self, results: Dict, geometry_name: str, save_dir: Path):
        stats = results.get('statistics', {})
        v_stats = stats.get('velocity', {})
        p_stats = stats.get('pressure', {})
        w_stats = stats.get('wss', {})

        print(f"\n{'='*60}")
        print("推理成功完成！")
        print(f"{'='*60}")
        print(f"几何体: {geometry_name}")
        print(f"处理点数: {len(results['points']):,}")
        print(f"推理时间: {results.get('inference_time', 0):.3f} 秒")
        print(f"\n速度场:")
        print(f"  最大速度: {v_stats.get('max', 0):.4f} m/s")
        print(f"  平均速度: {v_stats.get('mean', 0):.4f} m/s")
        print(f"\n压力场:")
        print(f"  最大压力: {p_stats.get('max', 0):.2f} Pa")
        print(f"  最小压力: {p_stats.get('min', 0):.2f} Pa")
        print(f"\n壁面剪切应力:")
        print(f"  最大WSS: {w_stats.get('max', 0):.4f} Pa")
        print(f"  壁面平均WSS: {w_stats.get('wall_mean', 0):.4f} Pa")
        print(f"\n结果保存至: {save_dir}")
        print(f"{'='*60}")


# ----------------------------------------------------------------------
# 交互菜单
# ----------------------------------------------------------------------
def run_interactive():
    """菜单式交互主程序"""
    manager = InferenceManager()

    while True:
        print("\n" + "="*60)
        print("PINN模型推理系统 (增强版 - 支持通用STL)")
        print("="*60)
        print("1. 从STL文件进行推理 (使用默认目录)")
        print("2. 分析已有预测文件 (默认目录 pinn_results/results)")
        print("3. 退出")
        print("="*60)

        choice = input("请选择操作 (1-3): ").strip()

        if choice == '1':
            # 选择STL文件
            stl_dir = manager.default_stl_dir
            if not stl_dir.exists():
                print(f"默认STL目录不存在: {stl_dir}")
                custom = input("请输入STL文件路径: ").strip()
                if not custom:
                    continue
                stl_files = [Path(custom)]
            else:
                stl_files = list(stl_dir.glob("*.stl"))
                if not stl_files:
                    print(f"默认目录中未找到STL文件: {stl_dir}")
                    continue
                print("\n可用的STL文件:")
                for i, f in enumerate(stl_files, 1):
                    print(f"{i}. {f.name}")
                file_choice = input("请选择文件编号 (或直接输入路径): ").strip()
                if file_choice.isdigit():
                    idx = int(file_choice) - 1
                    if 0 <= idx < len(stl_files):
                        stl_path = stl_files[idx]
                    else:
                        print("无效编号")
                        continue
                else:
                    stl_path = Path(file_choice)
                    if not stl_path.exists():
                        print("文件不存在")
                        continue

            # 选择模型文件
            model_dir = manager.default_model_dir
            if not model_dir.exists():
                print(f"默认模型目录不存在: {model_dir}")
                model_path = input("请输入模型检查点路径: ").strip()
                if not model_path:
                    continue
                model_files = [Path(model_path)]
            else:
                model_files = list(model_dir.glob("*.pth")) + list(model_dir.glob("*.pt")) + list(model_dir.glob("*.ckpt"))
                if not model_files:
                    print(f"默认目录中未找到模型文件: {model_dir}")
                    continue
                print("\n可用的模型文件:")
                for i, f in enumerate(model_files, 1):
                    print(f"{i}. {f.name}")
                file_choice = input("请选择文件编号 (或直接输入路径): ").strip()
                if file_choice.isdigit():
                    idx = int(file_choice) - 1
                    if 0 <= idx < len(model_files):
                        model_path = model_files[idx]
                    else:
                        print("无效编号")
                        continue
                else:
                    model_path = Path(file_choice)
                    if not model_path.exists():
                        print("文件不存在")
                        continue

            # 输出目录
            out_dir = input(f"输出目录 (直接回车使用默认: {manager.output_base}): ").strip()
            if not out_dir:
                out_dir = manager.output_base

            # STL类型
            stl_type_choice = input("STL类型? (1)参数化生成 (2)通用几何 (3)自动检测 [默认自动]: ").strip()
            if stl_type_choice == '1':
                stl_type = 'parametric'
            elif stl_type_choice == '2':
                stl_type = 'generic'
            else:
                stl_type = 'auto'

            # 几何参数（可选）
            use_params = input("是否手动提供几何参数? (y/n, 默认n): ").strip().lower()
            params = None
            if use_params == 'y':
                try:
                    s1 = float(input("S1: "))
                    s3 = float(input("S3: "))
                    s4 = float(input("S4: "))
                    a = float(input("A: "))
                    params = [s1, s3, s4, a]
                    # 手动提供参数时，强制使用参数化模式
                    stl_type = 'parametric'
                except:
                    print("输入无效，将使用自动模式")

            manager.run_inference_on_stl(str(stl_path), str(model_path), out_dir, params, stl_type=stl_type)

        elif choice == '2':
            results_dir = manager.default_results_dir
            if not results_dir.exists():
                print(f"默认结果目录不存在: {results_dir}")
                pred_file = input("请输入predictions.npz文件路径: ").strip()
                if not pred_file:
                    continue
                pred_files = [Path(pred_file)]
            else:
                geom_dirs = [d for d in results_dir.iterdir() if d.is_dir()]
                if not geom_dirs:
                    print(f"默认目录中未找到几何体结果: {results_dir}")
                    continue
                print("\n可用的几何体结果:")
                for i, d in enumerate(geom_dirs, 1):
                    print(f"{i}. {d.name}")
                file_choice = input("请选择编号 (或直接输入路径): ").strip()
                if file_choice.isdigit():
                    idx = int(file_choice) - 1
                    if 0 <= idx < len(geom_dirs):
                        pred_file = geom_dirs[idx] / "predictions.npz"
                    else:
                        print("无效编号")
                        continue
                else:
                    pred_file = Path(file_choice)
                    if not pred_file.exists():
                        print("文件不存在")
                        continue

            out_dir = input(f"输出目录 (直接回车使用默认: {manager.output_base / 'analysis'}): ").strip()
            if not out_dir:
                out_dir = manager.output_base / "analysis"

            manager.run_inference_on_existing_prediction(str(pred_file), out_dir)

        elif choice == '3':
            print("感谢使用，再见！")
            break
        else:
            print("无效选择，请重新输入")

        input("\n按回车键继续...")


# ----------------------------------------------------------------------
# 命令行接口
# ----------------------------------------------------------------------
def run_inference_cli():
    parser = argparse.ArgumentParser(description="PINN模型推理模块 (增强版 - 支持通用STL)")
    subparsers = parser.add_subparsers(dest='command', help='可用命令')

    # STL推理命令
    stl_parser = subparsers.add_parser('stl', help='在STL文件上推理')
    stl_parser.add_argument('--stl-file', required=True, help='STL文件路径')
    stl_parser.add_argument('--model-checkpoint', required=True, help='模型检查点路径')
    stl_parser.add_argument('--output-dir', default=None, help='输出目录 (默认: pinn_results/inference)')
    stl_parser.add_argument('--geometry-name', help='几何体名称')
    stl_parser.add_argument('--params', nargs=4, type=float, metavar=('S1', 'S3', 'S4', 'A'),
                           help='几何参数 (S1 S3 S4 A)')
    stl_parser.add_argument('--stl-type', choices=['parametric', 'generic', 'auto'], default='auto',
                           help='STL类型: parametric(参数化), generic(通用), auto(自动检测)')

    # 分析现有预测命令
    analyze_parser = subparsers.add_parser('analyze', help='分析现有预测')
    analyze_parser.add_argument('--prediction-file', required=True, help='预测数据文件路径 (predictions.npz)')
    analyze_parser.add_argument('--output-dir', default=None, help='输出目录 (默认: pinn_results/inference/analysis)')

    args = parser.parse_args()

    manager = InferenceManager()

    if args.command == 'stl':
        manager.run_inference_on_stl(
            stl_file=args.stl_file,
            model_checkpoint=args.model_checkpoint,
            output_dir=args.output_dir,
            geometry_params=args.params,
            geometry_name=args.geometry_name,
            stl_type=args.stl_type
        )
    elif args.command == 'analyze':
        manager.run_inference_on_existing_prediction(
            prediction_file=args.prediction_file,
            output_dir=args.output_dir
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_inference_cli()
    else:
        run_interactive()