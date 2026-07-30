"""
PINN数据加载和处理模块
处理几何生成器输出的数据，准备PINN训练
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import json
import logging
from advanced_geometry_generator import AdvancedGeometryGenerator

logger = logging.getLogger(__name__)


class PINNDataset:
    """
    PINN数据集类
    加载和处理几何生成器数据
    """

    def __init__(self,
                 data_dir: str,
                 normalize: bool = True):
        self.data_dir = Path(data_dir)
        self.normalize = normalize
        self.geometries = []
        self.data_stats = {}

        # 特征名称
        self.feature_names = [
            'x', 'y', 'z',  # 3D坐标
            'S1', 'S3', 'S4', 'A',  # 几何参数λ
            'd_wall', 'A_r', 'd_cl',  # TSC特征1-3
            'c_hat_x', 'c_hat_y', 'c_hat_z',  # TSC特征4-6（中心线方向）
            'r_y', 'r_z',  # TSC特征7-8
            'd_cl_d_wall', 'r_y_d_wall', 'r_z_d_wall',  # TSC特征9-11（交互）
            'd_cl_r_y', 'd_cl_r_z',  # TSC特征12-13
            'd_cl_sq'  # TSC特征14（平方）
        ]
#
    def load_geometry(self, geometry_path: str) -> Dict[str, Any]:
        geometry_path = Path(geometry_path)

        points_data = np.load(geometry_path / 'points.npz')
        points = points_data['points']
        tsc_features = points_data['tsc_features']

        with open(geometry_path / 'geometry_info.json', 'r') as f:
            geometry_info = json.load(f)

        params = geometry_info['parameters']
        lambda_params = np.array([params['S1'], params['S3'], params['S4'], params['A']])

        # 读取入口速度（若无，使用全局 v_max，但这里暂用默认值，后续在 prepare 中传入）
        # 为了灵活性，我们不在 load_geometry 中硬编码 v_max，而是留到 prepare 时传入
        # 但可以将几何体名称等信息存储，以便后续查询
        geometry_data = {
            'name': geometry_info['name'],
            'points': points,
            'features': None,  # 将在 prepare 中构建
            'tsc_features': tsc_features,
            'lambda_params': lambda_params,
            'info': geometry_info,
            'n_points': len(points)
        }
        return geometry_data
#
    # def load_geometry(self, geometry_path: str) -> Dict[str, Any]:
    #     """
    #     加载单个几何体数据
    #
    #     Args:
    #         geometry_path: 几何体目录路径
    #
    #     Returns:
    #         geometry_data: 几何体数据字典
    #     """
    #     geometry_path = Path(geometry_path)
    #
    #     # 加载点数据和TSC特征
    #     points_data = np.load(geometry_path / 'points.npz')
    #     points = points_data['points']
    #     tsc_features = points_data['tsc_features']
    #
    #     # 加载几何信息
    #     with open(geometry_path / 'geometry_info.json', 'r') as f:
    #         geometry_info = json.load(f)
    #
    #     # 提取几何参数
    #     params = geometry_info['parameters']
    #     lambda_params = np.array([
    #         params['S1'], params['S3'], params['S4'], params['A']
    #     ])
    #
    #     # 为所有点重复几何参数
    #     n_points = len(points)
    #     lambda_array = np.tile(lambda_params, (n_points, 1))
    #
    #     # 构建完整特征数组
    #     features = np.concatenate([
    #         points,  # 3D坐标
    #         lambda_array,  # 几何参数
    #         tsc_features  # TSC特征
    #     ], axis=1)
    #
    #     geometry_data = {
    #         'name': geometry_info['name'],
    #         'points': points,
    #         'features': features,
    #         'tsc_features': tsc_features,
    #         'lambda_params': lambda_params,
    #         'info': geometry_info
    #     }
    #
    #     return geometry_data

    def load_all_geometries(self,
                            geometry_dir: str,
                            max_geometries: Optional[int] = None) -> List[Dict]:
        """
        加载所有几何体数据

        Args:
            geometry_dir: 几何体根目录
            max_geometries: 最大几何体数量

        Returns:
            geometries: 几何体数据列表
        """
        geometry_dir = Path(geometry_dir)
        geometry_folders = sorted([f for f in geometry_dir.iterdir() if f.is_dir()])

        if max_geometries:
            geometry_folders = geometry_folders[:max_geometries]

        self.geometries = []

        for folder in geometry_folders:
            try:
                geometry_data = self.load_geometry(folder)
                self.geometries.append(geometry_data)
                logger.info(f"加载几何体: {geometry_data['name']} - {len(geometry_data['points'])} 点")
            except Exception as e:
                logger.error(f"加载几何体失败 {folder}: {e}")

        # 计算统计数据（用于归一化）
        if self.normalize and self.geometries:
            self._compute_statistics()

        return self.geometries

    def _compute_statistics(self):
        """计算数据集统计信息用于归一化"""
        # 收集所有特征
        all_features = []
        for geom in self.geometries:
            all_features.append(geom['features'])

        all_features = np.concatenate(all_features, axis=0)

        # 计算均值和标准差
        self.data_stats = {
            'mean': all_features.mean(axis=0),
            'std': all_features.std(axis=0),
            'min': all_features.min(axis=0),
            'max': all_features.max(axis=0)
        }

        # 避免除零
        self.data_stats['std'][self.data_stats['std'] == 0] = 1.0

        logger.info(f"数据统计: 均值={self.data_stats['mean'].shape}, 标准差={self.data_stats['std'].shape}")

    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        """特征归一化"""
        if not self.normalize or 'mean' not in self.data_stats:
            return features

        return (features - self.data_stats['mean']) / (self.data_stats['std'] + 1e-8)

    def denormalize_features(self, features_norm: np.ndarray) -> np.ndarray:
        """特征反归一化"""
        if not self.normalize or 'mean' not in self.data_stats:
            return features_norm

        return features_norm * self.data_stats['std'] + self.data_stats['mean']
#
    def prepare_training_data(self, split_ratio=0.8, shuffle=True,
                              inlet_velocities=None, default_inlet_velocity=0.12,
                              inlet_pressures=None, default_inlet_pressure=4000.0):
        """
        准备训练/验证数据，返回同步的数据字典和边界条件字典。
        Args:
            split_ratio: 训练集比例
            shuffle: 是否打乱
            inlet_velocities: 字典，几何体名称 -> 入口最大速度 (m/s)
            default_inlet_velocity: 默认入口最大速度
            inlet_pressures: 字典，几何体名称 -> 入口压力目标 (Pa)
            default_inlet_pressure: 默认入口压力目标
        Returns:
            { 'train': { 'points', 'features', 'tsc', 'lambda', 'geometry_id' },
              'val': { ... },
              'boundary_train': { ... },
              'boundary_val': { ... },
              'stats': self.data_stats }
        """
        if not self.geometries:
            raise ValueError("没有加载几何体数据")

        if inlet_velocities is None:
            inlet_velocities = {}
        if inlet_pressures is None:
            inlet_pressures = {}

        # 收集所有几何体的数据
        all_points = []
        all_features = []
        all_tsc = []
        all_lambda = []
        all_geom_ids_int = []
        geom_name_to_id = {}

        # 边界条件收集容器，新增 p_inlet_target
        bc_arrays = {
            'inlet_mask': [], 'outlet_mask': [], 'wall_mask': [],
            'u_inlet': [], 'p_outlet': [], 'd_wall': [], 'flow_rate_target': [],
            'u_in_mean': [], 'p_inlet_target': []  # 新增
        }
        all_cross_section_masks = []

        for geom in self.geometries:
            points = geom['points']
            tsc = geom['tsc_features']
            lambda_params = geom['lambda_params']
            lambda_repeated = np.tile(lambda_params, (len(points), 1))
            geom_name = geom['name']
            n_points = len(points)

            # 分配几何体ID
            if geom_name not in geom_name_to_id:
                geom_name_to_id[geom_name] = len(geom_name_to_id)
            geom_id_int = geom_name_to_id[geom_name]
            all_geom_ids_int.append(np.full(n_points, geom_id_int, dtype=np.int32))

            all_points.append(points)
            all_tsc.append(tsc)
            all_lambda.append(lambda_repeated)

            # 构建完整特征
            features = np.concatenate([points, lambda_repeated, tsc], axis=1)
            all_features.append(features)

            # 确定该几何体的入口速度和压力
            inlet_velocity = inlet_velocities.get(geom_name, default_inlet_velocity)
            inlet_pressure = inlet_pressures.get(geom_name, default_inlet_pressure)
            u_in_mean = 0.5 * inlet_velocity  # 平均速度

            # 为该几何体生成边界条件
            bc = self.create_boundary_conditions(geom, inlet_velocity=inlet_velocity)

            # 生成个性化入口压力目标数组（仅在入口掩码处赋值）
            p_inlet_target = np.zeros(n_points, dtype=np.float32)
            if 'inlet_mask' in bc:
                inlet_mask_bool = bc['inlet_mask'].astype(bool)
                p_inlet_target[inlet_mask_bool] = inlet_pressure
            bc_arrays['p_inlet_target'].append(p_inlet_target)

            # 收集其他边界数组
            for key in bc_arrays.keys():
                if key == 'p_inlet_target':
                    continue  # 已处理
                if key in bc:
                    val = bc[key]
                    if isinstance(val, np.ndarray) and len(val) == n_points:
                        bc_arrays[key].append(val)
                    elif key in ['flow_rate_target', 'u_in_mean']:
                        bc_arrays[key].append(np.full(n_points, val, dtype=np.float32))
                    else:
                        # 缺失时创建默认零数组
                        if key == 'u_inlet':
                            bc_arrays[key].append(np.zeros((n_points, 3), dtype=np.float32))
                        else:
                            bc_arrays[key].append(np.zeros(n_points, dtype=np.float32))
                else:
                    if key == 'u_inlet':
                        bc_arrays[key].append(np.zeros((n_points, 3), dtype=np.float32))
                    else:
                        bc_arrays[key].append(np.zeros(n_points, dtype=np.float32))

            # 处理截面掩码
            if 'cross_section_masks' in bc:
                masks = bc['cross_section_masks']  # list of 1D arrays
                section_masks = np.stack(masks, axis=0)  # [num_sections, n_points]
                all_cross_section_masks.append(section_masks)
            else:
                all_cross_section_masks.append(np.zeros((10, n_points), dtype=np.float32))

        # 拼接所有数据
        points_array = np.concatenate(all_points, axis=0)
        features_array = np.concatenate(all_features, axis=0)
        tsc_array = np.concatenate(all_tsc, axis=0)
        lambda_array = np.concatenate(all_lambda, axis=0)
        geometry_ids_int = np.concatenate(all_geom_ids_int, axis=0)

        # 拼接边界条件
        bc_global = {}
        for key, lists in bc_arrays.items():
            if key == 'u_inlet':
                bc_global[key] = np.concatenate(lists, axis=0)
            else:
                bc_global[key] = np.concatenate(lists, axis=0)

        if all_cross_section_masks:
            bc_global['cross_section_masks'] = np.concatenate(all_cross_section_masks, axis=1)

        # 计算统计信息
        self.data_stats = {
            'mean': features_array.mean(axis=0),
            'std': features_array.std(axis=0),
            'min': features_array.min(axis=0),
            'max': features_array.max(axis=0)
        }
        self.data_stats['std'][self.data_stats['std'] == 0] = 1.0
        logger.info(f"数据统计已计算: 均值={self.data_stats['mean'].shape}, 标准差={self.data_stats['std'].shape}")

        # 可选归一化
        if self.normalize:
            features_array = self.normalize_features(features_array)

        # 同步打乱
        n_total = len(points_array)
        indices = np.random.permutation(n_total) if shuffle else np.arange(n_total)

        points_array = points_array[indices]
        features_array = features_array[indices]
        tsc_array = tsc_array[indices]
        lambda_array = lambda_array[indices]
        geometry_ids_int = geometry_ids_int[indices]

        for key in bc_global:
            if key == 'cross_section_masks':
                bc_global[key] = bc_global[key][:, indices]
            elif key == 'u_inlet':
                bc_global[key] = bc_global[key][indices]
            else:
                bc_global[key] = bc_global[key][indices]

        n_train = int(n_total * split_ratio)
        train_data = {
            'points': points_array[:n_train],
            'features': features_array[:n_train],
            'tsc': tsc_array[:n_train],
            'lambda': lambda_array[:n_train],
            'geometry_id': geometry_ids_int[:n_train]
        }
        val_data = {
            'points': points_array[n_train:],
            'features': features_array[n_train:],
            'tsc': tsc_array[n_train:],
            'lambda': lambda_array[n_train:],
            'geometry_id': geometry_ids_int[n_train:]
        }

        # 划分边界条件
        boundary_train = {}
        boundary_val = {}
        for key in bc_global:
            if key == 'cross_section_masks':
                boundary_train[key] = bc_global[key][:, :n_train]
                boundary_val[key] = bc_global[key][:, n_train:]
            elif key == 'u_inlet':
                boundary_train[key] = bc_global[key][:n_train]
                boundary_val[key] = bc_global[key][n_train:]
            else:
                boundary_train[key] = bc_global[key][:n_train]
                boundary_val[key] = bc_global[key][n_train:]

        logger.info(f"数据划分: 训练集={n_train}, 验证集={n_total - n_train}")
        return {
            'train': train_data,
            'val': val_data,
            'boundary_train': boundary_train,
            'boundary_val': boundary_val,
            'stats': self.data_stats
        }
#
########

    def create_boundary_conditions(self, geometry_data: Dict[str, Any],
                                   inlet_velocity: float = 0.12) -> Dict[str, np.ndarray]:
        """
        创建边界条件。
        Args:
            geometry_data: 几何体数据字典（包含 'points', 'tsc_features', 'info' 等）
            inlet_velocity: 该几何体的入口最大速度 (m/s)
        Returns:
            包含各边界条件数组的字典，包括 'u_in_mean' 标量
        """
        points = geometry_data['points']
        tsc_features = geometry_data['tsc_features']
        n_points = len(points)

        u_in_mean = 0.5 * inlet_velocity  # 平均速度

        # 计算入口、出口、壁面掩码（与原逻辑相同）
        x_coords = points[:, 0]
        x_min, x_max = x_coords.min(), x_coords.max()
        x_range = x_max - x_min
        inlet_threshold = x_min + 0.05 * x_range
        inlet_mask = (x_coords <= inlet_threshold).astype(np.float32)
        if inlet_mask.sum() == 0:
            sorted_idx = np.argsort(x_coords)
            n_inlet = max(10, int(0.05 * n_points))
            inlet_mask = np.zeros(n_points, dtype=np.float32)
            inlet_mask[sorted_idx[:n_inlet]] = 1.0

        outlet_threshold = x_max - 0.05 * x_range
        outlet_mask = (x_coords >= outlet_threshold).astype(np.float32)
        if outlet_mask.sum() == 0:
            sorted_idx = np.argsort(x_coords)
            n_outlet = max(10, int(0.05 * n_points))
            outlet_mask = np.zeros(n_points, dtype=np.float32)
            outlet_mask[sorted_idx[-n_outlet:]] = 1.0

        d_wall = tsc_features[:, 0]
        wall_mask = (d_wall <= 0.05).astype(np.float32)

        # 入口速度剖面（使用 inlet_velocity）
        u_inlet = np.zeros((n_points, 3), dtype=np.float32)
        if inlet_mask.sum() > 0:
            r_y = tsc_features[inlet_mask.astype(bool), 6]
            r_z = tsc_features[inlet_mask.astype(bool), 7]
            radial_dist = np.sqrt(r_y ** 2 + r_z ** 2)
            max_radial = radial_dist.max() if radial_dist.size > 0 else 1.0
            if max_radial > 1e-6:
                r_norm = radial_dist / max_radial
                u_magnitude = inlet_velocity * (1 - r_norm ** 2)
                c_hat = tsc_features[inlet_mask.astype(bool), 3:6]
                u_inlet[inlet_mask.astype(bool)] = c_hat * u_magnitude[:, np.newaxis]
            else:
                u_inlet[inlet_mask.astype(bool), 0] = inlet_velocity

        # 出口压力（零）
        p_outlet = np.zeros(n_points, dtype=np.float32)

        # 流量目标（使用 u_in_mean）
        inlet_r_y = tsc_features[inlet_mask.astype(bool), 6]
        inlet_r_z = tsc_features[inlet_mask.astype(bool), 7]
        max_radial_inlet = np.sqrt(inlet_r_y ** 2 + inlet_r_z ** 2).max() if inlet_r_y.size > 0 else 0.006
        inlet_points = points[inlet_mask.astype(bool)]
        if inlet_points.shape[0] > 0:
            y_range = inlet_points[:, 1].max() - inlet_points[:, 1].min()
            z_range = inlet_points[:, 2].max() - inlet_points[:, 2].min()
            estimated_radius = max(y_range, z_range) / 2
            radius = (max_radial_inlet + estimated_radius) / 2
        else:
            radius = 0.006
        inlet_area = np.pi * radius ** 2
        flow_rate_target = u_in_mean * inlet_area

        # 截面掩码（沿血管多个截面）
        n_sections = 10
        section_positions = np.linspace(x_min + 0.1 * x_range, x_max - 0.1 * x_range, n_sections)
        cross_section_masks = []
        for pos in section_positions:
            mask = (np.abs(x_coords - pos) <= 0.02 * x_range).astype(np.float32)
            cross_section_masks.append(mask)

        # 中心线方向（简化：沿 x 轴）
        centerline_direction = np.zeros((n_points, 3), dtype=np.float32)
        centerline_direction[:, 0] = 1.0

        return {
            'inlet_mask': inlet_mask,
            'outlet_mask': outlet_mask,
            'wall_mask': wall_mask,
            'u_inlet': u_inlet,
            'p_outlet': p_outlet,
            'cross_section_masks': cross_section_masks,
            'centerline_direction': centerline_direction,
            'flow_rate_target': flow_rate_target,
            'd_wall': d_wall,
            'u_in_mean': u_in_mean  # 标量，后面会扩展为数组
        }
#
class PINNDataLoader:
    """
    PINN数据加载器
    批量加载数据用于训练 - 修复版本，包含批次特定的边界条件
    """
#
    def __init__(self,
                 data: Dict[str, np.ndarray],
                 boundary_conditions: Optional[Dict[str, np.ndarray]] = None,
                 batch_size: int = 5000,
                 device: str = 'cpu',
                 shuffle=True):

        self.shuffle = shuffle
        self.data = data
        self.batch_size = batch_size
        self.device = device
        self.boundary_conditions = boundary_conditions

        # 提取数据
        self.points = data.get('points', data.get('xyz'))
        if self.points is None:
            raise KeyError("数据字典中必须包含'points'或'xyz'键")

        self.features = data.get('features')
        self.tsc = data.get('tsc')
        self.lambda_params = data.get('lambda')
        self.geometry_id = data.get('geometry_id')  # 新增：几何体ID（字符串数组）

        self.n_samples = len(self.points)
        self.current_idx = 0
        self.indices = np.random.permutation(self.n_samples)

        logger.info(f"数据加载器初始化: {self.n_samples}个样本, 批次大小={batch_size}")
        if boundary_conditions:
            logger.info(f"包含边界条件: {list(boundary_conditions.keys())}")
        if self.geometry_id is not None:
            unique_geoms = np.unique(self.geometry_id)
            logger.info(f"包含几何体: {unique_geoms}")
#

    def __len__(self):
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        self.current_idx = 0
        if self.shuffle:
            self.indices = np.random.permutation(self.n_samples)
        else:
            self.indices = np.arange(self.n_samples)
        return self

#
    def __next__(self) -> Dict[str, torch.Tensor]:
        if self.current_idx >= self.n_samples:
            raise StopIteration

        end_idx = min(self.current_idx + self.batch_size, self.n_samples)
        batch_indices = self.indices[self.current_idx:end_idx]
        batch_size = len(batch_indices)

        batch_points = self.points[batch_indices]
        batch_tsc = self.tsc[batch_indices] if self.tsc is not None else None
        batch_lambda = self.lambda_params[batch_indices] if self.lambda_params is not None else None

        batch_data = {
            'xyz': torch.FloatTensor(batch_points).to(self.device),
            'lambda_params': torch.FloatTensor(batch_lambda).to(self.device),
            'tsc_features': torch.FloatTensor(batch_tsc).to(self.device)
        }
#
        if self.geometry_id is not None:
            batch_data['geometry_id'] = torch.from_numpy(self.geometry_id[batch_indices]).to(self.device)
#
        if self.boundary_conditions:
            batch_data['boundary_conditions'] = self._extract_batch_boundary_conditions(batch_indices, batch_size)

        self.current_idx = end_idx
        return batch_data
#
    def _extract_batch_boundary_conditions(self, batch_indices: np.ndarray, batch_size: int) -> Dict[str, torch.Tensor]:
        if not self.boundary_conditions:
            return {}

        batch_bc = {}
        for key, value in self.boundary_conditions.items():
            try:
                if key == 'cross_section_masks':
                    # value 现在是二维数组 [num_sections, total_points]
                    if isinstance(value, np.ndarray) and value.ndim == 2:
                        batch_value = value[:, batch_indices]  # [num_sections, batch_size]
                        # 转换为列表的张量，与原有接口兼容
                        batch_masks = [torch.FloatTensor(batch_value[i, :]).to(self.device) for i in
                                       range(batch_value.shape[0])]
                        batch_bc[key] = batch_masks
                    else:
                        # 向后兼容：若仍为列表
                        batch_masks = []
                        for mask in value:
                            if len(mask) == self.n_samples:
                                batch_mask = mask[batch_indices]
                                batch_masks.append(torch.FloatTensor(batch_mask).to(self.device))
                            else:
                                batch_masks.append(torch.zeros(batch_size, device=self.device))
                        batch_bc[key] = batch_masks

                elif isinstance(value, np.ndarray):
                    if value.ndim == 1 and len(value) == self.n_samples:
                        batch_value = value[batch_indices]
                        batch_bc[key] = torch.FloatTensor(batch_value).to(self.device)
                    elif value.ndim == 2 and value.shape[0] == self.n_samples:
                        batch_value = value[batch_indices]
                        batch_bc[key] = torch.FloatTensor(batch_value).to(self.device)
                    else:
                        logger.warning(f"边界条件 '{key}' 形状不匹配: {value.shape}, 期望长度={self.n_samples}")
                        batch_bc[key] = self._create_default_bc(key, batch_size)

                elif isinstance(value, (int, float)):
                    batch_bc[key] = value

                else:
                    batch_bc[key] = value

            except Exception as e:
                logger.error(f"提取边界条件 '{key}' 失败: {e}")
                batch_bc[key] = self._create_default_bc(key, batch_size)

        return batch_bc
#
    # def _extract_batch_boundary_conditions(self, batch_indices: np.ndarray, batch_size: int) -> Dict[str, torch.Tensor]:
    #     """从全局边界条件中提取当前批次的边界条件 - 彻底修复版本"""
    #     if not self.boundary_conditions:
    #         return {}
    #
    #     batch_bc = {}
    #
    #     for key, value in self.boundary_conditions.items():
    #         try:
    #             if key == 'cross_section_masks':
    #                 # 特殊处理：cross_section_masks 是一个列表
    #                 batch_masks = []
    #                 for mask in value:
    #                     if mask is not None and hasattr(mask, '__len__'):
    #                         # 确保是数组且长度匹配
    #                         if len(mask) == self.n_samples:
    #                             batch_mask = mask[batch_indices]
    #                             batch_masks.append(torch.FloatTensor(batch_mask).to(self.device))
    #                         else:
    #                             # 长度不匹配，创建默认掩码
    #                             batch_masks.append(torch.zeros(batch_size, device=self.device))
    #                     else:
    #                         batch_masks.append(torch.zeros(batch_size, device=self.device))
    #                 batch_bc[key] = batch_masks
    #
    #             elif isinstance(value, np.ndarray):
    #                 # 检查数组长度是否匹配数据集
    #                 if value.ndim == 1 and len(value) == self.n_samples:
    #                     # 一维数组：直接索引
    #                     batch_value = value[batch_indices]
    #                     batch_bc[key] = torch.FloatTensor(batch_value).to(self.device)
    #                 elif value.ndim == 2 and value.shape[0] == self.n_samples:
    #                     # 二维数组：按第一维索引
    #                     batch_value = value[batch_indices]
    #                     batch_bc[key] = torch.FloatTensor(batch_value).to(self.device)
    #                 else:
    #                     # 形状不匹配，创建默认值
    #                     logger.warning(f"边界条件 '{key}' 形状不匹配: {value.shape}, 期望长度={self.n_samples}")
    #                     batch_bc[key] = self._create_default_bc(key, batch_size)
    #
    #             elif isinstance(value, torch.Tensor):
    #                 # 已经是张量，确保在正确设备上
    #                 if value.shape[0] == self.n_samples:
    #                     batch_value = value[batch_indices]
    #                     batch_bc[key] = batch_value.to(self.device)
    #                 else:
    #                     logger.warning(f"边界条件 '{key}' 形状不匹配: {value.shape}, 期望长度={self.n_samples}")
    #                     batch_bc[key] = self._create_default_bc(key, batch_size)
    #
    #             elif isinstance(value, (int, float)):
    #                 # 标量值，直接传递
    #                 batch_bc[key] = value
    #
    #             else:
    #                 # 其他类型，直接传递
    #                 batch_bc[key] = value
    #
    #         except Exception as e:
    #             logger.error(f"提取边界条件 '{key}' 失败: {e}")
    #             batch_bc[key] = self._create_default_bc(key, batch_size)
    #
    #     return batch_bc

    def _create_default_bc(self, key: str, batch_size: int) -> torch.Tensor:
        """创建默认边界条件"""
        if key == 'u_inlet':
            return torch.zeros(batch_size, 3, device=self.device)
        elif key == 'p_outlet':
            return torch.zeros(batch_size, device=self.device)
        elif 'mask' in key.lower() or 'direction' in key.lower():
            return torch.zeros(batch_size, device=self.device)
        else:
            return torch.zeros(batch_size, device=self.device)
#

    def get_full_batch(self) -> Dict[str, torch.Tensor]:
        """获取完整批次（用于验证）"""
        full_data = {
            'points': torch.FloatTensor(self.points).to(self.device),
            'xyz': torch.FloatTensor(self.points).to(self.device)
        }

        # 添加其他数据
        if self.features is not None:
            full_data['features'] = torch.FloatTensor(self.features).to(self.device)
        if self.tsc is not None:
            full_data['tsc'] = torch.FloatTensor(self.tsc).to(self.device)
        if self.lambda_params is not None:
            full_data['lambda'] = torch.FloatTensor(self.lambda_params).to(self.device)

        # 添加全局边界条件
        if self.boundary_conditions:
            full_data['boundary_conditions'] = {}
            for key, value in self.boundary_conditions.items():
                if isinstance(value, np.ndarray):
                    full_data['boundary_conditions'][key] = torch.FloatTensor(value).to(self.device)
                elif isinstance(value, list):
                    # 处理列表类型的边界条件
                    tensor_list = []
                    for item in value:
                        if isinstance(item, np.ndarray):
                            tensor_list.append(torch.FloatTensor(item).to(self.device))
                        else:
                            tensor_list.append(item)
                    full_data['boundary_conditions'][key] = tensor_list
                else:
                    full_data['boundary_conditions'][key] = value

        # 分离特征
        if 'features' in full_data:
            features_tensor = full_data['features']
            full_data['xyz'] = features_tensor[:, :3]
            full_data['lambda'] = features_tensor[:, 3:7]
            full_data['tsc'] = features_tensor[:, 7:]

        return full_data

#
