# advanced_geometry_generator.py
"""
高级几何体生成器 - 基于论文中的参数化公式
"""

import numpy as np
import pyvista as pv
from scipy.spatial import KDTree
from scipy.interpolate import interp1d
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AdvancedGeometryGenerator:
    """高级几何体生成器，基于论文中的参数化公式"""

    def __init__(self, r_max=0.006, length=0.3):
        """
        初始化参数

        Args:
            r_max: 最大半径 (m)
            length: 血管长度 (m)
        """
        self.r_max = r_max
        self.length = length
        self.x_min = -length / 2
        self.x_max = length / 2

        # 默认参数范围（与论文一致）
        self.default_params = {
            'S1': 5.0,
            'S3': 4.0,
            'S4': 1.0,
            'A': 0.5
        }

        # 曲率和狭窄级别映射
        self.curvature_mapping = {
            'low': (3.0, 2.0),
            'medium': (4.0, 3.0),
            'high': (5.0, 4.0)
        }

        self.stenosis_mapping = {
            'mild': 0.50,
            'moderate': 0.60,
            'severe': 0.70
        }

    def generate_centerline(self, S1, S3, S4=1.0, n_points=500):
        """
        生成中心线坐标（修正：去掉绝对值，保持双向弯曲）

        论文公式1（修正后去掉绝对值）:
        c_y = 0.006[S1 * sin(c_xπ/0.15) - sin(2c_xπ/0.15)]
        c_z = 0.006[S3 * sin(c_xπ/0.15) + S4 * sin(2c_xπ/0.15)]
        """
        c_x = np.linspace(self.x_min, self.x_max, n_points)

        # 修正：添加π，去掉绝对值以保持双向弯曲
#        c_y = 0.006 * (S1 * np.sin(c_x / 0.15) - np.sin(2 * c_x/ 0.15))
#        c_z = 0.006 * (S3 * np.sin(c_x / 0.15) + S4 * np.sin(2 * c_x/ 0.15))

        c_y = 0.006 * (S1 * np.sin(c_x * np.pi / 0.15) - np.sin(2 * c_x * np.pi / 0.15))
        c_z = 0.006 * (S3 * np.sin(c_x * np.pi / 0.15) + S4 * np.sin(2 * c_x * np.pi / 0.15))


        return c_x, c_y, c_z

    def calculate_radius(self, c_x, A):
        """
        计算沿中心线的半径（论文公式2）

        Args:
            c_x: 中心线x坐标
            A: 狭窄参数

        Returns:
            半径数组
        """
        # 论文公式: r = r_max * [1 - A * exp(-c_x^2 / 0.045)]
#        r = self.r_max * (1 - A * np.exp(-c_x ** 2 / 0.045))
        r = self.r_max * (1 - A * np.exp(-c_x ** 2 / 0.0001))

        return r

    def compute_curvature_and_torsion(self, c_x, c_y, c_z):
        """
        计算中心线的曲率和挠率

        Args:
            c_x, c_y, c_z: 中心线坐标

        Returns:
            curvature: 曲率数组
            torsion: 挠率数组
        """
        # 计算导数
        dx = np.gradient(c_x)
        dy = np.gradient(c_y)
        dz = np.gradient(c_z)

        ddx = np.gradient(dx)
        ddy = np.gradient(dy)
        ddz = np.gradient(dz)

        # 计算曲率: κ = |r' × r''| / |r'|^3
        cross_x = dy * ddz - dz * ddy
        cross_y = dz * ddx - dx * ddz
        cross_z = dx * ddy - dy * ddx

        cross_norm = np.sqrt(cross_x ** 2 + cross_y ** 2 + cross_z ** 2)
        norm_r_prime = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

        curvature = cross_norm / (norm_r_prime ** 3 + 1e-8)

        # 计算挠率: τ = (r' × r'')·r''' / |r' × r''|^2
        dddx = np.gradient(ddx)
        dddy = np.gradient(ddy)
        dddz = np.gradient(ddz)

        triple_product = (cross_x * dddx + cross_y * dddy + cross_z * dddz)
        torsion = triple_product / (cross_norm ** 2 + 1e-8)

        return curvature, torsion

    def generate_vessel_surface(self, S1, S3, S4=1.0, A=0.5, n_theta=64, n_length=200):
        """
        生成血管表面网格

        Args:
            S1, S3, S4: 曲率参数
            A: 狭窄参数
            n_theta: 圆周方向点数
            n_length: 长度方向点数

        Returns:
            vertices: 顶点数组 (n, 3)
            faces: 面数组 (m, 3)
        """
        # 生成中心线
        c_x, c_y, c_z = self.generate_centerline(S1, S3, S4, n_length)

        # 计算半径
        radii = self.calculate_radius(c_x, A)

        # 计算切向量
        tangents = np.zeros((n_length, 3))
        for i in range(n_length):
            if i == 0:
                tangent = np.array([c_x[1] - c_x[0], c_y[1] - c_y[0], c_z[1] - c_z[0]])
            elif i == n_length - 1:
                tangent = np.array([c_x[-1] - c_x[-2], c_y[-1] - c_y[-2], c_z[-1] - c_z[-2]])
            else:
                tangent = np.array([c_x[i + 1] - c_x[i - 1], c_y[i + 1] - c_y[i - 1], c_z[i + 1] - c_z[i - 1]])
            tangents[i] = tangent / np.linalg.norm(tangent)

        # 生成顶点
        vertices = []
        theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)

        for i in range(n_length):
            center = np.array([c_x[i], c_y[i], c_z[i]])
            radius = radii[i]
            tangent = tangents[i]

            # 创建局部坐标系
            if not np.allclose(tangent, [0, 0, 1]):
                ref = np.array([0, 0, 1])
                normal = np.cross(tangent, ref)
                if np.linalg.norm(normal) > 0:
                    normal = normal / np.linalg.norm(normal)
                else:
                    normal = np.array([1, 0, 0])
                binormal = np.cross(tangent, normal)
                binormal = binormal / np.linalg.norm(binormal)
            else:
                normal = np.array([1, 0, 0])
                binormal = np.array([0, 1, 0])

            # 生成截面上的点
            for t in theta:
                point = center + radius * (np.cos(t) * normal + np.sin(t) * binormal)
                vertices.append(point)

        vertices = np.array(vertices)

        # 生成面
        faces = []
        for i in range(n_length - 1):
            for j in range(n_theta):
                idx1 = i * n_theta + j
                idx2 = i * n_theta + (j + 1) % n_theta
                idx3 = (i + 1) * n_theta + j
                idx4 = (i + 1) * n_theta + (j + 1) % n_theta

                # 第一个三角形
                faces.append([idx1, idx2, idx3])
                # 第二个三角形
                faces.append([idx2, idx4, idx3])

        return vertices, faces
#
    # 修改后的代码
    def compute_tsc_features_for_points(self, points, S1, S3, S4=1.0, A=0.5):
        """
        为点集计算TSC特征（14个特征） - 修正版本

        Args:
            points: 点坐标数组 (n, 3)
            S1, S3, S4: 曲率参数
            A: 狭窄参数

        Returns:
            tsc_features: TSC特征数组 (n, 14)

        特征列表：
        1. d_wall: 归一化壁面距离
        2. A_r: 面积比
        3. d_cl: 沿中心线距离（归一化到[0,1]）
        4-6. c_hat: 中心线方向单位向量
        7-8. r_y, r_z: 局部坐标
        9. d_cl × d_wall
        10. r_y × d_wall
        11. r_z × d_wall
        12. d_cl × r_y
        13. d_cl × r_z
        14. d_cl²
        """
        n_points = len(points)
        tsc_features = np.zeros((n_points, 14))

        # 生成精细中心线用于计算
        c_x_ref, c_y_ref, c_z_ref = self.generate_centerline(S1, S3, S4, n_points=2000)

        # 创建KD树用于最近邻搜索
        centerline_points = np.column_stack([c_x_ref, c_y_ref, c_z_ref])
        centerline_tree = KDTree(centerline_points)

        for i, point in enumerate(points):
            x, y, z = point

            # 找到最近的中心线点
            dist, idx = centerline_tree.query(point)

            # 获取最近的中心线点坐标
            cx = c_x_ref[idx]
            cy = c_y_ref[idx]
            cz = c_z_ref[idx]

            # 计算中心线切向量（向前差分）
            if idx < len(c_x_ref) - 1:
                next_idx = idx + 1
            else:
                next_idx = idx - 1

            tangent = np.array([
                c_x_ref[next_idx] - cx,
                c_y_ref[next_idx] - cy,
                c_z_ref[next_idx] - cz
            ])

            # 归一化切向量
            tangent_norm = np.linalg.norm(tangent)
            if tangent_norm > 0:
                c_hat = tangent / tangent_norm
            else:
                c_hat = np.array([1, 0, 0])  # 默认方向

            # 构建局部坐标系
            # 选择参考向量（不与c_hat平行）
            if abs(np.dot(c_hat, [0, 0, 1])) < 0.9:
                ref_vector = np.array([0, 0, 1])
            else:
                ref_vector = np.array([0, 1, 0])

            # 计算法向量
            n1 = np.cross(c_hat, ref_vector)
            if np.linalg.norm(n1) > 0:
                n1 = n1 / np.linalg.norm(n1)
            else:
                n1 = np.array([1, 0, 0])

            n2 = np.cross(c_hat, n1)
            if np.linalg.norm(n2) > 0:
                n2 = n2 / np.linalg.norm(n2)
            else:
                n2 = np.array([0, 1, 0])

            # 计算局部坐标
            r_vec = point - np.array([cx, cy, cz])
            r_y = np.dot(r_vec, n1)
            r_z = np.dot(r_vec, n2)

            # 计算当前截面半径（使用论文公式2）
            radius = self.calculate_radius(np.array([cx]), A)[0]

            # 计算d_wall（论文公式10）
            if radius > 1e-6:
                d_wall = 1.0 - (r_y ** 2 + r_z ** 2) / (radius ** 2)
                d_wall = np.clip(d_wall, 0.0, 1.0)  # 确保在[0,1]范围内
            else:
                d_wall = 1.0

            # 计算面积比A_r
            if self.r_max > 1e-6:
                A_r = (radius / self.r_max) ** 2
            else:
                A_r = 1.0

            # 计算沿中心线归一化距离d_cl
            d_cl = (cx - self.x_min) / (self.x_max - self.x_min)  # 归一化到[0,1]

            # 构建TSC特征数组
            tsc_features[i, 0] = d_wall  # 特征1: d_wall
            tsc_features[i, 1] = A_r  # 特征2: A_r
            tsc_features[i, 2] = d_cl  # 特征3: d_cl
            tsc_features[i, 3:6] = c_hat  # 特征4-6: c_hat
            tsc_features[i, 6] = r_y  # 特征7: r_y
            tsc_features[i, 7] = r_z  # 特征8: r_z

            # 交互项（论文中提到的交叉项）
            tsc_features[i, 8] = d_cl * d_wall  # d_cl × d_wall
            tsc_features[i, 9] = r_y * d_wall  # r_y × d_wall
            tsc_features[i, 10] = r_z * d_wall  # r_z × d_wall
            tsc_features[i, 11] = d_cl * r_y  # d_cl × r_y
            tsc_features[i, 12] = d_cl * r_z  # d_cl × r_z

            # 平方项
            tsc_features[i, 13] = d_cl ** 2  # d_cl²

        return tsc_features
#

    def generate_sampling_points(self, S1, S3, S4=1.0, A=0.5,
                                 n_axial=120, n_radial=15, n_angular=20,
                                 enhanced_sampling=True):
        """
        生成血管内部的采样点，支持增强采样模式

        增强采样模式会额外增加：
        1. 边界点（入口和出口区域）
        2. 壁面点（靠近血管壁的区域）——此处已大幅增加密度
        3. 狭窄区域点（x接近0的区域）

        Args:
            S1, S3, S4: 曲率参数
            A: 狭窄参数
            n_axial: 轴向点数
            n_radial: 径向点数
            n_angular: 角向点数
            enhanced_sampling: 是否启用增强采样模式

        Returns:
            points: 内部点坐标 (n, 3)
            tsc_features: TSC特征 (n, 14)
        """
        # 生成中心线
        c_x, c_y, c_z = self.generate_centerline(S1, S3, S4, n_axial)

        # 计算半径
        radii = self.calculate_radius(c_x, A)

        # 生成内部点
        internal_points = []

        # 基本采样点
        for i in range(n_axial):
            center = np.array([c_x[i], c_y[i], c_z[i]])
            radius = radii[i]

            # 计算切向量
            if i == 0:
                tangent = np.array([c_x[1] - c_x[0], c_y[1] - c_y[0], c_z[1] - c_z[0]])
            elif i == n_axial - 1:
                tangent = np.array([c_x[-1] - c_x[-2], c_y[-1] - c_y[-2], c_z[-1] - c_z[-2]])
            else:
                tangent = np.array([c_x[i + 1] - c_x[i - 1], c_y[i + 1] - c_y[i - 1], c_z[i + 1] - c_z[i - 1]])

            tangent_norm = np.linalg.norm(tangent)
            if tangent_norm > 0:
                c_hat = tangent / tangent_norm
            else:
                c_hat = np.array([0, 0, 1])

            # 创建局部坐标系
            if not np.allclose(c_hat, [0, 0, 1]):
                ref_vector = np.array([0, 0, 1])
                n1 = np.cross(c_hat, ref_vector)
                if np.linalg.norm(n1) > 0:
                    n1 = n1 / np.linalg.norm(n1)
                else:
                    n1 = np.array([1, 0, 0])
                n2 = np.cross(c_hat, n1)
                if np.linalg.norm(n2) > 0:
                    n2 = n2 / np.linalg.norm(n2)
                else:
                    n2 = np.array([0, 1, 0])
            else:
                n1 = np.array([1, 0, 0])
                n2 = np.array([0, 1, 0])

            # 生成径向和角向点
            for r_frac in np.linspace(0.1, 0.9, n_radial):
                r = radius * r_frac
                for theta in np.linspace(0, 2 * np.pi, n_angular, endpoint=False):
                    point = center + r * (np.cos(theta) * n1 + np.sin(theta) * n2)
                    internal_points.append(point)

        # 增强采样：额外增加边界点、壁面点和狭窄区域点
        if enhanced_sampling:
            # 1. 边界点（入口和出口区域）
            # 入口区域（前10%的轴向位置）
            entrance_indices = np.arange(0, max(1, int(n_axial * 0.1)))
            # 出口区域（后10%的轴向位置）
            exit_indices = np.arange(int(n_axial * 0.9), n_axial)

            boundary_indices = np.concatenate([entrance_indices, exit_indices])

            for i in boundary_indices:
                center = np.array([c_x[i], c_y[i], c_z[i]])
                radius = radii[i]

                # 计算切向量和局部坐标系（复用前面的代码）
                if i == 0:
                    tangent = np.array([c_x[1] - c_x[0], c_y[1] - c_y[0], c_z[1] - c_z[0]])
                elif i == n_axial - 1:
                    tangent = np.array([c_x[-1] - c_x[-2], c_y[-1] - c_y[-2], c_z[-1] - c_z[-2]])
                else:
                    tangent = np.array([c_x[i + 1] - c_x[i - 1], c_y[i + 1] - c_y[i - 1], c_z[i + 1] - c_z[i - 1]])

                tangent_norm = np.linalg.norm(tangent)
                if tangent_norm > 0:
                    c_hat = tangent / tangent_norm
                else:
                    c_hat = np.array([0, 0, 1])

                # 创建局部坐标系
                if not np.allclose(c_hat, [0, 0, 1]):
                    ref_vector = np.array([0, 0, 1])
                    n1 = np.cross(c_hat, ref_vector)
                    if np.linalg.norm(n1) > 0:
                        n1 = n1 / np.linalg.norm(n1)
                    else:
                        n1 = np.array([1, 0, 0])
                    n2 = np.cross(c_hat, n1)
                    if np.linalg.norm(n2) > 0:
                        n2 = n2 / np.linalg.norm(n2)
                    else:
                        n2 = np.array([0, 1, 0])
                else:
                    n1 = np.array([1, 0, 0])
                    n2 = np.array([0, 1, 0])

                # 在边界区域增加更多径向点（特别是在靠近中心的位置）
                for r_frac in np.linspace(0.05, 0.95, max(3, n_radial // 2)):
                    r = radius * r_frac
                    for theta in np.linspace(0, 2 * np.pi, max(6, n_angular // 2), endpoint=False):
                        point = center + r * (np.cos(theta) * n1 + np.sin(theta) * n2)
                        internal_points.append(point)

            # 2. 壁面点（靠近血管壁的区域）—— 大幅增加密度
#
            # 2. 壁面点（靠近血管壁的区域）—— 大幅增加密度，最外层加密
            # 使用对数分布生成径向分数
            r_min_wall = 0.85
            r_max_wall = 0.9999
            n_radial_wall = 30
            log_min = np.log(1 - r_min_wall)
            log_max = np.log(1 - r_max_wall)
            r_frac_wall = 1 - np.exp(np.linspace(log_max, log_min, n_radial_wall))

            theta_wall = np.linspace(0, 2 * np.pi, 36, endpoint=False)
#
            # # 在靠近壁面的径向位置生成更多层点
            # wall_radial_fractions = np.linspace(0.85, 0.999, 30)  # 15层->30，更贴近壁面
            # # 壁面点使用更高的角向分辨率
            # theta_wall = np.linspace(0, 2 * np.pi, 36, endpoint=False)  # 36个角向点

            for i in range(n_axial):
                center = np.array([c_x[i], c_y[i], c_z[i]])
                radius = radii[i]

                # 计算切向量和局部坐标系（复用前面的代码）
                if i == 0:
                    tangent = np.array([c_x[1] - c_x[0], c_y[1] - c_y[0], c_z[1] - c_z[0]])
                elif i == n_axial - 1:
                    tangent = np.array([c_x[-1] - c_x[-2], c_y[-1] - c_y[-2], c_z[-1] - c_z[-2]])
                else:
                    tangent = np.array([c_x[i + 1] - c_x[i - 1], c_y[i + 1] - c_y[i - 1], c_z[i + 1] - c_z[i - 1]])

                tangent_norm = np.linalg.norm(tangent)
                if tangent_norm > 0:
                    c_hat = tangent / tangent_norm
                else:
                    c_hat = np.array([0, 0, 1])

                # 创建局部坐标系
                if not np.allclose(c_hat, [0, 0, 1]):
                    ref_vector = np.array([0, 0, 1])
                    n1 = np.cross(c_hat, ref_vector)
                    if np.linalg.norm(n1) > 0:
                        n1 = n1 / np.linalg.norm(n1)
                    else:
                        n1 = np.array([1, 0, 0])
                    n2 = np.cross(c_hat, n1)
                    if np.linalg.norm(n2) > 0:
                        n2 = n2 / np.linalg.norm(n2)
                    else:
                        n2 = np.array([0, 1, 0])
                else:
                    n1 = np.array([1, 0, 0])
                    n2 = np.array([0, 1, 0])

                # 在壁面区域增加点
#
                for r_frac in r_frac_wall:
                    r = radius * r_frac
                    for theta in theta_wall:
                        point = center + r * (np.cos(theta) * n1 + np.sin(theta) * n2)
                        internal_points.append(point)
#
                # for r_frac in wall_radial_fractions:
                #     r = radius * r_frac
                #     for theta in theta_wall:
                #         point = center + r * (np.cos(theta) * n1 + np.sin(theta) * n2)
                #         internal_points.append(point)

            # 3. 狭窄区域点（x接近0的区域）
            # 找到狭窄区域（半径最小的区域）
            min_radius_idx = np.argmin(radii)
            stenosis_window = 10  # 狭窄区域窗口大小

            start_idx = max(0, min_radius_idx - stenosis_window)
            end_idx = min(n_axial, min_radius_idx + stenosis_window)
            stenosis_indices = range(start_idx, end_idx)

            for i in stenosis_indices:
                center = np.array([c_x[i], c_y[i], c_z[i]])
                radius = radii[i]

                # 计算切向量和局部坐标系（复用前面的代码）
                if i == 0:
                    tangent = np.array([c_x[1] - c_x[0], c_y[1] - c_y[0], c_z[1] - c_z[0]])
                elif i == n_axial - 1:
                    tangent = np.array([c_x[-1] - c_x[-2], c_y[-1] - c_y[-2], c_z[-1] - c_z[-2]])
                else:
                    tangent = np.array([c_x[i + 1] - c_x[i - 1], c_y[i + 1] - c_y[i - 1], c_z[i + 1] - c_z[i - 1]])

                tangent_norm = np.linalg.norm(tangent)
                if tangent_norm > 0:
                    c_hat = tangent / tangent_norm
                else:
                    c_hat = np.array([0, 0, 1])

                # 创建局部坐标系
                if not np.allclose(c_hat, [0, 0, 1]):
                    ref_vector = np.array([0, 0, 1])
                    n1 = np.cross(c_hat, ref_vector)
                    if np.linalg.norm(n1) > 0:
                        n1 = n1 / np.linalg.norm(n1)
                    else:
                        n1 = np.array([1, 0, 0])
                    n2 = np.cross(c_hat, n1)
                    if np.linalg.norm(n2) > 0:
                        n2 = n2 / np.linalg.norm(n2)
                    else:
                        n2 = np.array([0, 1, 0])
                else:
                    n1 = np.array([1, 0, 0])
                    n2 = np.array([0, 1, 0])

                # 在狭窄区域增加更多点
                # 径向采样更密集
                for r_frac in np.linspace(0.1, 0.95, max(8, n_radial)):
                    r = radius * r_frac
                    # 角向采样也更密集
                    for theta in np.linspace(0, 2 * np.pi, max(15, n_angular), endpoint=False):
                        point = center + r * (np.cos(theta) * n1 + np.sin(theta) * n2)
                        internal_points.append(point)

        internal_points = np.array(internal_points)

        # 计算TSC特征
        tsc_features = self.compute_tsc_features_for_points(internal_points, S1, S3, S4, A)

        return internal_points, tsc_features

    def create_geometry_from_parameters(self, S1, S3, S4=1.0, A=0.5,
                                        curvature_level="medium", stenosis_level="moderate"):
        """
        从参数创建完整的几何体

        Args:
            S1, S3, S4: 曲率参数
            A: 狭窄参数
            curvature_level: 曲率级别
            stenosis_level: 狭窄级别

        Returns:
            geometry_dict: 包含所有几何信息的字典
        """
        # 生成内部采样点
        points, tsc_features = self.generate_sampling_points(S1, S3, S4, A)

        # 生成表面用于可视化
        surface_vertices, surface_faces = self.generate_vessel_surface(S1, S3, S4, A)

        # 计算中心线统计
        c_x, c_y, c_z = self.generate_centerline(S1, S3, S4)
        curvature, torsion = self.compute_curvature_and_torsion(c_x, c_y, c_z)

        # 创建几何体信息
        geometry_info = {
            'name': f"vessel_S1{S1:.1f}_S3{S3:.1f}_A{A:.3f}",
            'parameters': {
                'S1': float(S1),
                'S3': float(S3),
                'S4': float(S4),
                'A': float(A),
                'curvature_level': curvature_level,
                'stenosis_level': stenosis_level,
                'r_max': float(self.r_max),
                'length': float(self.length)
            },
            'centerline_stats': {
                'mean_curvature': float(np.mean(curvature)),
                'max_curvature': float(np.max(curvature)),
                'mean_torsion': float(np.mean(torsion)),
                'max_torsion': float(np.max(torsion))
            },
            'points_stats': {
                'n_points': len(points),
                'bounds': {
                    'x_min': float(points[:, 0].min()),
                    'x_max': float(points[:, 0].max()),
                    'y_min': float(points[:, 1].min()),
                    'y_max': float(points[:, 1].max()),
                    'z_min': float(points[:, 2].min()),
                    'z_max': float(points[:, 2].max())
                }
            }
        }

        return {
            'name': geometry_info['name'],
            'points': points,
            'tsc_features': tsc_features,
            'surface_vertices': surface_vertices,
            'surface_faces': surface_faces,
            'info': geometry_info
        }

    def generate_all_geometries(self, n_geometries=9):
        """
        生成所有几何体（曲率 × 狭窄度的组合）

        Args:
            n_geometries: 要生成的几何体数量

        Returns:
            geometries: 几何体列表
        """
        geometries = []

        # 定义曲率和狭窄级别
        curvature_levels = ['low', 'medium', 'high']
        stenosis_levels = ['mild', 'moderate', 'severe']

        # 生成所有组合
        curvature_idx = 0
        stenosis_idx = 0

        for i in range(n_geometries):
            # 循环使用曲率和狭窄级别
            curvature_level = curvature_levels[curvature_idx]
            stenosis_level = stenosis_levels[stenosis_idx]

            # 获取参数
            S1, S3 = self.curvature_mapping[curvature_level]
            A = self.stenosis_mapping[stenosis_level]
            S4 = 1.0

            # 创建几何体
            geometry = self.create_geometry_from_parameters(
                S1, S3, S4, A, curvature_level, stenosis_level
            )

            geometries.append(geometry)

            # 更新索引
            stenosis_idx = (stenosis_idx + 1) % len(stenosis_levels)
            if stenosis_idx == 0:
                curvature_idx = (curvature_idx + 1) % len(curvature_levels)

        return geometries

    def save_geometry(self, geometry, output_dir):
        """
        保存几何体数据

        Args:
            geometry: 几何体数据
            output_dir: 输出目录
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        geometry_dir = output_dir / geometry['name']
        geometry_dir.mkdir(exist_ok=True)

        # 保存点数据
        np.savez_compressed(
            geometry_dir / 'points.npz',
            points=geometry['points'],
            tsc_features=geometry['tsc_features']
        )

        # 保存表面数据
        if 'surface_vertices' in geometry and 'surface_faces' in geometry:
            np.savez(
                geometry_dir / 'surface.npz',
                vertices=geometry['surface_vertices'],
                faces=geometry['surface_faces']
            )

        # 保存几何信息
        import json
        with open(geometry_dir / 'geometry_info.json', 'w') as f:
            json.dump(geometry['info'], f, indent=2)

        logger.info(f"几何体已保存: {geometry_dir}")

        return geometry_dir

    def visualize_geometry(self, geometry, output_path=None):
        """
        可视化几何体

        Args:
            geometry: 几何体数据
            output_path: 输出图片路径
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D

        points = geometry['points']

        fig = plt.figure(figsize=(15, 5))

        # 1. 3D视图
        ax1 = fig.add_subplot(131, projection='3d')
        ax1.scatter(points[:, 0], points[:, 1], points[:, 2],
                    c=points[:, 0], s=1, alpha=0.5, cmap='viridis')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title('3D View')

        # 2. XY平面投影
        ax2 = fig.add_subplot(132)
        ax2.scatter(points[:, 0], points[:, 1],
                    c=points[:, 2], s=1, alpha=0.5, cmap='viridis')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_title('XY Projection')
        ax2.grid(True, alpha=0.3)

        # 3. XZ平面投影
        ax3 = fig.add_subplot(133)
        ax3.scatter(points[:, 0], points[:, 2],
                    c=points[:, 1], s=1, alpha=0.5, cmap='viridis')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Z')
        ax3.set_title('XZ Projection')
        ax3.grid(True, alpha=0.3)

        # 添加标题
        params = geometry['info']['parameters']
        title = (f"{geometry['name']}\n"
                 f"S1={params['S1']}, S3={params['S3']}, A={params['A']}\n"
                 f"Curvature: {params['curvature_level']}, "
                 f"Stenosis: {params['stenosis_level']}")
        plt.suptitle(title, fontsize=12)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"可视化已保存: {output_path}")
        else:
            plt.show()

        plt.close()

    """原有类保持不变，新增以下方法"""

    def export_geometry_parameters(self, geometry_data: Dict, output_dir: Path):
        """
        导出几何体参数为JSON文件（用于外部软件）

        Args:
            geometry_data: 几何体数据字典
            output_dir: 输出目录
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        geometry_name = geometry_data['name']
        info = geometry_data.get('info', {})

        # 提取关键参数
        params = info.get('parameters', {})
        export_data = {
            'name': geometry_name,
            'type': '3d_parameterized_vessel',
            'parameters': params,
            'physical_properties': {
                'r_max': self.r_max,
                'length': self.length,
                'curvature': params.get('curvature_level', 'medium'),
                'stenosis': params.get('stenosis_level', 'moderate')
            },
            'centerline_equation': {
                'c_y': "0.006 * (S1 * sin(c_xπ/0.15) - sin(2c_xπ/0.15))",
                'c_z': "0.006 * (S3 * sin(c_xπ/0.15) + S4 * sin(2c_xπ/0.15))"
            },
            'radius_equation': "r_max * (1 - A * exp(-c_x^2 / 0.045))",
            'generation_date': np.datetime64('now').astype(str),
            'units': {
                'length': 'meters',
                'velocity': 'm/s',
                'pressure': 'Pa'
            }
        }

        # 保存为JSON
        output_file = output_dir / f"{geometry_name}_parameters.json"
        import json
        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2)

        logger.info(f"Geometry parameters exported: {output_file}")
        return output_file

    def generate_parameter_variations(self, base_params: Dict,
                                      variations: Dict[str, List]) -> List[Dict]:
        """
        生成参数变体

        Args:
            base_params: 基础参数
            variations: 参数变体，例如 {'S1': [3.0, 4.0, 5.0], 'A': [0.25, 0.5]}

        Returns:
            几何体数据列表
        """
        from itertools import product

        # 生成所有参数组合
        param_names = list(variations.keys())
        param_values = list(variations.values())
        param_combinations = list(product(*param_values))

        geometries = []

        for i, combo in enumerate(param_combinations):
            # 创建参数字典
            params = base_params.copy()
            for name, value in zip(param_names, combo):
                params[name] = value

            # 生成几何体
            try:
                geometry = self.create_geometry_from_parameters(
                    S1=params.get('S1', 5.0),
                    S3=params.get('S3', 4.0),
                    S4=params.get('S4', 1.0),
                    A=params.get('A', 0.5),
                    curvature_level=params.get('curvature_level', 'medium'),
                    stenosis_level=params.get('stenosis_level', 'moderate')
                )

                # 更新名称
                param_str = "_".join([f"{n}{v:.2f}" for n, v in zip(param_names, combo)])
                geometry['name'] = f"vessel_variant_{i + 1:02d}_{param_str}"
                geometry['info']['name'] = geometry['name']

                geometries.append(geometry)

                logger.info(f"Generated variant {i + 1}/{len(param_combinations)}")

            except Exception as e:
                logger.error(f"Failed to generate variant {combo}: {e}")

        return geometries

    #在几何生成器中完善面积计算
    def compute_section_area(self, c_x, A, index):
        """
        计算特定截面的实际面积
        """
        # 当前截面的半径
        radius = self.calculate_radius(np.array([c_x[index]]), A)[0]
        # 圆形截面面积
        area = math.pi * radius ** 2
        # 最大截面面积（用于归一化）
        max_area = math.pi * self.r_max ** 2
        area_ratio = area / max_area

        return {
            'radius': radius,
            'area': area,
            'area_ratio': area_ratio,
            'max_area': max_area
        }

    def generate_section_masks_with_areas(self, n_sections=14):
        """
        生成截面掩码及其面积信息
        """
        # 生成轴向位置均匀分布的截面
        section_positions = np.linspace(-0.12, 0.12, n_sections)

        section_info = []
        for i, x_pos in enumerate(section_positions):
            # 计算最接近的中心线索引
            c_x, _, _ = self.generate_centerline(5.0, 4.0, 1.0, 1000)
            idx = np.argmin(np.abs(c_x - x_pos))

            section_info.append({
                'index': i,
                'x_position': x_pos,
                'centerline_idx': idx,
                'cx': c_x[idx]
            })

        return section_info


# 使用示例
if __name__ == "__main__":
    # 创建几何体生成器
    generator = AdvancedGeometryGenerator()

    # 测试中心线生成（双向弯曲）
    c_x, c_y, c_z = generator.generate_centerline(5.0, 4.0, 1.0, 100)
    print(f"中心线范围: x=[{c_x.min():.3f}, {c_x.max():.3f}]")
    print(f"           y=[{c_y.min():.3f}, {c_y.max():.3f}]")
    print(f"           z=[{c_z.min():.3f}, {c_z.max():.3f}]")
    print(f"中心线形状: 双向弯曲（无绝对值）")

    # 生成单个几何体（使用增强采样）
    geometry = generator.create_geometry_from_parameters(
        S1=5.0, S3=4.0, S4=1.0, A=0.5,
        curvature_level="high", stenosis_level="severe"
    )

    print(f"\n几何体名称: {geometry['name']}")
    print(f"点数: {len(geometry['points'])} (增强采样模式)")
    print(f"TSC特征维度: {geometry['tsc_features'].shape}")

    # 检查不同区域的采样点
    points = geometry['points']
    # 检查入口区域
    entrance_points = points[points[:, 0] < -0.12]  # x < -0.12
    print(f"入口区域点数: {len(entrance_points)}")
    # 检查狭窄区域
    stenosis_points = points[(points[:, 0] > -0.03) & (points[:, 0] < 0.03)]
    print(f"狭窄区域点数: {len(stenosis_points)}")
    # 检查出口区域
    exit_points = points[points[:, 0] > 0.12]  # x > 0.12
    print(f"出口区域点数: {len(exit_points)}")

    # 检查壁面点（径向位置接近1）
    # 计算点到中心线的距离
    center_x = (geometry['info']['parameters']['S1'],
                geometry['info']['parameters']['S3'],
                geometry['info']['parameters']['A'])

    # 可视化
    generator.visualize_geometry(geometry, "test_geometry_enhanced.png")

    # 生成所有几何体
    all_geometries = generator.generate_all_geometries(n_geometries=9)
    print(f"\n生成几何体总数: {len(all_geometries)}")

    # 保存所有几何体
    output_dir = "geometries_enhanced"
    for geom in all_geometries:
        generator.save_geometry(geom, output_dir)
        print(f"已保存: {geom['name']}")

    print(f"\n所有几何体已保存到目录: {output_dir}")