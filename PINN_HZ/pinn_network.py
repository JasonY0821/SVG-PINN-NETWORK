# pinn_network.py
"""
PINN网络架构实现 - 严格遵循论文描述
包含：DomainFCNN, HardBoundaryFunction, MultiCasePINN, MultiCaseWidePINN, PulsatilePINN
修复版本：修正硬边界函数和初始场估计，与pinn_trainer.py和main_pinn.py保持兼容
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import yaml
import math
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# 加载配置 - 添加容错机制
def load_config(config_path: str = "config_pinn.yaml"):
    """加载配置文件，如果不存在则创建默认配置"""
    if not os.path.exists(config_path):
        logger.warning(f"配置文件 {config_path} 不存在，创建默认配置")
        create_default_config(config_path)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


# 创建默认配置的函数
def create_default_config(config_path: str = "config_pinn.yaml"):
    """创建默认配置文件"""
    default_config = {
        'model': {
            'type': 'standard',
            'hidden_dim': 128,  # 默认较小以便测试
            'num_layers': 3,
            'use_hard_boundary': True,
            'hard_boundary_power': 8,
            'use_initial_field': True,
            'input_dimensions': {
                'coordinates_dim': 3,
                'geometry_params_dim': 4,
                'tsc_features_dim': 14,
                'total_input_dim': 21
            }
        },
        'data': {
            'key_names': {
                'coordinates': 'xyz',
                'geometry_params': 'lambda_params',
                'tsc_features': 'tsc_features',
                'velocity': 'velocity',
                'pressure': 'pressure',
                'wss': 'wss',
                'points': 'points'
            },
            'v_max': 0.12,
            'r_max': 0.006,
            'length': 0.3
        },
        'loss': {
            'rho': 1060.0,
            'mu': 0.0038,
            'U_char': 0.5,
            'L_char': 0.012
        },
        'geometry': {
            'r_max': 0.006,
            'length': 0.3
        }
    }

    # 确保目录存在
    os.makedirs(os.path.dirname(os.path.abspath(config_path)), exist_ok=True)

    with open(config_path, 'w') as f:
        yaml.dump(default_config, f, default_flow_style=False)

    logger.info(f"默认配置文件已创建: {config_path}")
    return default_config


# 全局配置
CONFIG = load_config()


class InitialFieldEstimator:
    """
    初始场估计器 - 论文第2.5节
    估计初始速度场u0和压力场p0
    """

    def __init__(self,
                 v_max: float = None,
                 L_char: float = None,
                 rho: float = None,
                 r_max: float = None,
                 vessel_length: float = None):
        """初始化"""
        if v_max is None:
            v_max = CONFIG['data']['v_max']
        if L_char is None:
            L_char = CONFIG['loss']['L_char']
        if rho is None:
            rho = CONFIG['loss']['rho']
        if r_max is None:
            r_max = CONFIG['geometry']['r_max']
#
        if vessel_length is None:
            vessel_length = CONFIG['geometry']['length']  # 0.3 m
        self.vessel_length = vessel_length
#
        self.v_max = v_max
        self.L_char = L_char
        self.rho = rho
        self.r_max = r_max
        self.mu = CONFIG['loss']['mu']
#
        self.p_inlet = CONFIG['boundary_conditions']['p_inlet']
        self.p_outlet = 0.0
#
        self.wall_threshold = CONFIG['geometry']['wall_threshold']   #0.1625  从配置文件读取

#
        logger.info(f"InitialFieldEstimator初始化: v_max={v_max}, L_char={L_char}, rho={rho}")
#
    def estimate_velocity_field(self, tsc_features, lambda_params):
        batch_size = tsc_features.shape[0]
        device = tsc_features.device

        d_wall = tsc_features[:, 0].clamp(0.0, 1.0)  # 归一化壁面距离
        r_norm_sq = 1.0 - d_wall
        A_r = tsc_features[:, 1].clamp(0.2, 10.0)

        u_axial = self.v_max * (1.0 - r_norm_sq) / (A_r + 1e-8)

        u0 = torch.zeros(batch_size, 3, device=device)
        u0[:, 0] = u_axial

        r_y = tsc_features[:, 6]
        r_z = tsc_features[:, 7]
        u0[:, 1] = 0.01 * self.v_max * r_y * (1.0 - r_norm_sq)
        u0[:, 2] = 0.01 * self.v_max * r_z * (1.0 - r_norm_sq)

        # 关键修正：应用壁面衰减因子
        decay = d_wall.unsqueeze(-1)  # [batch, 1]
        u0 = u0 * decay

        return u0

#
    def estimate_pressure_field(self,
                                tsc_features: torch.Tensor,
                                lambda_params: torch.Tensor) -> torch.Tensor:
        """
        估计初始压力场 - 论文公式
        p0 = 0.5 * Δp_ext * (1 - d_ct) + 0.25 * [v_max * (1 - 1/A_r)]²

        其中Δp_ext是估计的整管压降
        """
        batch_size = tsc_features.shape[0]
        device = tsc_features.device

        # 提取特征
        d_ct = tsc_features[:, 2]  # 沿中心线归一化距离 [0,1]
        A_r = tsc_features[:, 1].clamp(0.1, 10.0)  # 面积比

        # 估计整管压降Δp_ext（使用泊肃叶定律简化）
        # Δp = 8 * μ * L * Q / (π * R⁴)
#
        L = self.vessel_length  #  使用实际血管长度
#
        R = self.r_max * torch.sqrt(A_r)  # 从面积比估算半径

        # 计算特征流量
        Q_char = math.pi * self.r_max ** 2 * self.v_max * 0.5  # 平均速度是v_max的一半

        # 计算压降(论文)
        delta_p = 8 * self.mu * L * Q_char / (math.pi * R ** 4 + 1e-8)
        # 计算压力场
        p0 = 0.5 * delta_p * (1.0 - d_ct) + 0.25 * (self.v_max * (1.0 - 1.0 / (A_r + 1e-8))) ** 2

        """
        线性压力下降：p = p_inlet * (1 - d_ct) + p_outlet * d_ct
        """
        return p0


class HardBoundaryFunction:
    """
    硬边界函数 - 强制无滑移壁面条件
    论文中使用8次幂律
    """

    def __init__(self, power: int = None):
        if power is None:
            power = CONFIG['model']['hard_boundary_power']
        self.power = power

    def compute_hb_corrected(self, d_wall: torch.Tensor) -> torch.Tensor:
        """
        修正的硬边界计算（论文公式8的正确实现）

        论文公式: hb(R, r_x, r_y) = 1 - ( (r_x² + r_y²) / R² )^(n/2)
        其中 d_wall = 1 - (r_y² + r_z²)/R²

        所以: hb = 1 - (1 - d_wall)^(n/2)
        """
        # 确保d_wall在合理范围
        d_wall = torch.clamp(d_wall, 0.0, 1.0)

        # 计算 (1 - d_wall)^(n/2)
        # 对应论文中的 (r_y² + r_z²)/R²)^(n/2)
        n_over_2 = self.power / 2.0
        norm_r_pow = torch.pow(1.0 - d_wall + 1e-8, n_over_2)

        # 计算硬边界函数
        hb = 1.0 - norm_r_pow

        return hb

    def compute_hb(self, d_wall: torch.Tensor,
                   r_y: torch.Tensor,
                   r_z: torch.Tensor,
                   radius: torch.Tensor) -> torch.Tensor:
        """
        计算硬边界函数值

        Args:
            d_wall: 归一化壁面距离
            r_y, r_z: 局部坐标
            radius: 截面半径

        Returns:
            hb: 硬边界函数值 [batch_size]
        """
        # 计算归一化径向距离
        if radius is not None:
            # 使用给定的半径
            norm_r = (r_y ** 2 + r_z ** 2) / (radius ** 2 + 1e-8)
        else:
            # 使用d_wall定义 (d_wall = 1 - (r_y^2 + r_z^2)/R^2)
            norm_r = 1.0 - d_wall

        # 8次幂律
        hb = (1.0 - norm_r) ** (self.power / 2)

        return hb

    def apply_velocity_constraint(self,
                                  u_prime: torch.Tensor,
                                  hb: torch.Tensor,
                                  u_initial: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        应用硬边界条件到速度

        Args:
            u_prime: 网络输出的速度偏差 [batch_size, 3]
            hb: 硬边界函数值 [batch_size, 1] 或 [batch_size]
            u_initial: 初始速度剖面 [batch_size, 3]

        Returns:
            u_actual: 实际速度 [batch_size, 3]
        """
        # 扩展hb维度以便广播
        if hb.dim() == 1:
            hb = hb.unsqueeze(-1).expand(-1, u_prime.shape[1])
        elif hb.shape[1] == 1 and hb.shape[1] != u_prime.shape[1]:
            hb = hb.expand(-1, u_prime.shape[1])

        # 应用硬边界条件
        u_constrained = u_prime * hb

        # 添加初始速度剖面（如果有）
        if u_initial is not None:
            u_constrained = u_constrained + u_initial

        return u_constrained


class DomainFCNN(nn.Module):
    """
    Domain FCNN - 主干网络
    输入: 3D坐标 + 几何参数λ + X_TSC (14维)
    输出: 压力p和速度偏差u'
    """

    def __init__(self,
                 input_dim: int = None,  # 从配置读取
                 hidden_dim: int = None,
                 num_layers: int = None,
                 output_dim: int = 4):  # u', v', w', p
        super().__init__()

        # 从配置读取参数
        if input_dim is None:
            input_dimensions = CONFIG['model']['input_dimensions']
            input_dim = input_dimensions['total_input_dim']  # 3 + 4 + 14 = 21
        if hidden_dim is None:
            hidden_dim = CONFIG['model']['hidden_dim']
        if num_layers is None:
            num_layers = CONFIG['model']['num_layers']

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim

        # 构建网络层 - 论文使用SiLU激活函数
        layers = []

        # 输入层
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.SiLU())

        # 隐藏层
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.SiLU())

        # 输出层
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)

        # Xavier初始化 (论文参考文献[19])
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: [batch_size, input_dim]

        Returns:
            outputs: [batch_size, 4] - [u', v', w', p]
        """
        return self.network(x)
#
class MultiCasePINN(nn.Module):
    """
    多案例PINN网络 - 完整实现
    严格遵循论文图2的架构
    """

    def __init__(self,
                 hidden_dim: int = None,
                 num_layers: int = None,
                 use_hard_boundary: bool = None,
                 hard_boundary_power: int = None,
                 use_initial_field: bool = None,
                 compute_wss_in_network: bool = True,
                 coord_std: Optional[torch.Tensor] = None):  # 添加 coord_std 参数

        super().__init__()
#
        self.config = CONFIG  # 全局配置
#
        # 从配置读取参数
        if hidden_dim is None:
            hidden_dim = CONFIG['model']['hidden_dim']
        if num_layers is None:
            num_layers = CONFIG['model']['num_layers']
        if use_hard_boundary is None:
            use_hard_boundary = CONFIG['model']['use_hard_boundary']
        if hard_boundary_power is None:
            hard_boundary_power = CONFIG['model']['hard_boundary_power']
        if use_initial_field is None:
            use_initial_field = CONFIG['model'].get('use_initial_field', True)

        # 网络参数
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_hard_boundary = use_hard_boundary
        self.use_initial_field = use_initial_field
        self.compute_wss_in_network = compute_wss_in_network

        # 物理参数 - 直接从配置读取
        self.mu = CONFIG['loss']['mu']
        self.rho = CONFIG['loss']['rho']
        self.U_char = CONFIG['loss']['U_char']
        self.P_char = self.config['loss']['P_char']

        logger.info(f"在pinn_network中最新特征压力设置: P_char = {self.P_char:.2f} Pa ")

        # 从配置获取输入维度
        input_dimensions = CONFIG['model']['input_dimensions']

        # Domain FCNN
        self.domain_fcnn = DomainFCNN(
            input_dim=input_dimensions['total_input_dim'],
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            output_dim=4  # u', v', w', p
        )

        # 硬边界函数
        if use_hard_boundary:
            self.hard_boundary = HardBoundaryFunction(power=hard_boundary_power)

        # 初始场估计器
        if use_initial_field:
            self.initial_estimator = InitialFieldEstimator()

        # 特征归一化参数
        self.register_buffer('input_mean', torch.zeros(input_dimensions['total_input_dim']))
        self.register_buffer('input_std', torch.ones(input_dimensions['total_input_dim']))
        self.register_buffer('output_mean', torch.zeros(4))
        self.register_buffer('output_std', torch.ones(4))

        # 统一键名配置
        self.key_names = CONFIG['data']['key_names']

        logger.info(f"MultiCasePINN初始化: 输入维度={input_dimensions['total_input_dim']}, "
                    f"隐藏层={hidden_dim}, 层数={num_layers}, "
                    f"硬边界={use_hard_boundary}, 初始场={use_initial_field}")
#
        if compute_wss_in_network:
            wall_normalized_threshold = CONFIG.get('loss', {}).get('wall_normalized_threshold', 0.001)
            self.wss_calculator = WSSCalculator(
                mu=self.mu,
                rho=self.rho,
                coord_std=coord_std,
                v_max=CONFIG['data']['v_max'],
                wall_normalized_threshold=wall_normalized_threshold
            )
#
    def extract_inputs(self, batch_data: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        从批次数据中提取输入，支持多种键名

        Args:
            batch_data: 批次数据字典

        Returns:
            xyz: 坐标 [batch, 3]
            lambda_params: 几何参数 [batch, 4]
            tsc_features: TSC特征 [batch, 14]
        """
        # 提取坐标（优先使用统一键名，支持多种键名）
        xyz = None
        if self.key_names['coordinates'] in batch_data:
            xyz = batch_data[self.key_names['coordinates']]
        elif 'points' in batch_data:
            xyz = batch_data['points']
        elif 'xyz' in batch_data:
            xyz = batch_data['xyz']

        if xyz is None:
            logger.error("无法提取坐标数据")
            logger.error(f"可用键: {list(batch_data.keys())}")
            raise ValueError("无法提取坐标数据")

        # 提取几何参数
        lambda_params = None
        if self.key_names['geometry_params'] in batch_data:
            lambda_params = batch_data[self.key_names['geometry_params']]
        elif 'lambda' in batch_data:
            lambda_params = batch_data['lambda']
        elif 'lambda_params' in batch_data:
            lambda_params = batch_data['lambda_params']
        elif 'features' in batch_data:
            # 从完整特征中提取几何参数（第4-7列）
            features = batch_data['features']
            lambda_params = features[:, 3:7]

        if lambda_params is None:
            logger.warning("未找到几何参数，使用默认值")
            lambda_params = torch.ones((xyz.shape[0], 4), device=xyz.device)

        # 提取TSC特征
        tsc_features = None
        if self.key_names['tsc_features'] in batch_data:
            tsc_features = batch_data[self.key_names['tsc_features']]
        elif 'tsc' in batch_data:
            tsc_features = batch_data['tsc']
        elif 'tsc_features' in batch_data:
            tsc_features = batch_data['tsc_features']
        elif 'features' in batch_data:
            # 从完整特征中提取TSC特征（第8列及以后）
            features = batch_data['features']
            tsc_features = features[:, 7:]

        if tsc_features is None:
            logger.error("无法提取TSC特征")
            raise ValueError("无法提取TSC特征")

        # 验证维度
        if tsc_features.shape[1] != 14:
            logger.error(f"TSC特征维度错误: {tsc_features.shape}, 应为(batch, 14)")
            raise ValueError(f"TSC特征维度错误: {tsc_features.shape}")

        return xyz, lambda_params, tsc_features

    def forward_from_dict(self, batch_data: Dict[str, torch.Tensor],
                          compute_wss: bool = False) -> Dict[str, torch.Tensor]:
        """
        从字典输入的统一前向传播接口

        Args:
            batch_data: 包含输入数据的字典
            compute_wss: 是否计算WSS

        Returns:
            包含所有输出的字典
        """
        # 提取输入
        xyz, lambda_params, tsc_features = self.extract_inputs(batch_data)

        # 调用原有的forward方法
        return self.forward(
            xyz=xyz,
            lambda_params=lambda_params,
            tsc_features=tsc_features,
            compute_wss=compute_wss
        )

    def forward(self,
                xyz: torch.Tensor,
                lambda_params: torch.Tensor,
                tsc_features: torch.Tensor,
                compute_wss: bool = False) -> Dict[str, torch.Tensor]:
        """
        前向传播 - 包含硬边界和初始场

        Args:
            xyz: 3D坐标 [batch_size, 3]
            lambda_params: 几何参数 [batch_size, 4] - [S1, S3, S4, A]
            tsc_features: TSC特征 [batch_size, 14]
            compute_wss: 是否计算WSS

        Returns:
            outputs: 包含速度、压力、WSS的字典
        """
        # 验证输入维度
        if xyz.shape[1] != 3:
            logger.error(f"坐标维度错误: {xyz.shape}, 应为(batch, 3)")
            raise ValueError(f"坐标维度错误: {xyz.shape}")

        if lambda_params.shape[1] != 4:
            logger.error(f"几何参数维度错误: {lambda_params.shape}, 应为(batch, 4)")
            raise ValueError(f"几何参数维度错误: {lambda_params.shape}")

        if tsc_features.shape[1] != 14:
            logger.error(f"TSC特征维度错误: {tsc_features.shape}, 应为(batch, 14)")
            raise ValueError(f"TSC特征维度错误: {tsc_features.shape}")

        # 拼接输入
        inputs = torch.cat([xyz, lambda_params, tsc_features], dim=-1)

        # Domain FCNN前向传播
        outputs_prime = self.domain_fcnn(inputs)
#
        # 从网络输出分离速度偏差和压力
        u_prime = outputs_prime[:, :3]  #
        p_prime = outputs_prime[:, 3]  #
#
        u_prime = u_prime * self.U_char  # 使用 self.U_char 而非硬编码 0.14
        logger.debug(f"速度偏差已缩放: 原最大值={u_prime.max().item() / 0.14:.3f}, 缩放后={u_prime.max().item():.3f}")
#

        P_char = self.P_char

        p_prime = p_prime * P_char
        logger.debug(f"压力已缩放: 原最大值={p_prime.max().item() / P_char:.3f}, 缩放后={p_prime.max().item():.3f} Pa")
#
        # 提取TSC特征中的关键信息
        d_wall = tsc_features[:, 0].clamp(0.0, 1.0)  # 归一化壁面距离
#
        # if (d_wall < 0.1).any() and self.training:
        #     u_prime_wall = u_prime[d_wall < 0.1]
        #     u_prime_mag = torch.norm(u_prime_wall, dim=1)
        #     logger.info(f"u_prime at wall: mean={u_prime_mag.mean():.4e}, max={u_prime_mag.max():.4e}")
#
        # 1. 计算硬边界函数
        hb = None
        if self.use_hard_boundary and hasattr(self, 'hard_boundary'):
            # 使用修正的硬边界计算
            hb = self.hard_boundary.compute_hb_corrected(d_wall)
#
        #
        if self.use_hard_boundary and hasattr(self, 'hard_boundary'):
            hb = self.hard_boundary.compute_hb_corrected(d_wall)

        # 2. 估计初始场
        u0 = None
        p0 = None
        if self.use_initial_field and hasattr(self, 'initial_estimator'):
            try:
                u0 = self.initial_estimator.estimate_velocity_field(tsc_features, lambda_params)
                p0 = self.initial_estimator.estimate_pressure_field(tsc_features, lambda_params)
            except Exception as e:
                logger.warning(f"初始场估计失败: {e}")
                # 创建零初始场
                batch_size = u_prime.shape[0]
                device = u_prime.device
                u0 = torch.zeros(batch_size, 3, device=device)
                p0 = torch.zeros(batch_size, device=device)
#
#
        # 3. 合成最终速度场：u = uʹ * hb + u0
        if hb is not None:
            # 应用硬边界条件
            hb_expanded = hb.unsqueeze(-1).expand(-1, 3)
            u_actual = u_prime * hb_expanded
        else:
            u_actual = u_prime

        # 添加初始速度场
        if u0 is not None:
            u_actual = u_actual + u0
#
#
        # 4. 合成最终压力场：p = pʹ + p0
        if p0 is not None:
            p_actual = p_prime + p0
        else:
            p_actual = p_prime

        # 构建返回字典（使用统一键名）
        results = {
            self.key_names['velocity']: u_actual,
            self.key_names['pressure']: p_actual,
            'velocity_prime': u_prime,  # 保留原始输出
            'pressure_prime': p_prime,  # 保留原始输出
        }

        # 添加调试信息
        if u0 is not None:
            results['u0'] = u0
        if p0 is not None:
            results['p0'] = p0
        if hb is not None:
            results['hb'] = hb
#
        if compute_wss and self.compute_wss_in_network:
            try:
                # 提取中心线方向
                c_hat = tsc_features[:, 3:6]  # 确保 c_hat 已定义
                wss = self.wss_calculator(
                    xyz=xyz,
                    velocity=u_actual,
                    tsc_features=tsc_features,
                    d_wall=d_wall
                )
                wss_magnitude = self.wss_calculator.compute_wss_magnitude(wss)
            except Exception as e:
                logger.warning(f"完整 WSS 计算失败，使用简化版: {e}")
                # 如果 c_hat 未定义，则在此处重新提取
                if 'c_hat' not in locals():
                    c_hat = tsc_features[:, 3:6]
                wss = self.wss_calculator.compute_wss_simplified(
                    xyz, u_actual, d_wall, c_hat, tsc_features
                )
                wss_magnitude = self.wss_calculator.compute_wss_magnitude(wss)
            results['wss'] = wss
            results['wss_magnitude'] = wss_magnitude
            results['d_wall'] = d_wall
#
        return results

#
    def set_normalization(self,
                          input_mean: torch.Tensor,
                          input_std: torch.Tensor,
                          output_mean: torch.Tensor,
                          output_std: torch.Tensor):
        """设置输入输出归一化参数"""
        self.input_mean = input_mean
        self.input_std = input_std
        self.output_mean = output_mean
        self.output_std = output_std

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """输入归一化"""
        return (x - self.input_mean) / (self.input_std + 1e-8)

    def denormalize_output(self, y: torch.Tensor) -> torch.Tensor:
        """输出反归一化"""
        return y * self.output_std + self.output_mean

    def save_model(self, path: str):
        """保存模型"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'input_mean': self.input_mean,
            'input_std': self.input_std,
            'output_mean': self.output_mean,
            'output_std': self.output_std,
            'config': {
                'hidden_dim': self.hidden_dim,
                'num_layers': self.num_layers,
                'use_hard_boundary': self.use_hard_boundary,
                'use_initial_field': self.use_initial_field
            },
            'key_names': self.key_names
        }, path)
        if hasattr(self, 'wss_calculator') and hasattr(self.wss_calculator, 'coord_std'):
            save_dict['coord_std'] = self.wss_calculator.coord_std.cpu()
        torch.save(save_dict, path)

        logger.info(f"模型已保存: {path}")

    @classmethod
    def load_model(cls, path: str, device: str = 'cpu'):
        """加载模型"""
        checkpoint = torch.load(path, map_location=device)

        # 创建模型实例
        config = checkpoint.get('config', {})
        model = cls(
            hidden_dim=config.get('hidden_dim', 128),
            num_layers=config.get('num_layers', 3),
            use_hard_boundary=config.get('use_hard_boundary', True),
            use_initial_field=config.get('use_initial_field', True)
        )

        # 加载状态
        model.load_state_dict(checkpoint['model_state_dict'])
#
        if 'coord_std' in checkpoint:
            model.wss_calculator.coord_std = checkpoint['coord_std'].to(device)
#        return model
#
        # 加载归一化参数
        if 'input_mean' in checkpoint:
            model.input_mean = checkpoint['input_mean']
            model.input_std = checkpoint['input_std']
            model.output_mean = checkpoint['output_mean']
            model.output_std = checkpoint['output_std']

        # 加载键名配置
        if 'key_names' in checkpoint:
            model.key_names = checkpoint['key_names']

        model.eval()
        logger.info(f"模型已加载: {path}")

        return model

#
class MultiCaseWidePINN(MultiCasePINN):
    """多案例宽网络版本 - 论文中6x2048"""

    def __init__(self,
                 hidden_dim: int = None,
                 num_layers: int = None,
                 use_hard_boundary: bool = None,
                 hard_boundary_power: int = None,
                 use_initial_field: bool = None,
                 compute_wss_in_network: bool = True):  # 添加新参数
        # 从配置读取参数
        if hidden_dim is None:
            # 宽网络使用更大隐藏层
            if CONFIG['model'].get('type') == 'wide':
                hidden_dim = CONFIG['model']['hidden_dim'] * 2
            else:
                hidden_dim = CONFIG['model']['hidden_dim']

        if use_initial_field is None:
            use_initial_field = CONFIG['model'].get('use_initial_field', True)

        super().__init__(
            hidden_dim=hidden_dim,
            num_layers=num_layers if num_layers is not None else CONFIG['model']['num_layers'],
            use_hard_boundary=use_hard_boundary if use_hard_boundary is not None else CONFIG['model'][
                'use_hard_boundary'],
            hard_boundary_power=hard_boundary_power if hard_boundary_power is not None else CONFIG['model'][
                'hard_boundary_power'],
            use_initial_field=use_initial_field,
            compute_wss_in_network=compute_wss_in_network  # 传递新参数
        )

        logger.info(f"MultiCaseWidePINN初始化: 隐藏层={hidden_dim}, WSS计算={compute_wss_in_network}")
#

class PulsatilePINN(nn.Module):
    """
    脉动流PINN网络 - 时间相关
    论文中分离速度和压力网络
    """

    def __init__(self,
                 hidden_dim: int = None,
                 num_layers: int = None,
                 fourier_embedding_dim: int = 36):
        super().__init__()

        # 从配置读取参数
        if hidden_dim is None:
            hidden_dim = CONFIG['model']['hidden_dim']
        if num_layers is None:
            num_layers = CONFIG['model']['num_layers']

        # Fourier嵌入维度
        self.fourier_embedding_dim = fourier_embedding_dim

        # 速度网络和压力网络 - 使用较小的网络以减少复杂度
        self.velocity_net = MultiCasePINN(
            hidden_dim=hidden_dim,
            num_layers=num_layers
        )

        self.pressure_net = MultiCasePINN(
            hidden_dim=hidden_dim,
            num_layers=num_layers
        )

        # Fourier嵌入（论文参考文献[22]） - 修复维度
        self.fourier_weights = nn.Parameter(
            torch.randn(fourier_embedding_dim, 1) * 10.0
        )

        # 时间特征处理网络 - 新增：将时间特征映射到合适维度
        self.time_processor = nn.Sequential(
            nn.Linear(fourier_embedding_dim * 2, 32),
            nn.SiLU(),
            nn.Linear(32, 14)  # 输出维度与TSC特征一致
        )

        # 统一键名配置
        self.key_names = CONFIG['data']['key_names']

        logger.info(f"PulsatilePINN初始化: 隐藏层={hidden_dim}, Fourier嵌入={fourier_embedding_dim}")

    def fourier_embedding(self, t: torch.Tensor) -> torch.Tensor:
        """
        Fourier时间嵌入 - 修复版本

        Args:
            t: 时间 [batch_size, 1]

        Returns:
            embedded: Fourier嵌入特征 [batch_size, fourier_embedding_dim*2]
        """
        # 计算Fourier特征 - 确保维度正确
        batch_size = t.shape[0]
        device = t.device

        # 重塑t为[batch_size, 1]以进行矩阵乘法
        t_reshaped = t.view(batch_size, 1)

        # 频率参数
        omega = 2 * np.pi * self.fourier_weights  # [fourier_embedding_dim, 1]

        # 计算sin和cos特征
        sin_features = torch.sin(torch.matmul(t_reshaped, omega.t()))  # [batch_size, fourier_embedding_dim]
        cos_features = torch.cos(torch.matmul(t_reshaped, omega.t()))  # [batch_size, fourier_embedding_dim]

        # 拼接特征
        embedding = torch.cat([sin_features, cos_features], dim=-1)  # [batch_size, fourier_embedding_dim*2]

        return embedding

    def forward(self,
                batch_data: Dict[str, torch.Tensor],
                time: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """
        脉动流前向传播 - 修复版本

        Args:
            batch_data: 批次数据字典
            time: 时间 [batch_size, 1] 或 [batch_size]

        Returns:
            outputs: 包含速度和压力的字典
        """
        batch_size = batch_data[self.key_names['coordinates']].shape[0]
        device = batch_data[self.key_names['coordinates']].device

        if time is None:
            logger.warning("PulsatilePINN需要时间输入，使用零时间")
            time = torch.zeros((batch_size, 1), device=device)

        # 确保时间维度正确
        if time.dim() == 1:
            time = time.unsqueeze(-1)  # [batch_size, 1]

        # Fourier时间嵌入
        time_features = self.fourier_embedding(time)  # [batch_size, fourier_embedding_dim*2]

        # 处理时间特征
        processed_time_features = self.time_processor(time_features)  # [batch_size, 14]

        # 提取输入数据
        xyz, lambda_params, tsc_features = self.velocity_net.extract_inputs(batch_data)

        # 将处理后的时间特征拼接到TSC特征中
        # 这里使用简单的相加，也可以考虑其他融合方式
        tsc_with_time = tsc_features + processed_time_features

        # 创建包含时间特征的批次数据
        batch_data_with_time = {
            self.key_names['coordinates']: xyz,
            self.key_names['geometry_params']: lambda_params,
            self.key_names['tsc_features']: tsc_with_time
        }

        # 分别计算速度和压力
        velocity_results = self.velocity_net.forward_from_dict(batch_data_with_time, compute_wss=False)
        pressure_results = self.pressure_net.forward_from_dict(batch_data_with_time, compute_wss=False)

        return {
            self.key_names['velocity']: velocity_results[self.key_names['velocity']],
            self.key_names['pressure']: pressure_results[self.key_names['pressure']],
            'time': time,
            'time_features': time_features
        }

    def set_normalization(self,
                          input_mean: torch.Tensor,
                          input_std: torch.Tensor,
                          output_mean: torch.Tensor,
                          output_std: torch.Tensor):
        """设置输入输出归一化参数"""
        self.velocity_net.set_normalization(input_mean, input_std, output_mean, output_std)
        self.pressure_net.set_normalization(input_mean, input_std, output_mean, output_std)

    def save_model(self, path: str):
        """保存模型"""
        torch.save({
            'velocity_net_state_dict': self.velocity_net.state_dict(),
            'pressure_net_state_dict': self.pressure_net.state_dict(),
            'fourier_weights': self.fourier_weights,
            'key_names': self.key_names,
            'config': {
                'hidden_dim': self.velocity_net.hidden_dim,
                'num_layers': self.velocity_net.num_layers,
                'fourier_embedding_dim': self.fourier_embedding_dim
            }
        }, path)
        logger.info(f"PulsatilePINN模型已保存: {path}")

    @classmethod
    def load_model(cls, path: str, device: str = 'cpu'):
        """加载模型"""
        checkpoint = torch.load(path, map_location=device)

        # 创建模型实例
        config = checkpoint.get('config', {})
        model = cls(
            hidden_dim=config.get('hidden_dim', 128),
            num_layers=config.get('num_layers', 3),
            fourier_embedding_dim=config.get('fourier_embedding_dim', 36)
        )

        # 加载状态
        model.velocity_net.load_state_dict(checkpoint['velocity_net_state_dict'])
        model.pressure_net.load_state_dict(checkpoint['pressure_net_state_dict'])
        model.fourier_weights = checkpoint['fourier_weights']

        # 加载键名配置
        if 'key_names' in checkpoint:
            model.key_names = checkpoint['key_names']

        model.eval()
        logger.info(f"PulsatilePINN模型已加载: {path}")

        return model
#
class WSSCalculator(nn.Module):
    """
    壁面剪切应力计算器 - 基于血管几何的正确实现
    利用TSC特征中的中心线方向计算准确的法向量
    """
    def __init__(self, mu=None, rho=None, coord_std=None, v_max=None, wall_normalized_threshold=None):
        super().__init__()
#
        # 从配置读取物理参数
        if mu is None:
            mu = CONFIG['loss']['mu']
        if rho is None:
            rho = CONFIG['loss']['rho']
        self.mu = mu
        self.rho = rho
        self.epsilon = 1e-8
        # 几何参数
        self.r_max = CONFIG['geometry']['r_max']
        self.length = CONFIG['geometry']['length']
        self._warned_no_wall = False  # 新增：控制无壁面点警告只打印一次
        # 坐标标准差 - 用于梯度反归一化
        if coord_std is not None:
            if isinstance(coord_std, (float, int)):
                coord_std = torch.tensor([coord_std, coord_std, coord_std])
            elif isinstance(coord_std, (list, tuple)):
                coord_std = torch.tensor(coord_std)
            self.register_buffer('coord_std', coord_std.float())
        else:
            # 默认值，稍后可以通过 set_coord_std 方法设置
            self.register_buffer('coord_std', torch.ones(3))
        # 坐标缩放因子（向后兼容）
        self.coord_scale = CONFIG['geometry'].get('coord_scale', 1.0)
        self.wall_threshold = CONFIG['geometry']['wall_threshold']

        if v_max is None:
            v_max = CONFIG['data'].get('v_max', 0.12)
        self.v_max = v_max
#
        if wall_normalized_threshold is None:
            # 从全局配置读取，若无则用默认值 0.001
            wall_normalized_threshold = CONFIG.get('loss', {}).get('wall_normalized_threshold', 0.001)
        self.wall_normalized_threshold = wall_normalized_threshold
        logger.info(f"WSSCalculator初始化: mu={mu}, rho={rho}, r_max={self.r_max}, "
                    f"coord_std={self.coord_std}, wall_normalized_threshold={self.wall_normalized_threshold}")
#
    def set_coord_std(self, coord_std: torch.Tensor):
        """设置坐标标准差（在知道数据统计后调用）"""
        self.coord_std = coord_std.to(self.coord_std.device)
        logger.info(f"坐标标准差已更新: {self.coord_std}")

    def compute_velocity_gradient(self, xyz: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        """
        计算速度梯度，并正确转换为物理梯度

        Args:
            xyz: 归一化坐标 [batch, 3]（输入到网络的坐标）
            velocity: 物理速度 [batch, 3]（网络输出的速度）

        Returns:
            grad_velocity: 物理速度梯度 [batch, 3, 3]
        """
        if not xyz.requires_grad:
            xyz.requires_grad_()
        if not velocity.requires_grad:
            velocity.requires_grad_()

        batch_size = xyz.shape[0]
        device = xyz.device
        grad_norm = torch.zeros(batch_size, 3, 3, device=device)

        # 计算对归一化坐标的梯度
        for i in range(3):
            for j in range(3):
                v_component = velocity[:, i]
                grad = torch.autograd.grad(
                    outputs=v_component,
                    inputs=xyz,
                    grad_outputs=torch.ones_like(v_component),
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                if grad is not None:
                    grad_norm[:, i, j] = grad[:, j]
                else:
                    grad_norm[:, i, j] = 0.0

        # 转换为物理梯度： dV/dx_phys = (dV/dx_norm) * (dx_norm/dx_phys)
        # 其中 dx_norm/dx_phys = 1/coord_std
        # 注意：coord_std 是每个坐标维度的标准差，形状为 (3,)
        # 需要扩展维度以匹配 grad_norm 的形状 [batch, 3, 3]
        coord_std_expanded = self.coord_std.view(1, 1, 3)  # [1, 1, 3]
        grad_phys = grad_norm / coord_std_expanded
#
        grad_norm_before = torch.norm(grad_norm.view(batch_size, -1), dim=1).mean().item()
        grad_phys_norm = torch.norm(grad_phys.view(batch_size, -1), dim=1).mean().item()
        logger.info(
            f"Gradient scaling: before={grad_norm_before:.4e}, after={grad_phys_norm:.4e}, ratio={grad_phys_norm / (grad_norm_before + 1e-12):.3f}")
#
        return grad_phys

    def compute_velocity_gradient_v2(self, xyz_norm, velocity_phys):
        """
        xyz_norm: 归一化坐标（输入到网络的）
        velocity_phys: 物理速度（网络输出的）
        """
        if not xyz_norm.requires_grad:
            xyz_norm.requires_grad_()
        if not velocity_phys.requires_grad:
            velocity_phys.requires_grad_()

        # 计算对归一化坐标的梯度
        grad_norm = torch.zeros(batch_size, 3, 3, device=device)
        for i in range(3):
            for j in range(3):
                v_component = velocity_phys[:, i]
                grad = torch.autograd.grad(
                    outputs=v_component,
                    inputs=xyz_norm,
                    grad_outputs=torch.ones_like(v_component),
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                if grad is not None:
                    grad_norm[:, i, j] = grad[:, j]

        # 转换为物理梯度： dV/dx_phys = (dV/dx_norm) * (dx_norm/dx_phys)
        # 其中 dx_norm/dx_phys = 1/std
        grad_phys = grad_norm / self.coord_std

        return grad_phys
#
    def compute_wall_normal_simple_v2(self,
                                      tsc_features: torch.Tensor,
                                      xyz: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        基于 TSC 特征的简化法向量计算（改进版）

        Args:
            tsc_features: TSC特征 [batch, 14]
                         索引0: d_wall (归一化壁面距离)
                         索引1: A_r (面积比)
                         索引6: r_y (局部y坐标)
                         索引7: r_z (局部z坐标)
            xyz: 全局坐标 [batch, 3] (已弃用，仅保留参数以兼容旧调用，可传入None)

        Returns:
            normal: 单位法向量 [batch, 3]，指向血管中心线（径向向内）
        """
        device = tsc_features.device
        batch_size = tsc_features.shape[0]

        # 1. 提取必要特征
        d_wall = tsc_features[:, 0]  # [batch] （仅用于后续可能扩展，当前未直接使用）
        A_r = tsc_features[:, 1]  # [batch] （仅用于后续可能扩展）
        r_y = tsc_features[:, 6]  # [batch]
        r_z = tsc_features[:, 7]  # [batch]

        # 2. 提取中心线方向并归一化
        c_hat = tsc_features[:, 3:6]  # [batch, 3]
        c_hat_norm = torch.norm(c_hat, dim=1, keepdim=True) + self.epsilon
        c_hat = c_hat / c_hat_norm

        # 3. 构建局部坐标系（与 compute_wall_normal_from_tsc 保持一致）
        #    参考向量 (1,0,0)，若平行则改用 (0,1,0)
        ref = torch.tensor([1.0, 0.0, 0.0], device=device).unsqueeze(0).expand(batch_size, 3)
        dot = torch.abs(torch.sum(c_hat * ref, dim=1, keepdim=True))
        parallel_mask = dot > 0.99
        if parallel_mask.any():
            ref_alt = torch.tensor([0.0, 1.0, 0.0], device=device).unsqueeze(0)
            ref = torch.where(parallel_mask, ref_alt, ref)

        # x_axis = ref × z_axis
        x_axis = torch.cross(ref, c_hat, dim=1)
        x_norm = torch.norm(x_axis, dim=1, keepdim=True) + self.epsilon
        x_axis = x_axis / x_norm

        # y_axis = z_axis × x_axis
        y_axis = torch.cross(c_hat, x_axis, dim=1)
        y_norm = torch.norm(y_axis, dim=1, keepdim=True) + self.epsilon
        y_axis = y_axis / y_norm

        # 4. 计算全局坐标系下的径向向量
        #    局部坐标 (r_y, r_z) 对应全局分量：r_y * x_axis + r_z * y_axis
        radial_global = r_y.unsqueeze(-1) * x_axis + r_z.unsqueeze(-1) * y_axis  # [batch, 3]

        # 5. 归一化并取反（从壁面指向中心线）
        radial_norm = torch.norm(radial_global, dim=1, keepdim=True) + self.epsilon
        normal = -radial_global / radial_norm

        return normal

    def compute_wss_from_gradients(self,
                                   grad_velocity: torch.Tensor,
                                   normal: torch.Tensor,
                                   wall_mask: torch.Tensor) -> torch.Tensor:
        """
        从速度梯度和法向量计算WSS
        """
        batch_size = grad_velocity.shape[0]
        device = grad_velocity.device

        # 初始化WSS
        wss = torch.zeros(batch_size, 3, device=device)

        if not wall_mask.any():
            return wss

        # 提取壁面点数据
        grad_wall = grad_velocity[wall_mask]  # [n_wall, 3, 3]
        normal_wall = normal[wall_mask]  # [n_wall, 3]

        # 1. 计算应变率张量: γ̇ = 0.5 * (∇u + (∇u)^T)
        strain_rate = 0.5 * (grad_wall + grad_wall.transpose(1, 2))
        strain_norm = torch.norm(strain_rate.view(-1, 9), dim=1).mean().item()

        # 2. 计算应力张量: σ = 2 * μ * γ̇
        stress = 2.0 * self.mu * strain_rate
        stress_norm = torch.norm(stress.view(-1, 9), dim=1).mean().item()

        # 3. 计算应力在法向的投影: σ·n
        # stress: [n_wall, 3, 3], normal_wall: [n_wall, 3] -> [n_wall, 3]
        stress_normal = torch.bmm(stress, normal_wall.unsqueeze(-1)).squeeze(-1)
        stress_normal_norm = torch.norm(stress_normal, dim=1).mean().item()

        # 4. 计算法向应力分量: (n·σ·n) = n·(σ·n)
        normal_stress = torch.sum(normal_wall * stress_normal, dim=1, keepdim=True)  # [n_wall, 1]
        normal_stress_norm = normal_stress.abs().mean().item()

        # 5. 计算壁面剪切应力: τ_w = σ·n - (n·σ·n)n
        wss_wall = stress_normal - normal_stress * normal_wall
        wss_wall_norm = torch.norm(wss_wall, dim=1).mean().item()

        logger.info(f"[WSS Debug] strain_norm={strain_norm:.4e}, stress_norm={stress_norm:.4e}, "
                    f"stress_normal_norm={stress_normal_norm:.4e}, normal_stress_norm={normal_stress_norm:.4e}, "
                    f"wss_norm={wss_wall_norm:.4e}")

        # 6. 放回完整张量
        wss[wall_mask] = wss_wall

        return wss

    def forward(self,
                xyz: torch.Tensor,
                velocity: torch.Tensor,
                tsc_features: torch.Tensor = None,
                d_wall: torch.Tensor = None) -> torch.Tensor:
        """
        计算壁面剪切应力 - 完整版本
        Args:
            xyz: 坐标 [batch, 3]
            velocity: 速度 [batch, 3]
            tsc_features: TSC特征 [batch, 14]（包含中心线方向等信息）
            d_wall: 归一化壁面距离 [batch]（如果单独提供）
        Returns:
            wss: 壁面剪切应力 [batch, 3]
        """
        batch_size = xyz.shape[0]
        device = xyz.device
#
#        logger.info(f"[WSSCalculator] mu = {self.mu:.6f}, coord_std = {self.coord_std.tolist()}")
#
        # 检查输入
        if tsc_features is None:
            logger.error("WSS计算需要tsc_features，但未提供")
            return torch.zeros_like(velocity)

        # 提取d_wall（如果未单独提供）
        if d_wall is None:
            d_wall = tsc_features[:, 0]  # 索引0: d_wall

        # 提取中心线方向
        c_hat = tsc_features[:, 3:6]  # 索引3-5: c_hat_x, c_hat_y, c_hat_z

        # 1. 识别壁面点 - 使用归一化阈值
        wall_threshold = self.wall_normalized_threshold
        wall_mask = d_wall < wall_threshold

        logger.info(f"[WSSCalculator] Using normalized wall_threshold = {wall_threshold}")
#
        # 新增：无壁面点时只打印一次警告
        if wall_mask.sum() == 0 and not self._warned_no_wall:
            logger.warning("当前批次无壁面点，后续批次可能恢复正常")
            self._warned_no_wall = True
#
        # 在计算 wall_mask 后
        with torch.no_grad():
            wall_ratio = wall_mask.float().mean().item()
            logger.info(f"Wall mask ratio: {wall_ratio:.4f} ({wall_mask.sum().item()}/{len(wall_mask)})")
        #     # 可选：输出 d_wall 的分布
            logger.info(
                f"d_wall stats: min={d_wall.min().item():.4f}, max={d_wall.max().item():.4f}, mean={d_wall.mean().item():.4f}")
#
        wall_count = wall_mask.sum().item()
        logger.debug(f"检测到{wall_count}个壁面点（d_wall < {wall_threshold})")

        # 2. 计算准确的壁面法向量（使用中心线方向）
#        normal = self.compute_wall_normal_from_tsc(tsc_features, xyz)
        normal = self.compute_wall_normal_simple_v2(tsc_features, xyz)
#
        # 在 compute_wall_normal_from_tsc 之后
        # normal_norm = torch.norm(normal, dim=1)
        # logger.info(
        #     f"Normal vector norm: mean={normal_norm.mean():.4f}, min={normal_norm.min():.4f}, max={normal_norm.max():.4f}")
        #
        # 检查与中心线方向的正交性
        # c_hat = tsc_features[:, 3:6]
        # dot = torch.abs(torch.sum(normal * c_hat, dim=1)).mean()
        # logger.info(f"Normal-C_hat dot product (abs mean): {dot:.4f}")

#        # 检查法向量质量
        normal_norm = torch.norm(normal[wall_mask], dim=1)
#
        if normal_norm.numel() > 0:
            logger.info(
                f"Normal vector norm on wall: mean={normal_norm.mean():.4f}, min={normal_norm.min():.4f}, max={normal_norm.max():.4f}")
#
        valid_normal_mask = normal_norm > 0.5
        if not valid_normal_mask.any():
            # 仅当有壁面点或尚未打印过警告时才输出
            if not (wall_mask.sum() == 0 and self._warned_no_wall):
                logger.warning("法向量计算异常，使用简化方法")
            normal = self.compute_wall_normal_simple_v2(tsc_features, xyz)
#
        # valid_normal_mask = normal_norm > 0.5
        #
        # if not valid_normal_mask.any():
        #     logger.warning("法向量计算异常，使用简化方法")
        #     normal = self.compute_wall_normal_simple_v2(tsc_features, xyz)  # 只传入 tsc_features 即可，xyz 可省略

        # 3. 计算速度梯度（仅对壁面点）
#
        try:
            # 修复：绝不切断计算图，直接使用原始张量
            xyz.requires_grad_()
            velocity.requires_grad_()

            # 计算梯度
            grad_velocity = self.compute_velocity_gradient(xyz, velocity)
        except Exception as e:
            logger.warning(f"速度梯度计算失败: {e}")
            return self.compute_wss_simplified(xyz, velocity, d_wall, c_hat, tsc_features)
#
        grad_norm = torch.norm(grad_velocity.view(batch_size, -1), dim=1).mean().item()
#
        # 计算完 grad_velocity 后，但在计算 wss 之前
        if wall_mask.any():
            grad_wall = grad_velocity[wall_mask]
            grad_norm = torch.norm(grad_wall.view(grad_wall.shape[0], -1), dim=1)
            logger.info(f"Wall velocity gradient norm: mean={grad_norm.mean():.4e}, max={grad_norm.max():.4e}")
#
        # 4. 计算WSS
        # 计算精确 WSS
        wss = self.compute_wss_from_gradients(grad_velocity, normal, wall_mask)
        wss_magnitude = self.compute_wss_magnitude(wss)

        # ---------- 新增：简化 WSS 对比 ----------
        if wall_mask.any():
            # 壁面点物理距离（假设 d_wall 归一化，实际距离 = d_wall * r_max）
            d_phys = d_wall[wall_mask] * self.r_max
            # 切向速度（减去法向分量）
            vel = velocity[wall_mask]
            norm = normal[wall_mask]
            vel_normal = torch.sum(vel * norm, dim=1, keepdim=True) * norm
            vel_tangent = vel - vel_normal
            vel_tangent_mag = torch.norm(vel_tangent, dim=1)
            # 简化 WSS = mu * 切向速度 / 壁面距离
            wss_simple = self.mu * vel_tangent_mag / (d_phys + 1e-8)

            # 打印对比
            logger.info(f"[WSS Check] exact WSS mean={wss_magnitude[wall_mask].mean():.4e}, "
                        f"simple WSS mean={wss_simple.mean():.4e}, "
                        f"ratio={wss_magnitude[wall_mask].mean() / (wss_simple.mean() + 1e-12):.3f}")
            # 同时打印梯度范数
            grad_wall = grad_velocity[wall_mask]
            grad_norm = torch.norm(grad_wall.view(grad_wall.shape[0], -1), dim=1)
#
            grad_norm_val = grad_norm.mean().item() if grad_norm.numel() > 0 else 0.0
            logger.info(f"[Grad] grad_norm={grad_norm_val:.4e}, mu*grad_norm={self.mu * grad_norm_val:.4e}")
#
        # 5. 验证WSS计算结果
        wss_magnitude = torch.norm(wss, dim=1)
        valid_wss_mask = (wss_magnitude > 1e-8) & ~torch.isnan(wss_magnitude) & ~torch.isinf(wss_magnitude)
#
        if valid_wss_mask.sum() == 0:
            if not (wall_mask.sum() == 0 and self._warned_no_wall):
                logger.warning("WSS计算结果异常，使用简化计算")
            wss = self.compute_wss_simplified(
                xyz, velocity, d_wall, c_hat, tsc_features  # 直接调用 self，参数名 velocity
            )
            wss_magnitude = self.compute_wss_magnitude(wss)
#
        # if valid_wss_mask.sum() == 0:
        #     logger.warning("WSS计算结果异常，使用简化计算")
        #     wss = self.compute_wss_simplified(
        #         xyz, velocity, d_wall, c_hat, tsc_features  # 直接调用 self，参数名 velocity
        #     )
        #     wss_magnitude = self.compute_wss_magnitude(wss)
#
        # 6. 记录统计信息
        valid_wss = wss_magnitude[valid_wss_mask]
        if len(valid_wss) > 0:
            logger.debug(f"WSS计算成功: 有效点={len(valid_wss)}, "
                         f"平均={valid_wss.mean():.6f}, 范围=[{valid_wss.min():.6f}, {valid_wss.max():.6f}]")

        return wss
#
    def compute_wss_simplified(self,
                               xyz: torch.Tensor,
                               velocity: torch.Tensor,
                               d_wall: torch.Tensor,
                               c_hat: torch.Tensor,
                               tsc_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        简化WSS计算（备用方法）
        优先使用基于TSC特征的精确法向量，否则回退到轴向投影法
        """
        batch_size = xyz.shape[0]
        device = xyz.device
        wss = torch.zeros_like(velocity)

        wall_threshold = 0.001
        wall_mask = (d_wall < wall_threshold)
        if not wall_mask.any():
            return wss

        xyz_wall = xyz[wall_mask]
        velocity_wall = velocity[wall_mask]
        d_wall_wall = d_wall[wall_mask]
        c_hat_wall = c_hat[wall_mask]

        # ---------- 法向量计算 ----------
        if tsc_features is not None:
            # 使用基于TSC特征的精确法向量
            tsc_wall = tsc_features[wall_mask]
            normal = self.compute_wall_normal_simple_v2(tsc_wall, xyz_wall)
        else:
            # 回退：从坐标减去轴向投影
            c_hat_norm = torch.norm(c_hat_wall, dim=1, keepdim=True) + self.epsilon
            c_hat_wall = c_hat_wall / c_hat_norm
            axial_projection = torch.sum(xyz_wall * c_hat_wall, dim=1, keepdim=True)
            radial_vector = xyz_wall - axial_projection * c_hat_wall
            radial_norm = torch.norm(radial_vector, dim=1, keepdim=True) + self.epsilon
            normal = -radial_vector / radial_norm

        # 切向速度
        velocity_normal = torch.sum(velocity_wall * normal, dim=1, keepdim=True)
        velocity_tangent = velocity_wall - velocity_normal * normal

        # 壁面距离（物理单位）
        wall_distance = d_wall_wall.unsqueeze(-1) * self.r_max
        wall_distance = torch.clamp(wall_distance, min=1e-6)

        # WSS大小
        velocity_tangent_magnitude = torch.norm(velocity_tangent, dim=1, keepdim=True)
        wss_magnitude = self.mu * velocity_tangent_magnitude / wall_distance

        # WSS方向（与切向速度相反）
        velocity_tangent_dir = velocity_tangent / (velocity_tangent_magnitude + self.epsilon)
        wss_wall = -wss_magnitude * velocity_tangent_dir

        wss[wall_mask] = wss_wall
        return wss
#
    def compute_wss_magnitude(self, wss: torch.Tensor) -> torch.Tensor:
        """计算WSS大小"""
        return torch.norm(wss, dim=1)
#

def test_network_key_name_fix():
    """测试网络键名修复"""
    print("=" * 70)
    print("测试网络键名修复")
    print("=" * 70)

    # 创建测试数据
    batch_size = 32
    device = 'cpu'

    # 测试数据（多种键名组合）
    test_cases = [
        {
            'name': '标准键名',
            'data': {
                'xyz': torch.randn(batch_size, 3, device=device),
                'lambda_params': torch.randn(batch_size, 4, device=device),
                'tsc_features': torch.randn(batch_size, 14, device=device)
            }
        },
        {
            'name': '兼容键名',
            'data': {
                'points': torch.randn(batch_size, 3, device=device),
                'lambda': torch.randn(batch_size, 4, device=device),
                'tsc': torch.randn(batch_size, 14, device=device)
            }
        },
        {
            'name': '混合键名',
            'data': {
                'xyz': torch.randn(batch_size, 3, device=device),
                'lambda_params': torch.randn(batch_size, 4, device=device),
                'tsc': torch.randn(batch_size, 14, device=device)
            }
        }
    ]

    # 测试各种网络
    networks = [
        ('MultiCasePINN', MultiCasePINN()),
        ('MultiCaseWidePINN', MultiCaseWidePINN()),
        ('PulsatilePINN', PulsatilePINN())
    ]

    results = {}

    for network_name, network in networks:
        print(f"\n测试网络: {network_name}")
        print("-" * 50)

        for test_case in test_cases:
            print(f"  用例: {test_case['name']}")

            try:
                # 测试forward_from_dict方法
                if hasattr(network, 'forward_from_dict'):
                    outputs = network.forward_from_dict(test_case['data'])
                    key_names = network.key_names if hasattr(network, 'key_names') else CONFIG['data']['key_names']

                    # 检查输出键名
                    if key_names['velocity'] in outputs:
                        print(f"    ✅ 成功输出速度: {outputs[key_names['velocity']].shape}")
                    else:
                        print(f"    ❌ 缺失速度输出")
                        print(f"    可用键: {list(outputs.keys())}")

                    if key_names['pressure'] in outputs:
                        print(f"    ✅ 成功输出压力: {outputs[key_names['pressure']].shape}")

                    results[f"{network_name}_{test_case['name']}"] = '✅ 通过'
                else:
                    # 测试原有forward方法
                    xyz = test_case['data'].get('xyz') or test_case['data'].get('points')
                    lambda_params = test_case['data'].get('lambda_params') or test_case['data'].get('lambda')
                    tsc_features = test_case['data'].get('tsc_features') or test_case['data'].get('tsc')

                    outputs = network(
                        xyz=xyz,
                        lambda_params=lambda_params,
                        tsc_features=tsc_features
                    )

                    print(f"    ✅ 成功输出: {list(outputs.keys())}")
                    results[f"{network_name}_{test_case['name']}"] = '✅ 通过'

            except Exception as e:
                print(f"    ❌ 失败: {str(e)[:100]}")
                results[f"{network_name}_{test_case['name']}"] = f'❌ 失败: {str(e)[:50]}...'

    # 汇总结果
    print("\n" + "=" * 70)
    print("测试结果汇总:")
    print("=" * 70)

    for key, result in results.items():
        print(f"  {key:40s}: {result}")

    return all('✅' in result for result in results.values())


if __name__ == "__main__":
    print("运行网络键名修复测试...")
    success = test_network_key_name_fix()

    if success:
        print("\n✅ 网络键名修复测试全部通过！")
    else:
        print("\n❌ 部分测试失败，请检查错误信息")