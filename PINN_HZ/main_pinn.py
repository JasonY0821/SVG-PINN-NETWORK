# main_pinn.py
"""
PINN主程序 - 整合所有模块，提供命令行接口
"""

import torch
import numpy as np
import argparse
import logging
import sys
import yaml
from pathlib import Path
import json
from typing import Dict, Any

sys.path.append('.')

from pinn_network import MultiCasePINN, MultiCaseWidePINN
from pinn_loss import PINNLoss
from pinn_data import PINNDataset, PINNDataLoader
from pinn_trainer import PINNTrainer
from advanced_geometry_generator import AdvancedGeometryGenerator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pinn_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PINNPipeline:
    """
    PINN管道 - 端到端的训练和推理流程
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        data_config = config.get('data', {})
        self.key_names = data_config.get('key_names', {
            'coordinates': 'xyz',
            'geometry_params': 'lambda_params',
            'tsc_features': 'tsc_features',
            'velocity': 'velocity',
            'pressure': 'pressure',
            'points': 'points'
        })

        self.output_dir = Path(config.get('output_dir', 'pinn_results'))
        self.output_dir.mkdir(exist_ok=True)
        self.models_dir = self.output_dir / "models"
        self.models_dir.mkdir(exist_ok=True)
        self.data_dir = self.output_dir / "data"
        self.data_dir.mkdir(exist_ok=True)
        self.results_dir = self.output_dir / "results"
        self.results_dir.mkdir(exist_ok=True)

        self.geometry_generator = None
        self.dataset = None
        self.model = None
        self.loss_calculator = None
        self.trainer = None

        geometry_config = config.get('geometry', {})
        self.geometry_generator = AdvancedGeometryGenerator(
            r_max=geometry_config.get('r_max', 0.006),
            length=geometry_config.get('length', 0.3)
        )

        logger.info(f"PINN管道初始化完成")
        logger.info(f"  输出目录: {self.output_dir}")
        logger.info(f"  设备: {self.device}")
#
    def setup_geometry(self, force_regen=False):
        """
        设置几何生成
        Args:
            force_regen: 是否强制重新生成几何体（即使配置中 generate_new=True 且目录已存在）
        """
        logger.info("设置几何生成...")
        geometry_config = self.config.get('geometry', {})
        generate_new = geometry_config.get('generate_new', True) and force_regen

        if generate_new:
            # 强制重新生成：删除旧目录并重新创建
            import shutil
            if self.data_dir.exists():
                shutil.rmtree(self.data_dir)
            self.data_dir.mkdir(parents=True, exist_ok=True)

            n_geometries = geometry_config.get('n_geometries', 1)
            logger.info(f"生成 {n_geometries} 个几何体...")
            geometries = self.geometry_generator.generate_all_geometries(n_geometries)
            for geom in geometries:
                self.geometry_generator.save_geometry(geom, self.data_dir)
        else:
            # 使用现有几何体（可能来自之前的训练）
            logger.info("使用现有几何体数据")
        return self.geometry_generator
#
    def setup_data(self):
        logger.info("设置数据管道...")
        data_config = self.config.get('data', {})

        self.dataset = PINNDataset(
            data_dir=self.data_dir,
            normalize=data_config.get('normalize', True)
        )

        # 加载几何体
        geometry_names = data_config.get('geometry_names', None)
        if geometry_names and len(geometry_names) > 0:
            logger.info(f"将只加载指定的几何体: {geometry_names}")
            for geom_name in geometry_names:
                geom_path = self.data_dir / geom_name
                if not geom_path.exists():
                    logger.warning(f"几何体目录 {geom_path} 不存在，跳过")
                    continue
                geom_data = self.dataset.load_geometry(geom_path)
                if geom_data:
                    self.dataset.geometries.append(geom_data)
                    logger.info(f"加载几何体: {geom_data['name']} - {len(geom_data['points'])} 点")
        else:
            max_geometries = data_config.get('max_geometries')
            self.dataset.load_all_geometries(self.data_dir, max_geometries)

        # 读取入口速度和入口压力配置
        inlet_velocities = data_config.get('inlet_velocities', {})
        default_inlet_velocity = data_config.get('default_inlet_velocity', 0.12)

        inlet_pressures = data_config.get('inlet_pressures', {})
        default_inlet_pressure = data_config.get('default_inlet_pressure', 4000.0)

        # 调用 prepare_training_data，传入入口速度和压力信息
        split_data = self.dataset.prepare_training_data(
            split_ratio=data_config.get('train_split_ratio', 0.8),
            shuffle=True,
            inlet_velocities=inlet_velocities,
            default_inlet_velocity=default_inlet_velocity,
            inlet_pressures=inlet_pressures,
            default_inlet_pressure=default_inlet_pressure
        )

        # 其余代码不变...
        train_data = split_data['train']
        val_data = split_data['val']
        boundary_train = split_data['boundary_train']
        boundary_val = split_data['boundary_val']
        data_stats = split_data['stats']

        batch_size = data_config.get('batch_size', 1000)

        def _prepare_data_dict(data):
            data_dict = {
                self.key_names['coordinates']: data['points'],
                self.key_names['geometry_params']: data['lambda'],
                self.key_names['tsc_features']: data['tsc'],
                'points': data['points'],
                'lambda': data['lambda'],
                'tsc': data['tsc'],
            }
            if 'features' in data:
                data_dict['features'] = data['features']
            if 'geometry_id' in data:
                data_dict['geometry_id'] = data['geometry_id']
            return data_dict

        train_loader = PINNDataLoader(
            data=_prepare_data_dict(train_data),
            boundary_conditions=boundary_train,
            batch_size=batch_size,
            device=self.device,
            shuffle=True
        )
        val_loader = PINNDataLoader(
            data=_prepare_data_dict(val_data),
            boundary_conditions=boundary_val,
            batch_size=batch_size,
            device=self.device,
            shuffle=False
        )

        logger.info(f"数据设置完成: 训练集 {len(train_loader)} 批次, 验证集 {len(val_loader)} 批次")
        return train_loader, val_loader, data_stats
#
    def setup_data_old(self):
        logger.info("设置数据管道...")
        data_config = self.config.get('data', {})

        self.dataset = PINNDataset(
            data_dir=self.data_dir,
            normalize=data_config.get('normalize', True)
        )

        # 加载几何体
        geometry_names = data_config.get('geometry_names', None)
        if geometry_names and len(geometry_names) > 0:
            logger.info(f"将只加载指定的几何体: {geometry_names}")
            for geom_name in geometry_names:
                geom_path = self.data_dir / geom_name
                if not geom_path.exists():
                    logger.warning(f"几何体目录 {geom_path} 不存在，跳过")
                    continue
                geom_data = self.dataset.load_geometry(geom_path)
                if geom_data:
                    self.dataset.geometries.append(geom_data)
                    logger.info(f"加载几何体: {geom_data['name']} - {len(geom_data['points'])} 点")
        else:
            max_geometries = data_config.get('max_geometries')
            self.dataset.load_all_geometries(self.data_dir, max_geometries)

        # 读取入口速度配置
        inlet_velocities = data_config.get('inlet_velocities', {})
        default_inlet_velocity = data_config.get('default_inlet_velocity', 0.12)

        # 调用 prepare_training_data，传入入口速度信息
        split_data = self.dataset.prepare_training_data(
            split_ratio=data_config.get('train_split_ratio', 0.8),
            shuffle=True,
            inlet_velocities=inlet_velocities,
            default_inlet_velocity=default_inlet_velocity
        )

        train_data = split_data['train']
        val_data = split_data['val']
        boundary_train = split_data['boundary_train']
        boundary_val = split_data['boundary_val']
        data_stats = split_data['stats']

        batch_size = data_config.get('batch_size', 1000)

        def _prepare_data_dict(data):
            data_dict = {
                self.key_names['coordinates']: data['points'],
                self.key_names['geometry_params']: data['lambda'],
                self.key_names['tsc_features']: data['tsc'],
                'points': data['points'],
                'lambda': data['lambda'],
                'tsc': data['tsc'],
            }
            if 'features' in data:
                data_dict['features'] = data['features']
            if 'geometry_id' in data:
                data_dict['geometry_id'] = data['geometry_id']
            return data_dict

        train_loader = PINNDataLoader(
            data=_prepare_data_dict(train_data),
            boundary_conditions=boundary_train,
            batch_size=batch_size,
            device=self.device,
            shuffle=True
        )
        val_loader = PINNDataLoader(
            data=_prepare_data_dict(val_data),
            boundary_conditions=boundary_val,
            batch_size=batch_size,
            device=self.device,
            shuffle=False
        )

        logger.info(f"数据设置完成: 训练集 {len(train_loader)} 批次, 验证集 {len(val_loader)} 批次")
        return train_loader, val_loader, data_stats
#
    def setup_model(self, data_stats: Dict):
        logger.info("设置模型...")
        model_config = self.config.get('model', {})

        # 从数据统计中提取坐标标准差
        if data_stats and 'std' in data_stats:
            coord_std = data_stats['std'][:3]  # 前3维是 x, y, z 的标准差
            coord_std_tensor = torch.FloatTensor(coord_std).to(self.device)
            logger.info(f"坐标标准差: {coord_std_tensor}")
        else:
            coord_std_tensor = None
            logger.warning("无法获取坐标标准差，将使用默认值 1.0")

        model_type = model_config.get('type', 'standard')
        if model_type == 'wide':
            self.model = MultiCaseWidePINN(
                hidden_dim=2048,
                num_layers=6,
                use_hard_boundary=model_config.get('use_hard_boundary', True),
                hard_boundary_power=model_config.get('hard_boundary_power', 8),
                coord_std=coord_std_tensor  # 传递坐标标准差
            )
        else:
            self.model = MultiCasePINN(
                hidden_dim=model_config.get('hidden_dim', 128),
                num_layers=model_config.get('num_layers', 3),
                use_hard_boundary=model_config.get('use_hard_boundary', True),
                hard_boundary_power=model_config.get('hard_boundary_power', 8),
                coord_std=coord_std_tensor  # 传递坐标标准差
            )

        if data_stats and 'mean' in data_stats:
            # 设置归一化参数（示例）
            input_mean = torch.FloatTensor(data_stats['mean']).to(self.device)
            input_std = torch.FloatTensor(data_stats['std']).to(self.device)
            loss_config = self.config.get('loss', {})
            U_char = loss_config.get('U_char', 0.5)
            P_char = loss_config.get('P_char', 4000.0)
            output_mean = torch.zeros(4, device=self.device)
            output_std = torch.ones(4, device=self.device)
            output_std[0] = U_char
            output_std[1] = U_char * 0.1
            output_std[2] = U_char * 0.1
            output_std[3] = P_char
            self.model.set_normalization(input_mean, input_std, output_mean, output_std)
#
            # 将坐标标准差传递给损失计算器
            if hasattr(self, 'loss_calculator') and self.loss_calculator is not None:
                if coord_std_tensor is not None:
                    self.loss_calculator.set_coord_std(coord_std_tensor)
                    logger.info(f"✅ 已将坐标标准差传递给损失计算器")
                else:
                    self.loss_calculator.set_coord_std(torch.ones(3, device=self.device))
                    logger.info(f"使用默认坐标标准差 1.0")

            logger.info(f"模型设置完成: {model_type}, 参数数量: {sum(p.numel() for p in self.model.parameters()):,}")
            return self.model

        #     # 将坐标标准差传递给 WSS 计算器（使用张量）
        #     if coord_std_tensor is not None:
        #         self.model.wss_calculator.coord_std = coord_std_tensor
        #
        # logger.info(f"模型设置完成: {model_type}, 参数数量: {sum(p.numel() for p in self.model.parameters()):,}")
        # return self.model
#

    def setup_loss(self):
        """设置损失函数"""
        logger.info("设置损失函数...")
        self.loss_calculator = PINNLoss()
        if hasattr(self.loss_calculator, 'set_key_names'):
            self.loss_calculator.set_key_names(self.key_names)
        elif hasattr(self.loss_calculator, 'key_names'):
            self.loss_calculator.key_names = self.key_names
        logger.info(f"损失函数设置完成")
        return self.loss_calculator
#
    def setup_trainer(self, train_loader, val_loader):
        logger.info("设置训练器...")
        trainer_config = self.config.get('trainer', {})
        output_dir = trainer_config.get('output_dir', str(self.output_dir / "training"))

        # 从 dataset.geometries 中提取几何体名称列表，并去除可能的前缀 "geometry_"
        geometry_names = [geom['name'].replace('geometry_', '') for geom in getattr(self.dataset, 'geometries', [])]
        logger.info(f"训练器将处理的几何体: {geometry_names}")

        self.trainer = PINNTrainer(
            model=self.model,
            loss_calculator=self.loss_calculator,
            train_loader=train_loader,
            val_loader=val_loader,
            boundary_conditions={},
            output_dir=output_dir,
            device=self.device,
            key_names=self.key_names,
            config=self.config,
            geometry_names=geometry_names,  # 传递干净的名称
        )
        logger.info(f"训练器设置完成")
        return self.trainer
#
    def run_training(self, total_epochs=None, batch_size=None, resume_from=None):
        logger.info("=" * 60)
        logger.info("开始训练流程")
        logger.info("=" * 60)

        # 仅在非续训模式下强制重新生成几何体
        force_regen = (resume_from is None)
        self.setup_geometry(force_regen=force_regen)

        train_loader, val_loader, data_stats = self.setup_data()
        self.setup_loss()
        self.setup_model(data_stats)

        # ========== 设置坐标标准差到损失计算器（增强版） ==========
        if data_stats is not None:
            logger.info(f"data_stats 包含的键: {list(data_stats.keys())}")
            if 'std' in data_stats:
                std_arr = data_stats['std']
                logger.info(f"std 形状: {std_arr.shape}, 前5个值: {std_arr[:5]}")
                if len(std_arr) >= 3:
                    coord_std = std_arr[:3]  # 前3个为 x,y,z 标准差
                    self.loss_calculator.coord_std = torch.FloatTensor(coord_std).to(self.device)
                    logger.info(f"✅ 损失计算器坐标标准差已设置: {self.loss_calculator.coord_std}")
                else:
                    logger.warning(f"坐标标准差维度不足 (需≥3, 实际 {len(std_arr)})，使用默认值1.0")
                    self.loss_calculator.coord_std = torch.ones(3, device=self.device)
            else:
                logger.warning("data_stats 中缺少 'std' 键，使用默认坐标标准差1.0")
                self.loss_calculator.coord_std = torch.ones(3, device=self.device)
        else:
            logger.warning("data_stats 为空，使用默认坐标标准差1.0")
            self.loss_calculator.coord_std = torch.ones(3, device=self.device)
        # ======================================================
#

        self.setup_trainer(train_loader, val_loader)

        trainer_config = self.config.get('trainer', {})
        num_epochs = total_epochs or trainer_config.get('num_epochs', 1000)
        batch_epochs = batch_size or trainer_config.get('batch_epochs', 500)

        epochs_remaining = num_epochs
        current_epoch = 0
        if resume_from:
            self.trainer.load_checkpoint(resume_from)
            current_epoch = self.trainer.current_epoch
            epochs_remaining = num_epochs - current_epoch
            logger.info(f"从检查点恢复，当前 epoch: {current_epoch}, 剩余: {epochs_remaining}")

        while epochs_remaining > 0:
            batch = min(batch_epochs, epochs_remaining)
            logger.info(f"\n开始第 {current_epoch + 1} 到 {current_epoch + batch} epoch 训练")
            self.trainer.train(
                num_epochs=batch,
                validation_freq=trainer_config.get('validation_freq', 5),
                checkpoint_freq=trainer_config.get('checkpoint_freq', 10),
                early_stopping_patience=trainer_config.get('early_stopping_patience', 500)
            )
            current_epoch = self.trainer.current_epoch
            epochs_remaining = num_epochs - current_epoch
            self.trainer.save_checkpoint(f'batch_complete_epoch_{current_epoch}.pth')
            if epochs_remaining > 0:
                logger.info(f"已完成 {current_epoch}/{num_epochs} epoch，继续下一批训练")

        logger.info("训练流程完成")
        return self.trainer
#
    def run_inference(self, geometry_params: Dict = None):
        """运行推理流程 - 确保与训练数据源一致"""
        logger.info("=" * 60)
        logger.info("开始推理流程")
        logger.info("=" * 60)

        if self.model is None:
            # 尝试加载模型
            model_path = self.models_dir / "best_model.pth"
            if model_path.exists():
                self.load_model(str(model_path))
            else:
                raise ValueError("没有可用的模型，请先训练或指定模型路径")

        # 如果没有提供几何参数，使用默认值
        if geometry_params is None:
            geometry_params = {
                'S1': 5.0,
                'S3': 4.0,
                'S4': 1.0,
                'A': 0.5
            }

        # 根据参数构造几何体名称
        geom_name = f"vessel_S1{geometry_params['S1']:.1f}_S3{geometry_params['S3']:.1f}_A{geometry_params['A']:.3f}"
        geom_path = self.data_dir / geom_name

        # 尝试加载已有几何体
        if geom_path.exists():
            logger.info(f"加载已有几何体: {geom_path}")
            points_data = np.load(geom_path / 'points.npz')
            points = points_data['points']
            tsc_features = points_data['tsc_features']
            with open(geom_path / 'geometry_info.json', 'r') as f:
                info = json.load(f)
            geometry = {
                'name': geom_name,
                'points': points,
                'tsc_features': tsc_features,
                'info': info
            }
            d_wall_min = tsc_features[:, 0].min()
            if d_wall_min > 0.01:  # 缺乏近壁点
                logger.warning(f"几何体 {geom_name} 的 d_wall 最小值 {d_wall_min} 过大，重新生成")
                geometry = None
            else:
                logger.info(f"几何体 {geom_name} 的 d_wall 最小值 = {d_wall_min}，壁面点充足")
        else:
            geometry = None

        # 若不存在或质量不佳，重新生成
        if geometry is None:
            logger.warning(f"几何体 {geom_name} 不存在或质量不佳，将重新生成")
            geometry = self.geometry_generator.create_geometry_from_parameters(
                S1=geometry_params['S1'],
                S3=geometry_params['S3'],
                S4=geometry_params.get('S4', 1.0),
                A=geometry_params['A']
            )
            # 保存新生成的几何体，以便下次直接使用
            self.geometry_generator.save_geometry(geometry, self.data_dir)

        # 记录几何体信息
        logger.info(f"推理几何体: {geometry['name']}")
        logger.info(f"点数: {len(geometry['points'])}")
        logger.info(
            f"d_wall 范围: [{geometry['tsc_features'][:, 0].min():.4f}, {geometry['tsc_features'][:, 0].max():.4f}]")

        # 准备输入数据
        points = torch.FloatTensor(geometry['points']).to(self.device)
        tsc_features = torch.FloatTensor(geometry['tsc_features']).to(self.device)
        lambda_params = torch.FloatTensor([
            geometry_params['S1'],
            geometry_params['S3'],
            geometry_params.get('S4', 1.0),
            geometry_params['A']
        ]).to(self.device)
        lambda_params = lambda_params.unsqueeze(0).repeat(len(points), 1)

        # 构建输入字典
        input_dict = {
            self.key_names['coordinates']: points,
            self.key_names['geometry_params']: lambda_params,
            self.key_names['tsc_features']: tsc_features,
            'points': points,
            'lambda': lambda_params,
            'tsc': tsc_features
        }

        # 推理（启用梯度以计算 WSS）
        self.model.eval()
        with torch.set_grad_enabled(True):
            predictions = self.model.forward_from_dict(
                batch_data=input_dict,
                compute_wss=True
            )

        # 提取结果
        velocity = predictions[self.key_names['velocity']].cpu().numpy()
        pressure = predictions[self.key_names['pressure']].cpu().numpy()
        wss = predictions.get('wss', None)
        if wss is not None:
            wss = wss.cpu().numpy()

        # 从配置读取归一化阈值
        wall_threshold = self.config.get('loss', {}).get('wall_normalized_threshold', 0.001)
        d_wall = geometry['tsc_features'][:, 0]
        wall_mask = d_wall < wall_threshold
        logger.info(f"推理壁面点比例: {wall_mask.mean():.4f} ({wall_mask.sum()}/{len(wall_mask)})")

        # 保存结果
        results = {
            'geometry': geometry,
            'predictions': {
                'velocity': velocity,
                'pressure': pressure,
                'wss': wss,
                'wss_magnitude': np.linalg.norm(wss, axis=1) if wss is not None else None
            },
            'parameters': geometry_params,
            'metadata': {
                'wall_threshold_type': 'normalized',
                'wall_threshold_value': wall_threshold,
                'wall_point_ratio': float(wall_mask.mean())
            }
        }

        # 保存到文件
        import pickle
        result_file = self.results_dir / f"inference_{geometry['name']}.pkl"
        with open(result_file, 'wb') as f:
            pickle.dump(results, f)

        logger.info(f"推理结果保存: {result_file}")

        # 打印统计信息
        print("\n推理结果摘要:")
        print(f"  几何体: {geometry['name']}")
        print(f"  点数: {len(geometry['points'])}")
        print(f"  壁面点比例: {wall_mask.mean():.4f}")
        print(f"  速度范围: {velocity.min():.4f} - {velocity.max():.4f} m/s")
        print(f"  压力范围: {pressure.min():.4f} - {pressure.max():.4f} Pa")
        if wss is not None:
            wss_magnitude = np.linalg.norm(wss, axis=1)
            print(f"  WSS范围: {wss_magnitude.min():.4e} - {wss_magnitude.max():.4e} Pa")
            print(f"  WSS均值: {wss_magnitude.mean():.4e} Pa")

        return results
#
    def load_model(self, model_path: str):
        """加载模型 - 确保所有组件正确初始化"""
        logger.info(f"加载模型: {model_path}")

        # 创建模型（需要与保存时相同的配置）
        model_config = self.config.get('model', {})

        if model_config.get('type') == 'wide':
            self.model = MultiCaseWidePINN(
                hidden_dim=2048,
                num_layers=6,
                use_hard_boundary=model_config.get('use_hard_boundary', True),
                hard_boundary_power=model_config.get('hard_boundary_power', 8)
            )
        else:
            self.model = MultiCasePINN(
                hidden_dim=model_config.get('hidden_dim', 128),
                num_layers=model_config.get('num_layers', 3),
                use_hard_boundary=model_config.get('use_hard_boundary', True),
                hard_boundary_power=model_config.get('hard_boundary_power', 8)
            )

        # 加载状态
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])

        # 设置坐标标准差
        if 'coord_std' in checkpoint:
            coord_std = checkpoint['coord_std'].to(self.device)
            self.model.wss_calculator.coord_std = coord_std
            logger.info(f"坐标标准差已加载: {coord_std}")

            # 如果损失计算器已存在，也更新它
            if hasattr(self, 'loss_calculator') and self.loss_calculator is not None:
                self.loss_calculator.set_coord_std(coord_std)

        # 设置归一化参数
        if 'input_mean' in checkpoint:
            self.model.input_mean = checkpoint['input_mean']
            self.model.input_std = checkpoint['input_std']
            self.model.output_mean = checkpoint['output_mean']
            self.model.output_std = checkpoint['output_std']

        self.model.eval()
        logger.info("模型加载完成")

        return self.model
#
    def save_pipeline(self, pipeline_path: str):

        """保存整个管道状态"""
        pipeline_state = {
            'config': self.config,
            'model_state': self.model.state_dict() if self.model else None,
            'model_config': self.config.get('model', {}),
            'loss_config': self.config.get('loss', {}),
            'key_names': self.key_names,
            'device': self.device
        }

        torch.save(pipeline_state, pipeline_path)
        logger.info(f"管道状态保存: {pipeline_path}")

    def load_pipeline(self, pipeline_path: str):
        """加载管道状态"""
        pipeline_state = torch.load(pipeline_path, map_location=self.device)

        self.config = pipeline_state['config']
        self.device = pipeline_state['device']
        self.key_names = pipeline_state.get('key_names', self.key_names)

        # 重新初始化模型
        model_config = pipeline_state.get('model_config', {})

        if model_config.get('type') == 'wide':
            self.model = MultiCaseWidePINN(
                hidden_dim=2048,
                num_layers=6,
                use_hard_boundary=model_config.get('use_hard_boundary', True)
            )
        else:
            self.model = MultiCasePINN(
                hidden_dim=model_config.get('hidden_dim', 128),
                num_layers=model_config.get('num_layers', 3),
                use_hard_boundary=model_config.get('use_hard_boundary', True)
            )

        # 加载模型状态
        if pipeline_state['model_state']:
            self.model.load_state_dict(pipeline_state['model_state'])

        self.model.eval()
        logger.info(f"管道状态加载: {pipeline_path}")

def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='PINN血管流体动力学求解器')
    parser.add_argument('--config', type=str, default='config_pinn.yaml', help='配置文件路径')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'inference', 'evaluate', 'continue'])
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--total_epochs', type=int, default=None)
    parser.add_argument('--batch_epochs', type=int, default=200)
    parser.add_argument('--geometry_params', type=str, default=None)

    args = parser.parse_args()
    config = load_config(args.config)

    if args.device:
        config['device'] = args.device
    if args.output_dir:
        config['output_dir'] = args.output_dir

    pipeline = PINNPipeline(config)

    if args.mode == 'train':
        pipeline.run_training(total_epochs=args.total_epochs, batch_size=args.batch_epochs)
    elif args.mode == 'continue':
        if not args.checkpoint:
            logger.error("continue 模式需要指定 --checkpoint")
            return
        pipeline.run_training(total_epochs=args.total_epochs, batch_size=args.batch_epochs, resume_from=args.checkpoint)
    elif args.mode == 'inference':
        if args.model_path:
            pipeline.load_model(args.model_path)
        geometry_params = None
        if args.geometry_params:
            import json, ast
            try:
                geometry_params = json.loads(args.geometry_params)
            except:
                geometry_params = ast.literal_eval(args.geometry_params)
        pipeline.run_inference(geometry_params)
    elif args.mode == 'evaluate':
        from pinn_evaluator import PINNEvaluator
        evaluator = PINNEvaluator(config, config_path=args.config)
        evaluator.run_evaluation()


if __name__ == "__main__":
    main()