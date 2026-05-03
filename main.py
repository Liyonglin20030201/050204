"""
烟草近红外光谱深度学习分析项目 - 主程序
============================================

功能概述：
1. 数据生成与加载
2. 原始光谱可视化
3. 数据预处理（平滑、求导、标准化等）
4. 数据集划分
5. 模型搭建（FCNet / CNN1D / HybridNet）
6. 模型训练（含早停、学习率调度）
7. 模型评估（RMSE、R²等指标）
8. 结果可视化

作者：AI Assistant
日期：2026
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体（解决中文显示问题）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 添加模块路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入自定义模块
from data_generator import generate_tobacco_nir_data, plot_sample_spectra
from utils.data_loader import load_nir_data, split_dataset, standardize_data, plot_data_distribution
from utils.preprocessing import (
    savgol_smoothing, first_derivative, second_derivative,
    snv_transform, msc_correction, apply_preprocessing_pipeline,
    plot_preprocessing_comparison
)
from models.models import get_model, FCNet, CNN1D, HybridNet
from utils.train import (
    NIRTrainer, calculate_metrics, print_metrics,
    plot_training_history, plot_predictions_vs_actual, plot_residuals
)


def setup_config():
    """
    设置项目配置参数
    可以在这里修改各种超参数
    
    返回:
        config: 配置字典
    """
    config = {
        # ==================== 数据配置 ====================
        'data': {
            'n_samples': 300,           # 样本数量
            'n_wavelengths': 200,       # 波长数量（特征数）
            'wavelength_start': 400,    # 起始波长 (nm)
            'wavelength_end': 2500,     # 结束波长 (nm)
            'target_column': 'total_sugar',  # 预测目标：'total_sugar' 或 'nicotine'
            'test_size': 0.2,            # 测试集比例（相对于全部数据）
            'val_size': 0.2,             # 验证集比例（相对于训练+验证的数据）
            'random_seed': 42            # 随机种子（保证结果可复现）
        },
        
        # ==================== 预处理配置 ====================
        # 注意：标准化（standardize）已从流水线中分离，将在划分数据集后单独执行
        # 这样可以避免数据泄露：仅用训练集的统计量来标准化测试集
        'preprocessing': {
            # 可以选择多种预处理方法的组合（不包括标准化，标准化在划分后执行）
            # 可选方法：'savgol_smooth', 'savgol_deriv1', 'savgol_deriv2', 'snv', 'msc'
            
            # 方法1：仅平滑（推荐用于原始光谱去噪）
            'pipeline': {
                'savgol': {'window_length': 11, 'polyorder': 2, 'derivative': 0},  # Savitzky-Golay平滑
                'snv': False,        # 标准正态变量变换
                'msc': False         # 多元散射校正
                # 注意：'standardize' 已移除，改为在划分数据集后单独执行
            },
            
            # 是否执行标准化（在划分数据集后，仅用训练集拟合）
            'do_standardize': True,
            
            # 方法2：一阶导数（增强光谱特征，消除基线偏移）
            # 'pipeline': {
            #     'savgol': {'window_length': 11, 'polyorder': 2, 'derivative': 1},  # 一阶导数
            #     'snv': True,
            #     'msc': False
            # },
            # 'do_standardize': True,
            
            # 方法3：二阶导数（进一步增强特征，消除线性趋势）
            # 'pipeline': {
            #     'savgol': {'window_length': 15, 'polyorder': 3, 'derivative': 2},  # 二阶导数
            #     'snv': True,
            #     'msc': False
            # },
            # 'do_standardize': True,
        },
        
        # ==================== 模型配置 ====================
        'model': {
            'type': 'cnn',  # 可选：'fc' (全连接), 'cnn' (一维卷积), 'hybrid' (混合)
            
            # 全连接网络参数
            'fc_params': {
                'hidden_layers': [256, 128, 64],  # 隐藏层神经元数量
                'dropout': 0.2,                     # Dropout比率（防止过拟合）
                'use_batchnorm': True               # 是否使用批归一化
            },
            
            # 一维卷积网络参数
            'cnn_params': {
                'in_channels': 1,                    # 输入通道数（光谱数据为1）
                'out_channels': [32, 64, 128],      # 每层卷积输出通道数
                'kernel_sizes': [7, 5, 3],           # 每层卷积核大小
                'fc_hidden_layers': [256, 128],      # 卷积后的全连接层
                'dropout': 0.2,
                'use_batchnorm': True
            },
            
            # 混合网络参数
            'hybrid_params': {
                'cnn_out_channels': [32, 64],
                'cnn_kernel_sizes': [7, 5],
                'fc_hidden_layers': [256, 128, 64],
                'dropout': 0.2,
                'use_batchnorm': True
            }
        },
        
        # ==================== 训练配置 ====================
        'training': {
            'batch_size': 32,              # 批次大小
            'num_epochs': 200,             # 最大训练轮数
            'learning_rate': 1e-3,         # 初始学习率
            'weight_decay': 1e-5,          # 权重衰减（L2正则化）
            'scheduler_patience': 15,      # 学习率调度器耐心值
            'scheduler_factor': 0.5,       # 学习率衰减因子
            'early_stopping_patience': 30, # 早停耐心值
            'device': None                  # 自动选择设备（None表示自动选择cuda或cpu）
        },
        
        # ==================== 路径配置 ====================
        'paths': {
            'data_dir': 'data',
            'results_dir': 'results',
            'checkpoints_dir': 'checkpoints',
            'model_name': 'nir_best_model'
        }
    }
    
    return config


def create_directories(config):
    """
    创建必要的目录
    
    参数:
        config: 配置字典
    """
    paths = config['paths']
    for path_name, path_value in paths.items():
        os.makedirs(path_value, exist_ok=True)
    print(f"目录创建完成: {list(paths.values())}")


def generate_or_load_data(config):
    """
    生成或加载数据，并绘制原始光谱曲线（无论数据是生成还是加载的）
    
    参数:
        config: 配置字典
    
    返回:
        X: 特征矩阵
        y: 目标值
        wavelengths: 波长数组
        df: 原始DataFrame（用于绘图）
    """
    import pandas as pd
    
    data_config = config['data']
    data_path = os.path.join(config['paths']['data_dir'], 'tobacco_nir_data.csv')
    
    # 如果数据文件不存在，则生成
    if not os.path.exists(data_path):
        print(f"\n{'='*60}")
        print("数据文件不存在，正在生成模拟数据...")
        print(f"{'='*60}")
        
        df, wavelengths = generate_tobacco_nir_data(
            n_samples=data_config['n_samples'],
            n_wavelengths=data_config['n_wavelengths'],
            wavelength_start=data_config['wavelength_start'],
            wavelength_end=data_config['wavelength_end'],
            random_seed=data_config['random_seed']
        )
        
        # 保存数据
        df.to_csv(data_path, index=False)
        print(f"数据已保存到: {data_path}")
    else:
        print(f"\n{'='*60}")
        print(f"加载已存在的数据文件: {data_path}")
        print(f"{'='*60}")
        
        # 从CSV加载DataFrame
        df = pd.read_csv(data_path)
        
        # 提取波长数组
        wavelength_columns = [col for col in df.columns if col.startswith('wavelength_')]
        wavelengths = np.array([int(col.split('_')[1]) for col in wavelength_columns])
    
    # 加载数据（返回X, y, wavelengths）
    X, y, wavelengths = load_nir_data(
        file_path=data_path,
        target_column=data_config['target_column']
    )
    
    # ==================== 关键修改：无论数据是生成还是加载的，都要画原始光谱曲线 ====================
    sample_plot_path = os.path.join(config['paths']['results_dir'], '01_sample_spectra.png')
    print(f"\n绘制原始光谱曲线...")
    plot_sample_spectra(df, wavelengths, n_samples=5, save_path=sample_plot_path)
    # ==================================================================================================
    
    return X, y, wavelengths, df


def apply_preprocessing(X, config, wavelengths=None, plot_comparison=True):
    """
    应用数据预处理
    
    参数:
        X: 原始特征矩阵
        config: 配置字典
        wavelengths: 波长数组（用于绘图）
        plot_comparison: 是否绘制预处理前后对比图
    
    返回:
        X_processed: 预处理后的特征矩阵
    """
    print(f"\n{'='*60}")
    print("应用数据预处理...")
    print(f"{'='*60}")
    
    preprocessing_config = config['preprocessing']
    
    # 保存原始数据用于对比
    X_original = X.copy()
    
    # 应用预处理流水线
    X_processed = apply_preprocessing_pipeline(X, preprocessing_config['pipeline'])
    
    # 绘制预处理前后对比图
    if plot_comparison and wavelengths is not None:
        comparison_path = os.path.join(config['paths']['results_dir'], '02_preprocessing_comparison.png')
        
        # 构建标题
        pipeline_desc = []
        pipeline = preprocessing_config['pipeline']
        if 'savgol' in pipeline:
            deriv = pipeline['savgol'].get('derivative', 0)
            if deriv == 0:
                pipeline_desc.append('SG平滑')
            elif deriv == 1:
                pipeline_desc.append('SG一阶导数')
            elif deriv == 2:
                pipeline_desc.append('SG二阶导数')
        if pipeline.get('snv'):
            pipeline_desc.append('SNV')
        if pipeline.get('msc'):
            pipeline_desc.append('MSC')
        if pipeline.get('standardize'):
            pipeline_desc.append('标准化')
        
        plot_preprocessing_comparison(
            X_original, X_processed, wavelengths,
            sample_idx=0,
            title_original='原始光谱',
            title_processed=f"预处理后 ({' + '.join(pipeline_desc)})",
            save_path=comparison_path
        )
    
    print(f"\n预处理完成！")
    print(f"原始数据形状: {X_original.shape}")
    print(f"预处理后形状: {X_processed.shape}")
    
    return X_processed


def prepare_datasets(X, y, config):
    """
    划分数据集为训练集、验证集和测试集（三层划分）
    
    注意：验证集用于早停和学习率调度，测试集仅用于最终评估
    这样可以避免测试集信息泄露到训练过程中
    
    参数:
        X: 特征矩阵
        y: 目标值
        config: 配置字典
    
    返回:
        X_train, X_val, X_test, y_train, y_val, y_test: 划分后的数据集
    """
    print(f"\n{'='*60}")
    print("划分数据集：训练集/验证集/测试集（三层划分）")
    print(f"{'='*60}")
    
    data_config = config['data']
    
    # 三层划分数据集
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X, y,
        test_size=data_config['test_size'],
        val_size=data_config['val_size'],
        random_state=data_config['random_seed']
    )
    
    # 绘制数据分布图
    dist_plot_path = os.path.join(config['paths']['results_dir'], '03_data_distribution.png')
    target_name = '总糖' if data_config['target_column'] == 'total_sugar' else '尼古丁'
    plot_data_distribution(y_train, y_test, target_name, save_path=dist_plot_path)
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_model(input_size, config):
    """
    构建神经网络模型
    
    参数:
        input_size: 输入特征维度
        config: 配置字典
    
    返回:
        model: 构建好的模型
    """
    print(f"\n{'='*60}")
    print("构建神经网络模型...")
    print(f"{'='*60}")
    
    model_config = config['model']
    model_type = model_config['type']
    
    # 根据模型类型选择参数
    if model_type == 'fc':
        model_params = model_config['fc_params']
    elif model_type == 'cnn':
        model_params = model_config['cnn_params']
    elif model_type == 'hybrid':
        model_params = model_config['hybrid_params']
    else:
        raise ValueError(f"未知的模型类型: {model_type}")
    
    # 构建模型
    model = get_model(
        model_type=model_type,
        input_size=input_size,
        output_size=1,  # 回归问题，输出1个值
        **model_params
    )
    
    # 打印模型结构
    print(f"\n模型结构:")
    print(model)
    
    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数量:")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")
    
    return model


def train_model(model, X_train, y_train, X_val, y_val, config):
    """
    训练模型（使用验证集进行早停和学习率调度）
    
    注意：这里使用的是验证集，而不是测试集！
    测试集仅用于最终评估，不参与任何训练决策
    
    参数:
        model: 神经网络模型
        X_train, y_train: 训练集
        X_val, y_val: 验证集（用于早停和学习率调度）
        config: 配置字典
    
    返回:
        trainer: 训练器（包含训练好的模型）
        history: 训练历史
    """
    print(f"\n{'='*60}")
    print("开始模型训练...")
    print(f"{'='*60}")
    print(f"\n  重要说明：使用验证集进行早停和学习率调度")
    print(f"  测试集仅用于最终评估，不参与训练过程！")
    
    training_config = config['training']
    
    # 创建训练器
    trainer = NIRTrainer(
        model=model,
        device=training_config['device'],
        learning_rate=training_config['learning_rate'],
        weight_decay=training_config['weight_decay'],
        scheduler_patience=training_config['scheduler_patience'],
        scheduler_factor=training_config['scheduler_factor'],
        early_stopping_patience=training_config['early_stopping_patience']
    )
    
    # 准备数据加载器（使用验证集而非测试集）
    trainer.prepare_data(
        X_train, y_train,
        X_val, y_val,  # 使用验证集进行早停和学习率调度
        batch_size=training_config['batch_size']
    )
    
    # 训练模型
    history = trainer.train(
        num_epochs=training_config['num_epochs'],
        save_dir=config['paths']['checkpoints_dir'],
        model_name=config['paths']['model_name']
    )
    
    # 绘制训练历史
    history_plot_path = os.path.join(config['paths']['results_dir'], '04_training_history.png')
    plot_training_history(history, save_path=history_plot_path)
    
    return trainer, history


def evaluate_model(trainer, X_train, y_train, X_test, y_test, config):
    """
    在训练集和测试集上评估模型
    
    参数:
        trainer: 训练器
        X_train, y_train: 训练集
        X_test, y_test: 测试集
        config: 配置字典
    """
    print(f"\n{'='*60}")
    print("模型评估...")
    print(f"{'='*60}")
    
    # 在训练集上评估
    train_metrics, train_preds = trainer.evaluate(X_train, y_train)
    print_metrics(train_metrics, '训练集')
    
    # 在测试集上评估
    test_metrics, test_preds = trainer.evaluate(X_test, y_test)
    print_metrics(test_metrics, '测试集')
    
    # 绘制预测vs真实值散点图
    data_config = config['data']
    target_name = '总糖' if data_config['target_column'] == 'total_sugar' else '尼古丁'
    
    # 训练集预测图
    train_plot_path = os.path.join(config['paths']['results_dir'], '05_train_predictions.png')
    plot_predictions_vs_actual(
        y_train, train_preds,
        title=f'训练集: {target_name} 真实值 vs 预测值',
        save_path=train_plot_path
    )
    
    # 测试集预测图
    test_plot_path = os.path.join(config['paths']['results_dir'], '06_test_predictions.png')
    plot_predictions_vs_actual(
        y_test, test_preds,
        title=f'测试集: {target_name} 真实值 vs 预测值',
        save_path=test_plot_path
    )
    
    # 绘制残差分析图
    residual_plot_path = os.path.join(config['paths']['results_dir'], '07_residual_analysis.png')
    plot_residuals(
        y_test, test_preds,
        title=f'测试集残差分析 ({target_name})',
        save_path=residual_plot_path
    )
    
    # 保存评估结果
    results = {
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'config': {
            'model_type': config['model']['type'],
            'target_column': config['data']['target_column'],
            'preprocessing': config['preprocessing']['pipeline']
        }
    }
    
    import json
    results_path = os.path.join(config['paths']['results_dir'], 'evaluation_results.json')
    # 转换numpy类型为Python原生类型
    def convert_numpy(obj):
        if isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return obj
    
    with open(results_path, 'w') as f:
        json.dump(convert_numpy(results), f, indent=2, ensure_ascii=False)
    print(f"\n评估结果已保存到: {results_path}")
    
    return test_metrics


def main():
    """
    主函数：执行完整的分析流程
    """
    print("="*70)
    print("  烟草近红外光谱深度学习分析项目")
    print("  Tobacco NIR Spectroscopy Deep Learning Analysis")
    print("="*70)
    
    # 1. 加载配置
    config = setup_config()
    
    # 2. 创建目录
    create_directories(config)
    
    # 3. 生成/加载数据（同时绘制原始光谱曲线）
    X, y, wavelengths, df = generate_or_load_data(config)
    
    # 4. 应用预处理（不含标准化，标准化在划分后执行以避免数据泄露）
    X_processed = apply_preprocessing(X, config, wavelengths, plot_comparison=True)
    
    # 5. 划分数据集（三层划分：训练集/验证集/测试集）
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_datasets(X_processed, y, config)
    
    # ==================== 关键修改：标准化必须在划分之后做，仅用训练集拟合 ====================
    # 这样可以避免数据泄露：验证集和测试集的标准化不应该使用它们自己的统计信息
    # 正确做法：用训练集的均值和标准差来标准化训练集、验证集和测试集
    if config['preprocessing']['do_standardize']:
        print(f"\n{'='*60}")
        print("执行标准化（仅用训练集拟合，避免数据泄露）...")
        print(f"{'='*60}")
        
        # 注意：standardize_data函数目前只处理训练集和测试集
        # 我们需要扩展它来同时处理验证集，或者手动处理
        from sklearn.preprocessing import StandardScaler
        
        scaler = StandardScaler()
        
        # 仅用训练集拟合
        X_train = scaler.fit_transform(X_train)
        
        # 用训练集的scaler变换验证集和测试集
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        
        print(f"\n数据标准化完成！")
        print(f"  训练集均值: {X_train.mean():.6f} (应为~0)")
        print(f"  训练集标准差: {X_train.std():.6f} (应为~1)")
        print(f"  验证集均值: {X_val.mean():.6f}")
        print(f"  测试集均值: {X_test.mean():.6f}")
        
        # 保存scaler以便后续使用（可选，用于新数据的预测）
        import pickle
        scaler_path = os.path.join(config['paths']['checkpoints_dir'], 'standard_scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"\n标准化器已保存到: {scaler_path}")
    # ==================================================================================================
    
    # 6. 构建模型
    input_size = X_train.shape[1]
    model = build_model(input_size, config)
    
    # 7. 训练模型（使用验证集进行早停和学习率调度）
    trainer, history = train_model(model, X_train, y_train, X_val, y_val, config)
    
    # 8. 评估模型（测试集仅用于最终评估）
    test_metrics = evaluate_model(trainer, X_train, y_train, X_test, y_test, config)
    
    # 9. 总结
    print(f"\n{'='*70}")
    print("  分析完成！总结")
    print(f"{'='*70}")
    print(f"\n配置信息:")
    print(f"  目标成分: {config['data']['target_column']}")
    print(f"  模型类型: {config['model']['type']}")
    print(f"  样本数量: {len(X)}")
    print(f"  特征维度: {X.shape[1]}")
    print(f"\n测试集最终性能:")
    print(f"  RMSE: {test_metrics['RMSE']:.4f}")
    print(f"  R²:   {test_metrics['R2']:.4f}")
    print(f"  MAE:  {test_metrics['MAE']:.4f}")
    print(f"\n结果文件已保存到: {config['paths']['results_dir']}/")
    print(f"模型文件已保存到: {config['paths']['checkpoints_dir']}/")
    print(f"\n{'='*70}")
    
    return test_metrics


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断程序执行。")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n程序执行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
