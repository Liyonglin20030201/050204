"""
数据预处理模块
包含近红外光谱常用的预处理方法：
- Savitzky-Golay 平滑
- 一阶/二阶导数
- 标准化/归一化
"""

import numpy as np
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
import os

def savgol_smoothing(X, window_length=11, polyorder=2, derivative=0):
    """
    Savitzky-Golay 平滑和求导
    
    参数:
        X: 光谱数据矩阵 (n_samples, n_wavelengths)
        window_length: 窗口长度（必须为奇数）
        polyorder: 多项式阶数
        derivative: 导数阶数（0表示仅平滑，1表示一阶导数，2表示二阶导数）
    
    返回:
        X_processed: 预处理后的数据
    """
    # 确保window_length为奇数
    if window_length % 2 == 0:
        window_length += 1
        print(f"警告: window_length必须为奇数，已调整为{window_length}")
    
    # 对每个样本应用Savitzky-Golay滤波
    X_processed = np.zeros_like(X)
    for i in range(X.shape[0]):
        X_processed[i, :] = savgol_filter(
            X[i, :], 
            window_length=window_length, 
            polyorder=polyorder,
            deriv=derivative
        )
    
    if derivative == 0:
        print(f"Savitzky-Golay平滑完成 (窗口大小: {window_length}, 多项式阶数: {polyorder})")
    else:
        print(f"Savitzky-Golay求导完成 (导数阶数: {derivative}, 窗口大小: {window_length}, 多项式阶数: {polyorder})")
    
    return X_processed

def first_derivative(X, window_length=11, polyorder=2):
    """
    一阶导数（使用Savitzky-Golay方法）
    
    参数:
        X: 光谱数据矩阵
        window_length: 窗口长度
        polyorder: 多项式阶数
    
    返回:
        一阶导数数据
    """
    return savgol_smoothing(X, window_length, polyorder, derivative=1)

def second_derivative(X, window_length=11, polyorder=2):
    """
    二阶导数（使用Savitzky-Golay方法）
    
    参数:
        X: 光谱数据矩阵
        window_length: 窗口长度
        polyorder: 多项式阶数
    
    返回:
        二阶导数数据
    """
    return savgol_smoothing(X, window_length, polyorder, derivative=2)

def normalize_minmax(X, feature_range=(0, 1)):
    """
    最小-最大归一化
    
    参数:
        X: 光谱数据矩阵
        feature_range: 归一化范围，默认(0, 1)
    
    返回:
        X_normalized: 归一化后的数据
        min_vals: 最小值（用于反归一化）
        max_vals: 最大值（用于反归一化）
    """
    min_vals = X.min(axis=0)
    max_vals = X.max(axis=0)
    
    # 避免除以零
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1.0
    
    X_normalized = (X - min_vals) / range_vals
    
    # 缩放到指定范围
    if feature_range != (0, 1):
        min_range, max_range = feature_range
        X_normalized = X_normalized * (max_range - min_range) + min_range
    
    print(f"最小-最大归一化完成 (范围: {feature_range})")
    
    return X_normalized, min_vals, max_vals

def standardize(X):
    """
    标准化（均值为0，标准差为1）
    
    参数:
        X: 光谱数据矩阵
    
    返回:
        X_standardized: 标准化后的数据
        mean_vals: 均值
        std_vals: 标准差
    """
    mean_vals = X.mean(axis=0)
    std_vals = X.std(axis=0)
    
    # 避免除以零
    std_vals[std_vals == 0] = 1.0
    
    X_standardized = (X - mean_vals) / std_vals
    
    print(f"标准化完成 (均值: 0, 标准差: 1)")
    
    return X_standardized, mean_vals, std_vals

def msc_correction(X, reference=None):
    """
    多元散射校正 (Multiplicative Scatter Correction, MSC)
    
    参数:
        X: 光谱数据矩阵
        reference: 参考光谱，默认为所有样本的平均光谱
    
    返回:
        X_msc: MSC校正后的数据
    """
    if reference is None:
        reference = X.mean(axis=0)
    
    X_msc = np.zeros_like(X)
    
    for i in range(X.shape[0]):
        # 线性回归: spectrum = a + b * reference
        # 使用最小二乘法求解
        A = np.vstack([reference, np.ones(len(reference))]).T
        b, a = np.linalg.lstsq(A, X[i, :], rcond=None)[0]
        
        # 校正: spectrum_corrected = (spectrum - a) / b
        X_msc[i, :] = (X[i, :] - a) / b
    
    print(f"多元散射校正 (MSC) 完成")
    
    return X_msc

def snv_transform(X):
    """
    标准正态变量变换 (Standard Normal Variate, SNV)
    
    参数:
        X: 光谱数据矩阵
    
    返回:
        X_snv: SNV变换后的数据
    """
    # 对每个样本单独处理
    mean_vals = X.mean(axis=1, keepdims=True)
    std_vals = X.std(axis=1, keepdims=True)
    
    # 避免除以零
    std_vals[std_vals == 0] = 1.0
    
    X_snv = (X - mean_vals) / std_vals
    
    print(f"标准正态变量变换 (SNV) 完成")
    
    return X_snv

def plot_preprocessing_comparison(X_original, X_processed, wavelengths, sample_idx=0, 
                                   title_original='原始光谱', title_processed='预处理后光谱',
                                   save_path=None):
    """
    绘制预处理前后的光谱对比图
    
    参数:
        X_original: 原始数据
        X_processed: 预处理后数据
        wavelengths: 波长数组
        sample_idx: 样本索引
        title_original: 原始图标题
        title_processed: 预处理后图标题
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # 原始光谱
    axes[0].plot(wavelengths, X_original[sample_idx, :], 'b-', linewidth=1.5)
    axes[0].set_xlabel('波长 (nm)', fontsize=12)
    axes[0].set_ylabel('吸光度', fontsize=12)
    axes[0].set_title(title_original, fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    # 预处理后光谱
    axes[1].plot(wavelengths, X_processed[sample_idx, :], 'r-', linewidth=1.5)
    axes[1].set_xlabel('波长 (nm)', fontsize=12)
    axes[1].set_ylabel('变换后值', fontsize=12)
    axes[1].set_title(title_processed, fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"预处理对比图已保存到: {save_path}")
        # 保存后同时显示图片
        plt.show()
    else:
        plt.show()

def apply_preprocessing_pipeline(X, pipeline_config):
    """
    应用预处理流水线
    
    参数:
        X: 原始数据
        pipeline_config: 预处理配置字典，例如：
            {
                'savgol': {'window_length': 11, 'polyorder': 2, 'derivative': 0},
                'snv': True,
                'standardize': True
            }
    
    返回:
        X_processed: 预处理后的数据
    """
    X_processed = X.copy()
    
    print("\n开始应用预处理流水线...")
    
    # 按顺序应用预处理
    if 'savgol' in pipeline_config:
        config = pipeline_config['savgol']
        X_processed = savgol_smoothing(
            X_processed, 
            window_length=config.get('window_length', 11),
            polyorder=config.get('polyorder', 2),
            derivative=config.get('derivative', 0)
        )
    
    if 'snv' in pipeline_config and pipeline_config['snv']:
        X_processed = snv_transform(X_processed)
    
    if 'msc' in pipeline_config and pipeline_config['msc']:
        X_processed = msc_correction(X_processed)
    
    if 'normalize' in pipeline_config and pipeline_config['normalize']:
        feature_range = pipeline_config.get('normalize_range', (0, 1))
        X_processed, _, _ = normalize_minmax(X_processed, feature_range)
    
    if 'standardize' in pipeline_config and pipeline_config['standardize']:
        X_processed, _, _ = standardize(X_processed)
    
    print("预处理流水线应用完成！")
    
    return X_processed

def main():
    """
    测试函数
    """
    print("预处理模块测试")
    
    # 创建模拟数据
    np.random.seed(42)
    n_samples = 10
    n_wavelengths = 200
    wavelengths = np.linspace(400, 2500, n_wavelengths)
    
    # 生成带噪声的光谱
    X = np.zeros((n_samples, n_wavelengths))
    for i in range(n_samples):
        # 基础信号
        base = 0.5 + 0.1 * np.sin(wavelengths / 200)
        # 噪声
        noise = np.random.normal(0, 0.05, n_wavelengths)
        X[i, :] = base + noise
    
    # 测试各种预处理方法
    print("\n1. 原始数据形状:", X.shape)
    
    # Savitzky-Golay平滑
    X_smooth = savgol_smoothing(X, window_length=11, polyorder=2)
    
    # 一阶导数
    X_deriv1 = first_derivative(X, window_length=11, polyorder=2)
    
    # SNV变换
    X_snv = snv_transform(X)
    
    # 标准化
    X_standardized, _, _ = standardize(X)
    
    print("\n预处理测试完成！")

if __name__ == "__main__":
    main()
