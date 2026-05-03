"""
数据加载模块
负责加载CSV格式的近红外光谱数据，并进行数据集划分
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

def load_nir_data(file_path, target_column='total_sugar'):
    """
    加载近红外光谱数据
    
    参数:
        file_path: CSV文件路径
        target_column: 目标列名（需要预测的成分，如'total_sugar'或'nicotine'）
    
    返回:
        X: 光谱特征矩阵 (n_samples, n_wavelengths)
        y: 目标值向量 (n_samples,)
        wavelengths: 波长数组
    """
    # 读取CSV文件
    df = pd.read_csv(file_path)
    
    # 识别波长列（以'wavelength_'开头）
    wavelength_columns = [col for col in df.columns if col.startswith('wavelength_')]
    
    # 提取波长数值
    wavelengths = np.array([int(col.split('_')[1]) for col in wavelength_columns])
    
    # 提取特征和目标
    X = df[wavelength_columns].values
    y = df[target_column].values
    
    print(f"数据加载成功！")
    print(f"特征矩阵形状: {X.shape}")
    print(f"目标向量形状: {y.shape}")
    print(f"波长范围: {wavelengths.min()} - {wavelengths.max()} nm")
    print(f"目标成分: {target_column}")
    print(f"目标值范围: {y.min():.2f} - {y.max():.2f}")
    
    return X, y, wavelengths

def split_dataset(X, y, test_size=0.2, val_size=0.2, random_state=42, stratify=None):
    """
    划分数据集为训练集、验证集和测试集（三层划分）
    
    划分策略：
    1. 先划分出测试集
    2. 再从剩余数据中划分出验证集
    3. 这样可以确保测试集在整个过程中不被用于任何训练或验证决策
    
    参数:
        X: 特征矩阵
        y: 目标值
        test_size: 测试集比例（相对于全部数据）
        val_size: 验证集比例（相对于训练+验证的数据）
        random_state: 随机种子
        stratify: 是否分层抽样（可选）
    
    返回:
        X_train, X_val, X_test, y_train, y_val, y_test: 划分后的数据集
    """
    # 第一步：划分测试集（测试集完全独立，不参与任何训练或验证决策）
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )
    
    # 第二步：从训练+验证数据中划分出验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_size,
        random_state=random_state,
        stratify=stratify
    )
    
    print(f"\n数据集三层划分完成！（训练集/验证集/测试集）")
    print(f"  训练集样本数: {X_train.shape[0]}")
    print(f"  验证集样本数: {X_val.shape[0]}")
    print(f"  测试集样本数: {X_test.shape[0]}")
    print(f"  特征维度: {X_train.shape[1]}")
    print(f"\n  注意：验证集用于早停和学习率调度，测试集仅用于最终评估！")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def standardize_data(X_train, X_test):
    """
    标准化数据（基于训练集的均值和标准差）
    
    参数:
        X_train: 训练集特征
        X_test: 测试集特征
    
    返回:
        X_train_scaled: 标准化后的训练集
        X_test_scaled: 标准化后的测试集
        scaler: 标准化器（可用于新数据的转换）
    """
    scaler = StandardScaler()
    
    # 拟合训练集并转换
    X_train_scaled = scaler.fit_transform(X_train)
    
    # 使用训练集的scaler转换测试集
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\n数据标准化完成！")
    print(f"训练集均值: {X_train_scaled.mean():.6f} (应为~0)")
    print(f"训练集标准差: {X_train_scaled.std():.6f} (应为~1)")
    
    return X_train_scaled, X_test_scaled, scaler

def plot_data_distribution(y_train, y_test, target_name, save_path=None):
    """
    绘制训练集和测试集的目标值分布
    
    参数:
        y_train: 训练集目标值
        y_test: 测试集目标值
        target_name: 目标名称
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 直方图
    axes[0].hist(y_train, bins=20, alpha=0.7, label='训练集', color='blue', edgecolor='black')
    axes[0].hist(y_test, bins=20, alpha=0.7, label='测试集', color='orange', edgecolor='black')
    axes[0].set_xlabel(f'{target_name} (%)', fontsize=12)
    axes[0].set_ylabel('样本数', fontsize=12)
    axes[0].set_title('目标值分布直方图', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # 箱线图
    box_data = [y_train, y_test]
    box_labels = ['训练集', '测试集']
    axes[1].boxplot(box_data, labels=box_labels, patch_artist=True,
                    boxprops=dict(facecolor='lightblue', color='black'),
                    medianprops=dict(color='red', linewidth=2))
    axes[1].set_ylabel(f'{target_name} (%)', fontsize=12)
    axes[1].set_title('目标值分布箱线图', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"数据分布图已保存到: {save_path}")
        # 保存后同时显示图片
        plt.show()
    else:
        plt.show()

def main():
    """
    测试函数
    """
    # 示例用法
    data_path = os.path.join('..', 'data', 'tobacco_nir_data.csv')
    
    if os.path.exists(data_path):
        # 加载数据
        X, y, wavelengths = load_nir_data(data_path, target_column='total_sugar')
        
        # 划分数据集
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        
        # 标准化
        X_train_scaled, X_test_scaled, scaler = standardize_data(X_train, X_test)
        
        # 绘制分布
        plot_path = os.path.join('..', 'results', 'data_distribution.png')
        plot_data_distribution(y_train, y_test, '总糖', save_path=plot_path)
    else:
        print(f"数据文件不存在: {data_path}")
        print("请先运行data_generator.py生成数据")

if __name__ == "__main__":
    main()
