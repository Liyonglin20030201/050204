"""
烟草近红外光谱数据生成器
生成模拟的烟草近红外光谱数据，用于深度学习模型训练和测试
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def generate_tobacco_nir_data(
    n_samples=300,
    n_wavelengths=200,
    wavelength_start=400,
    wavelength_end=2500,
    random_seed=42
):
    """
    生成模拟的烟草近红外光谱数据
    
    参数:
        n_samples: 样本数量
        n_wavelengths: 波长数量（特征数量）
        wavelength_start: 起始波长 (nm)
        wavelength_end: 结束波长 (nm)
        random_seed: 随机种子，用于结果可复现
    
    返回:
        df: 包含光谱数据和目标成分的DataFrame
    """
    # 设置随机种子
    np.random.seed(random_seed)
    
    # 生成波长轴
    wavelengths = np.linspace(wavelength_start, wavelength_end, n_wavelengths)
    
    # 生成基础光谱模式（模拟不同化学成分的吸收峰）
    # 烟草中常见成分的特征吸收峰位置（模拟值）
    peak_positions = {
        'sugar': [900, 1400, 1900, 2100],  # 糖类
        'nicotine': [1100, 1500, 1700, 2000],  # 尼古丁
        'water': [1450, 1940]  # 水分
    }
    
    # 生成每个样本的光谱
    X = np.zeros((n_samples, n_wavelengths))
    
    # 生成目标成分值（总糖和尼古丁）
    # 总糖: 10-35% (烟草中常见范围)
    # 尼古丁: 0.5-3.5% (烟草中常见范围)
    total_sugar = np.random.uniform(10, 35, n_samples)
    nicotine = np.random.uniform(0.5, 3.5, n_samples)
    
    # 为每个样本生成光谱
    for i in range(n_samples):
        # 基础基线
        baseline = 0.5 + 0.05 * np.random.randn()
        
        # 生成平滑的光谱曲线
        spectrum = baseline * np.ones(n_wavelengths)
        
        # 添加糖类相关的吸收峰
        for peak in peak_positions['sugar']:
            # 找到最接近的波长索引
            idx = np.argmin(np.abs(wavelengths - peak))
            # 高斯峰，强度与总糖含量相关
            gaussian = np.exp(-(wavelengths - peak)**2 / (2 * 50**2))
            spectrum -= total_sugar[i] * 0.005 * gaussian
        
        # 添加尼古丁相关的吸收峰
        for peak in peak_positions['nicotine']:
            idx = np.argmin(np.abs(wavelengths - peak))
            gaussian = np.exp(-(wavelengths - peak)**2 / (2 * 40**2))
            spectrum -= nicotine[i] * 0.01 * gaussian
        
        # 添加随机噪声
        noise = np.random.normal(0, 0.02, n_wavelengths)
        spectrum += noise
        
        # 添加基线偏移（模拟仪器漂移）
        baseline_shift = 0.1 * np.random.randn()
        spectrum += baseline_shift
        
        # 确保光谱值在合理范围内
        spectrum = np.clip(spectrum, 0, 1.5)
        
        X[i, :] = spectrum
    
    # 创建列名
    column_names = [f'wavelength_{int(w)}' for w in wavelengths]
    
    # 创建DataFrame
    df = pd.DataFrame(X, columns=column_names)
    
    # 添加目标成分
    df['total_sugar'] = total_sugar
    df['nicotine'] = nicotine
    
    return df, wavelengths

def plot_sample_spectra(df, wavelengths, n_samples=5, save_path=None):
    """
    绘制样本光谱曲线
    
    参数:
        df: 包含光谱数据的DataFrame
        wavelengths: 波长数组
        n_samples: 要绘制的样本数量
        save_path: 保存路径，为None则显示
    """
    plt.figure(figsize=(12, 6))
    
    # 随机选择样本
    sample_indices = np.random.choice(len(df), min(n_samples, len(df)), replace=False)
    
    # 提取波长列名
    wavelength_columns = [col for col in df.columns if col.startswith('wavelength_')]
    
    for idx in sample_indices:
        spectrum = df.iloc[idx][wavelength_columns].values
        total_sugar = df.iloc[idx]['total_sugar']
        nicotine = df.iloc[idx]['nicotine']
        
        plt.plot(wavelengths, spectrum, 
                 label=f'样本{idx+1} (总糖:{total_sugar:.1f}%, 尼古丁:{nicotine:.2f}%)',
                 linewidth=1.5, alpha=0.8)
    
    plt.xlabel('波长 (nm)', fontsize=12)
    plt.ylabel('吸光度', fontsize=12)
    plt.title('烟草近红外光谱样本示例', fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"光谱图已保存到: {save_path}")
        # 保存后同时显示图片
        plt.show()
    else:
        plt.show()

def main():
    """
    主函数：生成数据并保存
    """
    print("开始生成烟草近红外光谱数据...")
    
    # 生成数据
    df, wavelengths = generate_tobacco_nir_data(
        n_samples=300,
        n_wavelengths=200,
        wavelength_start=400,
        wavelength_end=2500,
        random_seed=42
    )
    
    # 打印数据信息
    print(f"\n数据生成完成！")
    print(f"样本数量: {len(df)}")
    print(f"特征数量（波长）: {len([col for col in df.columns if col.startswith('wavelength_')])}")
    print(f"目标成分: {[col for col in df.columns if not col.startswith('wavelength_')]}")
    print(f"\n数据形状: {df.shape}")
    print(f"\n前5行数据:")
    print(df.head())
    
    # 保存数据到CSV
    data_path = os.path.join('data', 'tobacco_nir_data.csv')
    df.to_csv(data_path, index=False)
    print(f"\n数据已保存到: {data_path}")
    
    # 绘制样本光谱
    plot_path = os.path.join('results', 'sample_spectra.png')
    plot_sample_spectra(df, wavelengths, n_samples=5, save_path=plot_path)
    
    print("\n数据生成和可视化完成！")

if __name__ == "__main__":
    main()
