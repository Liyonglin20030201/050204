"""
模型训练和评估模块
包含训练循环、损失监控、模型保存、评估指标计算等功能
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import json
from datetime import datetime

# 评估指标计算
def calculate_metrics(y_true, y_pred):
    """
    计算回归评估指标
    
    参数:
        y_true: 真实值 (numpy array)
        y_pred: 预测值 (numpy array)
    
    返回:
        metrics: 包含RMSE、R²、MAE等指标的字典
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # 均方根误差 (RMSE)
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    
    # 决定系数 (R²)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    # 平均绝对误差 (MAE)
    mae = np.mean(np.abs(y_true - y_pred))
    
    # 平均绝对百分比误差 (MAPE)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    
    metrics = {
        'RMSE': rmse,
        'R2': r2,
        'MAE': mae,
        'MAPE': mape
    }
    
    return metrics

def print_metrics(metrics, prefix=''):
    """
    打印评估指标
    
    参数:
        metrics: 指标字典
        prefix: 输出前缀
    """
    print(f"\n{prefix}评估指标:")
    print(f"  RMSE: {metrics['RMSE']:.4f}")
    print(f"  R²:   {metrics['R2']:.4f}")
    print(f"  MAE:  {metrics['MAE']:.4f}")
    print(f"  MAPE: {metrics['MAPE']:.4f}%")

# 训练类
class NIRTrainer:
    """
    近红外光谱模型训练器
    封装训练循环、验证、模型保存等功能
    """
    
    def __init__(self, model, device=None, learning_rate=1e-3, weight_decay=1e-5,
                 scheduler_patience=10, scheduler_factor=0.5, early_stopping_patience=20):
        """
        初始化训练器
        
        参数:
            model: 神经网络模型
            device: 计算设备 ('cuda' 或 'cpu')
            learning_rate: 学习率
            weight_decay: 权重衰减 (L2正则化)
            scheduler_patience: 学习率调度器的耐心值
            scheduler_factor: 学习率衰减因子
            early_stopping_patience: 早停耐心值
        """
        # 自动选择设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"使用设备: {self.device}")
        
        self.model = model.to(self.device)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        # 损失函数（回归问题用MSE）
        self.criterion = nn.MSELoss()
        
        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # 学习率调度器（基于验证损失）
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=scheduler_factor,
            patience=scheduler_patience,
            verbose=True
        )
        
        # 早停参数
        self.early_stopping_patience = early_stopping_patience
        self.best_val_loss = float('inf')
        self.early_stopping_counter = 0
        self.best_model_state = None
        
        # 训练历史记录
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': [],
            'learning_rates': []
        }
        
        print(f"\n训练器初始化完成:")
        print(f"  学习率: {learning_rate}")
        print(f"  权重衰减: {weight_decay}")
        print(f"  早停耐心值: {early_stopping_patience}")
    
    def prepare_data(self, X_train, y_train, X_val, y_val, batch_size=32, num_workers=0):
        """
        准备数据加载器
        
        参数:
            X_train: 训练集特征
            y_train: 训练集目标
            X_val: 验证集特征
            y_val: 验证集目标
            batch_size: 批次大小
            num_workers: 数据加载线程数
        """
        # 转换为张量
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)
        
        # 创建数据集
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        
        # 创建数据加载器
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        print(f"\n数据加载器准备完成:")
        print(f"  训练集批次: {len(self.train_loader)}")
        print(f"  验证集批次: {len(self.val_loader)}")
        print(f"  批次大小: {batch_size}")
    
    def train_epoch(self):
        """
        训练一个epoch
        
        返回:
            avg_loss: 平均训练损失
            metrics: 训练集评估指标
        """
        self.model.train()
        train_losses = []
        all_preds = []
        all_targets = []
        
        pbar = tqdm(self.train_loader, desc='训练', leave=False)
        for batch_X, batch_y in pbar:
            # 移动到设备
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(batch_X)
            loss = self.criterion(outputs, batch_y)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            # 记录损失
            train_losses.append(loss.item())
            
            # 记录预测值和真实值
            all_preds.extend(outputs.detach().cpu().numpy())
            all_targets.extend(batch_y.detach().cpu().numpy())
            
            # 更新进度条
            pbar.set_postfix({'损失': f'{loss.item():.4f}'})
        
        # 计算平均损失
        avg_loss = np.mean(train_losses)
        
        # 计算评估指标
        metrics = calculate_metrics(all_targets, all_preds)
        
        return avg_loss, metrics
    
    def validate(self):
        """
        验证模型
        
        返回:
            avg_loss: 平均验证损失
            metrics: 验证集评估指标
        """
        self.model.eval()
        val_losses = []
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch_X, batch_y in self.val_loader:
                # 移动到设备
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                # 前向传播
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                
                # 记录损失
                val_losses.append(loss.item())
                
                # 记录预测值和真实值
                all_preds.extend(outputs.cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())
        
        # 计算平均损失
        avg_loss = np.mean(val_losses)
        
        # 计算评估指标
        metrics = calculate_metrics(all_targets, all_preds)
        
        return avg_loss, metrics
    
    def train(self, num_epochs=100, save_dir='./checkpoints', model_name='best_model'):
        """
        训练模型
        
        参数:
            num_epochs: 最大训练轮数
            save_dir: 模型保存目录
            model_name: 模型名称
        
        返回:
            history: 训练历史记录
        """
        print(f"\n开始训练，共 {num_epochs} 轮...")
        print("-" * 60)
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(1, num_epochs + 1):
            # 训练
            train_loss, train_metrics = self.train_epoch()
            
            # 验证
            val_loss, val_metrics = self.validate()
            
            # 更新学习率调度器
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_metrics'].append(train_metrics)
            self.history['val_metrics'].append(val_metrics)
            self.history['learning_rates'].append(current_lr)
            
            # 打印训练信息
            print(f"\nEpoch [{epoch}/{num_epochs}]")
            print(f"  训练损失: {train_loss:.4f}, RMSE: {train_metrics['RMSE']:.4f}, R²: {train_metrics['R2']:.4f}")
            print(f"  验证损失: {val_loss:.4f}, RMSE: {val_metrics['RMSE']:.4f}, R²: {val_metrics['R2']:.4f}")
            print(f"  学习率: {current_lr:.2e}")
            
            # 早停检查
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.early_stopping_counter = 0
                
                # 保存最佳模型
                self.best_model_state = self.model.state_dict().copy()
                save_path = os.path.join(save_dir, f'{model_name}.pt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_val_loss': self.best_val_loss,
                    'history': self.history
                }, save_path)
                print(f"  最佳模型已保存到: {save_path}")
            else:
                self.early_stopping_counter += 1
                print(f"  早停计数器: {self.early_stopping_counter}/{self.early_stopping_patience}")
                
                if self.early_stopping_counter >= self.early_stopping_patience:
                    print(f"\n早停触发！验证损失在 {self.early_stopping_patience} 轮内没有改善。")
                    # 恢复最佳模型权重
                    if self.best_model_state is not None:
                        self.model.load_state_dict(self.best_model_state)
                    break
        
        # 保存训练历史
        history_path = os.path.join(save_dir, 'training_history.json')
        # 转换numpy类型为Python原生类型
        history_to_save = {}
        for key, value in self.history.items():
            if key in ['train_loss', 'val_loss', 'learning_rates']:
                history_to_save[key] = [float(v) for v in value]
            else:
                history_to_save[key] = [
                    {k: float(v) for k, v in m.items()} 
                    for m in value
                ]
        
        with open(history_path, 'w') as f:
            json.dump(history_to_save, f, indent=2)
        print(f"\n训练历史已保存到: {history_path}")
        
        return self.history
    
    def predict(self, X):
        """
        使用模型进行预测
        
        参数:
            X: 输入特征 (numpy array)
        
        返回:
            predictions: 预测值 (numpy array)
        """
        self.model.eval()
        
        # 转换为张量
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        # 预测
        with torch.no_grad():
            predictions = self.model(X_tensor)
        
        return predictions.cpu().numpy().flatten()
    
    def evaluate(self, X, y):
        """
        评估模型性能
        
        参数:
            X: 输入特征
            y: 真实目标值
        
        返回:
            metrics: 评估指标字典
            predictions: 预测值
        """
        predictions = self.predict(X)
        metrics = calculate_metrics(y, predictions)
        
        return metrics, predictions

# 可视化函数
def plot_training_history(history, save_path=None):
    """
    绘制训练历史曲线
    
    参数:
        history: 训练历史字典
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 损失曲线
    ax1 = axes[0, 0]
    ax1.plot(epochs, history['train_loss'], 'b-', label='训练损失', linewidth=1.5)
    ax1.plot(epochs, history['val_loss'], 'r-', label='验证损失', linewidth=1.5)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('损失 (MSE)', fontsize=12)
    ax1.set_title('训练和验证损失', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # RMSE曲线
    ax2 = axes[0, 1]
    train_rmse = [m['RMSE'] for m in history['train_metrics']]
    val_rmse = [m['RMSE'] for m in history['val_metrics']]
    ax2.plot(epochs, train_rmse, 'b-', label='训练 RMSE', linewidth=1.5)
    ax2.plot(epochs, val_rmse, 'r-', label='验证 RMSE', linewidth=1.5)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('RMSE', fontsize=12)
    ax2.set_title('训练和验证 RMSE', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # R²曲线
    ax3 = axes[1, 0]
    train_r2 = [m['R2'] for m in history['train_metrics']]
    val_r2 = [m['R2'] for m in history['val_metrics']]
    ax3.plot(epochs, train_r2, 'b-', label='训练 R²', linewidth=1.5)
    ax3.plot(epochs, val_r2, 'r-', label='验证 R²', linewidth=1.5)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('R²', fontsize=12)
    ax3.set_title('训练和验证 R²', fontsize=14)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # 学习率曲线
    ax4 = axes[1, 1]
    ax4.plot(epochs, history['learning_rates'], 'g-', linewidth=1.5)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('学习率', fontsize=12)
    ax4.set_title('学习率变化', fontsize=14)
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练历史曲线已保存到: {save_path}")
        # 保存后同时显示图片
        plt.show()
    else:
        plt.show()

def plot_predictions_vs_actual(y_true, y_pred, title='真实值 vs 预测值', save_path=None):
    """
    绘制真实值 vs 预测值散点图
    
    参数:
        y_true: 真实值
        y_pred: 预测值
        title: 图表标题
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 绘制散点图
    ax.scatter(y_true, y_pred, alpha=0.6, edgecolors='none', s=50, c='steelblue')
    
    # 绘制理想线（y=x）
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想线 (y=x)')
    
    # 设置坐标轴
    ax.set_xlabel('真实值', fontsize=14)
    ax.set_ylabel('预测值', fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # 保持坐标轴比例一致
    ax.set_aspect('equal', adjustable='box')
    
    # 添加计算的指标作为文本
    metrics = calculate_metrics(y_true, y_pred)
    textstr = f"RMSE = {metrics['RMSE']:.4f}\nR² = {metrics['R2']:.4f}\nMAE = {metrics['MAE']:.4f}"
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"预测对比图已保存到: {save_path}")
        # 保存后同时显示图片
        plt.show()
    else:
        plt.show()

def plot_residuals(y_true, y_pred, title='残差分析', save_path=None):
    """
    绘制残差分析图
    
    参数:
        y_true: 真实值
        y_pred: 预测值
        title: 图表标题
        save_path: 保存路径
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 残差 vs 预测值
    ax1 = axes[0]
    ax1.scatter(y_pred, residuals, alpha=0.6, edgecolors='none', s=50, c='steelblue')
    ax1.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax1.set_xlabel('预测值', fontsize=12)
    ax1.set_ylabel('残差', fontsize=12)
    ax1.set_title('残差 vs 预测值', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # 残差直方图
    ax2 = axes[1]
    ax2.hist(residuals, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    ax2.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax2.set_xlabel('残差', fontsize=12)
    ax2.set_ylabel('频数', fontsize=12)
    ax2.set_title('残差分布', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"残差分析图已保存到: {save_path}")
        # 保存后同时显示图片
        plt.show()
    else:
        plt.show()

if __name__ == "__main__":
    # 测试训练模块
    print("测试训练模块...")
    
    # 创建模拟数据
    np.random.seed(42)
    n_samples = 100
    n_features = 200
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randn(n_samples) * 10 + 20  # 模拟目标值
    
    # 划分数据
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 创建简单模型
    import sys
    sys.path.append('..')
    from models.models import FCNet
    
    model = FCNet(
        input_size=n_features,
        hidden_layers=[64, 32],
        output_size=1,
        dropout=0.1
    )
    
    # 创建训练器
    trainer = NIRTrainer(
        model=model,
        learning_rate=1e-3,
        weight_decay=1e-5,
        early_stopping_patience=10
    )
    
    # 准备数据
    trainer.prepare_data(X_train, y_train, X_val, y_val, batch_size=16)
    
    # 训练（少量epoch用于测试）
    history = trainer.train(num_epochs=5, save_dir='./test_checkpoints')
    
    # 测试预测
    test_metrics, test_preds = trainer.evaluate(X_val, y_val)
    print_metrics(test_metrics, '验证集')
    
    print("\n训练模块测试完成！")
