"""
深度学习模型定义模块
包含用于近红外光谱分析的神经网络模型：
- 全连接神经网络 (FCNet)
- 一维卷积神经网络 (CNN1D)
- 混合模型 (可选)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FCNet(nn.Module):
    """
    全连接神经网络 (Fully Connected Neural Network)
    用于近红外光谱的回归预测
    """
    
    def __init__(self, input_size, hidden_layers=[256, 128, 64], output_size=1, 
                 dropout=0.2, use_batchnorm=True):
        """
        初始化全连接网络
        
        参数:
            input_size: 输入特征维度（波长数量）
            hidden_layers: 隐藏层神经元数量列表，例如 [256, 128, 64]
            output_size: 输出维度（回归问题通常为1）
            dropout: Dropout比率
            use_batchnorm: 是否使用批归一化
        """
        super(FCNet, self).__init__()
        
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size
        self.use_batchnorm = use_batchnorm
        
        # 构建网络层
        layers = []
        
        # 输入层到第一个隐藏层
        prev_size = input_size
        
        for i, hidden_size in enumerate(hidden_layers):
            # 线性层
            layers.append(nn.Linear(prev_size, hidden_size))
            
            # 批归一化（可选）
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_size))
            
            # 激活函数
            layers.append(nn.ReLU())
            
            # Dropout
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            
            prev_size = hidden_size
        
        # 输出层（回归问题，无激活函数）
        layers.append(nn.Linear(prev_size, output_size))
        
        # 将层组合成Sequential
        self.network = nn.Sequential(*layers)
        
        # 初始化权重
        self._initialize_weights()
        
        print(f"全连接网络初始化完成：")
        print(f"  输入维度: {input_size}")
        print(f"  隐藏层: {hidden_layers}")
        print(f"  输出维度: {output_size}")
        print(f"  Dropout: {dropout}")
        print(f"  批归一化: {use_batchnorm}")
    
    def _initialize_weights(self):
        """
        初始化网络权重
        使用He初始化（适用于ReLU激活函数）
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入张量 (batch_size, input_size)
        
        返回:
            输出张量 (batch_size, output_size)
        """
        return self.network(x)


class CNN1D(nn.Module):
    """
    一维卷积神经网络 (1D Convolutional Neural Network)
    用于近红外光谱的回归预测
    适合处理序列数据，能够捕捉光谱中的局部特征
    """
    
    def __init__(self, input_size, in_channels=1, out_channels=[32, 64, 128],
                 kernel_sizes=[7, 5, 3], fc_hidden_layers=[256, 128], output_size=1,
                 dropout=0.2, use_batchnorm=True):
        """
        初始化一维卷积网络
        
        参数:
            input_size: 输入特征维度（波长数量）
            in_channels: 输入通道数（光谱数据通常为1）
            out_channels: 每个卷积层的输出通道数列表
            kernel_sizes: 每个卷积层的卷积核大小列表
            fc_hidden_layers: 全连接层的隐藏层神经元数量
            output_size: 输出维度
            dropout: Dropout比率
            use_batchnorm: 是否使用批归一化
        """
        super(CNN1D, self).__init__()
        
        self.input_size = input_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_sizes = kernel_sizes
        self.use_batchnorm = use_batchnorm
        
        # 验证参数长度匹配
        assert len(out_channels) == len(kernel_sizes), \
            "out_channels和kernel_sizes长度必须相同"
        
        # 构建卷积层部分
        conv_layers = []
        prev_channels = in_channels
        
        for i, (out_channel, kernel_size) in enumerate(zip(out_channels, kernel_sizes)):
            # 卷积层
            conv_layers.append(nn.Conv1d(
                in_channels=prev_channels,
                out_channels=out_channel,
                kernel_size=kernel_size,
                padding=kernel_size // 2,  # 保持长度不变
                stride=1
            ))
            
            # 批归一化（可选）
            if use_batchnorm:
                conv_layers.append(nn.BatchNorm1d(out_channel))
            
            # 激活函数
            conv_layers.append(nn.ReLU())
            
            # 池化层（每隔一层添加）
            if i % 2 == 1:
                conv_layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
            
            # Dropout
            if dropout > 0:
                conv_layers.append(nn.Dropout1d(dropout))
            
            prev_channels = out_channel
        
        self.conv_layers = nn.Sequential(*conv_layers)
        
        # 计算卷积层输出的特征维度
        with torch.no_grad():
            dummy_input = torch.zeros(1, in_channels, input_size)
            conv_output = self.conv_layers(dummy_input)
            conv_output_size = conv_output.numel()
            print(f"卷积层输出维度: {conv_output_size}")
        
        # 构建全连接层部分
        fc_layers = []
        prev_size = conv_output_size
        
        for hidden_size in fc_hidden_layers:
            fc_layers.append(nn.Linear(prev_size, hidden_size))
            if use_batchnorm:
                fc_layers.append(nn.BatchNorm1d(hidden_size))
            fc_layers.append(nn.ReLU())
            if dropout > 0:
                fc_layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        # 输出层
        fc_layers.append(nn.Linear(prev_size, output_size))
        
        self.fc_layers = nn.Sequential(*fc_layers)
        
        # 初始化权重
        self._initialize_weights()
        
        print(f"\n一维卷积网络初始化完成：")
        print(f"  输入维度: {input_size}")
        print(f"  卷积层通道数: {out_channels}")
        print(f"  卷积核大小: {kernel_sizes}")
        print(f"  全连接层: {fc_hidden_layers}")
        print(f"  输出维度: {output_size}")
    
    def _initialize_weights(self):
        """
        初始化网络权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入张量 (batch_size, input_size) 或 (batch_size, in_channels, input_size)
        
        返回:
            输出张量 (batch_size, output_size)
        """
        # 调整输入形状：如果是2D，添加通道维度
        if x.dim() == 2:
            # (batch_size, input_size) -> (batch_size, 1, input_size)
            x = x.unsqueeze(1)
        
        # 卷积层
        x = self.conv_layers(x)
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = self.fc_layers(x)
        
        return x


class HybridNet(nn.Module):
    """
    混合神经网络 (Hybrid Neural Network)
    结合CNN和FC的优点：
    - CNN用于提取局部特征
    - FC用于全局特征融合
    """
    
    def __init__(self, input_size, cnn_out_channels=[32, 64], cnn_kernel_sizes=[7, 5],
                 fc_hidden_layers=[256, 128, 64], output_size=1, dropout=0.2, 
                 use_batchnorm=True):
        """
        初始化混合网络
        
        参数:
            input_size: 输入特征维度
            cnn_out_channels: CNN层输出通道数
            cnn_kernel_sizes: CNN层卷积核大小
            fc_hidden_layers: 全连接隐藏层
            output_size: 输出维度
            dropout: Dropout比率
            use_batchnorm: 是否使用批归一化
        """
        super(HybridNet, self).__init__()
        
        # CNN分支
        self.cnn_branch = nn.Sequential()
        prev_channels = 1
        
        for i, (out_channel, kernel_size) in enumerate(zip(cnn_out_channels, cnn_kernel_sizes)):
            self.cnn_branch.add_module(
                f'conv{i+1}',
                nn.Conv1d(prev_channels, out_channel, kernel_size, padding=kernel_size//2)
            )
            if use_batchnorm:
                self.cnn_branch.add_module(f'bn{i+1}', nn.BatchNorm1d(out_channel))
            self.cnn_branch.add_module(f'relu{i+1}', nn.ReLU())
            if i % 2 == 1:
                self.cnn_branch.add_module(f'pool{i+1}', nn.MaxPool1d(2))
            prev_channels = out_channel
        
        # 计算CNN分支输出维度
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_size)
            cnn_out = self.cnn_branch(dummy)
            cnn_out_size = cnn_out.numel()
        
        # 全连接层
        fc_layers = []
        prev_size = cnn_out_size
        
        for hidden_size in fc_hidden_layers:
            fc_layers.append(nn.Linear(prev_size, hidden_size))
            if use_batchnorm:
                fc_layers.append(nn.BatchNorm1d(hidden_size))
            fc_layers.append(nn.ReLU())
            if dropout > 0:
                fc_layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        fc_layers.append(nn.Linear(prev_size, output_size))
        
        self.fc_layers = nn.Sequential(*fc_layers)
        
        # 初始化权重
        self._initialize_weights()
        
        print(f"\n混合网络初始化完成：")
        print(f"  输入维度: {input_size}")
        print(f"  CNN通道: {cnn_out_channels}")
        print(f"  FC隐藏层: {fc_hidden_layers}")
        print(f"  输出维度: {output_size}")
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """前向传播"""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        
        x = self.cnn_branch(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        
        return x


def get_model(model_type, input_size, **kwargs):
    """
    工厂函数：根据类型创建模型
    
    参数:
        model_type: 模型类型 ('fc', 'cnn', 'hybrid')
        input_size: 输入维度
        **kwargs: 其他参数
    
    返回:
        model: 实例化的模型
    """
    model_type = model_type.lower()
    
    if model_type == 'fc':
        return FCNet(input_size=input_size, **kwargs)
    elif model_type == 'cnn':
        return CNN1D(input_size=input_size, **kwargs)
    elif model_type == 'hybrid':
        return HybridNet(input_size=input_size, **kwargs)
    else:
        raise ValueError(f"未知的模型类型: {model_type}，可选: 'fc', 'cnn', 'hybrid'")


if __name__ == "__main__":
    # 测试模型
    print("测试模型定义...")
    
    input_size = 200
    batch_size = 8
    
    # 测试全连接网络
    print("\n" + "="*50)
    print("测试全连接网络 (FCNet)")
    print("="*50)
    fc_model = FCNet(
        input_size=input_size,
        hidden_layers=[256, 128, 64],
        output_size=1,
        dropout=0.2
    )
    
    # 前向传播测试
    dummy_input = torch.randn(batch_size, input_size)
    output = fc_model(dummy_input)
    print(f"\n输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    
    # 测试卷积网络
    print("\n" + "="*50)
    print("测试一维卷积网络 (CNN1D)")
    print("="*50)
    cnn_model = CNN1D(
        input_size=input_size,
        in_channels=1,
        out_channels=[32, 64, 128],
        kernel_sizes=[7, 5, 3],
        fc_hidden_layers=[256, 128],
        output_size=1
    )
    
    # 前向传播测试
    dummy_input = torch.randn(batch_size, input_size)
    output = cnn_model(dummy_input)
    print(f"\n输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    
    # 测试工厂函数
    print("\n" + "="*50)
    print("测试模型工厂函数")
    print("="*50)
    model = get_model('fc', input_size=200, hidden_layers=[128, 64])
    print(f"通过工厂函数创建模型: {type(model).__name__}")
    
    print("\n模型测试完成！")
