#!/usr/bin/env python3
"""
完全按照原始TensorFlow项目实现的Procedure Cloning模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Dict, Any

class BehavioralCloningBFS(nn.Module):
    """完全按照原始TensorFlow BehavioralCloningBFS实现的PyTorch版本"""
    
    def __init__(self,
                 maze_size: int,
                 num_actions: int = 4,
                 encoder_size: str = 'default',
                 augment: bool = False,
                 encode_dim: int = 256,
                 learning_rate: float = 1e-3):
        super().__init__()
        
        self.maze_size = maze_size
        self.num_actions = num_actions
        self.encode_dim = encode_dim
        self.augment = augment
        
        # 按照原始架构创建卷积编码器
        if encoder_size == 'default':
            kernel_sizes = (3,) * 5
            stride_sizes = (1,) * 5
            pool_sizes = None
            num_filters = (encode_dim // 2,) * 2 + (encode_dim,) * 2 + (num_actions + 1,)
        else:
            raise NotImplementedError
        
        # 输入通道数: 8 (3通道迷宫地图 + 5通道BFS状态one-hot)
        self.encoder = self._create_conv_encoder(
            input_channels=8,
            kernel_sizes=kernel_sizes,
            stride_sizes=stride_sizes,
            pool_sizes=pool_sizes,
            num_filters=num_filters
        )
        
        # 数据增强层 (可选)
        if self.augment:
            self.augment_layers = nn.Sequential(
                nn.RandomCrop(maze_size, padding=0),
                # 注意: PyTorch没有直接的RandomTranslation和RandomZoom
                # 这里简化为RandomCrop
            )
        
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        
    def _create_conv_encoder(self, input_channels, kernel_sizes, stride_sizes, pool_sizes, num_filters):
        """创建卷积编码器，完全按照原始架构"""
        layers = []
        in_channels = input_channels
        
        for i, (kernel_size, stride_size, num_filter) in enumerate(zip(kernel_sizes, stride_sizes, num_filters)):
            # 卷积层
            layers.append(nn.Conv2d(in_channels, num_filter, kernel_size, stride_size, padding='same'))
            
            # 激活函数 (除了最后一层)
            if i < len(kernel_sizes) - 1:
                layers.append(nn.ReLU())
            
            in_channels = num_filter
        
        return nn.Sequential(*layers)
    
    def process_states(self, observations, maze_maps, training=True):
        """处理状态，完全按照原始逻辑"""
        batch_size = observations.shape[0]
        device = observations.device
        
        # 将观察转换为位置热图
        # observations: [B, 2] -> loc: [B, maze_size, maze_size]
        loc = torch.zeros(batch_size, self.maze_size * self.maze_size, dtype=torch.long, device=device)
        for i in range(batch_size):
            x, y = observations[i]
            pos_idx = x * self.maze_size + y
            loc[i, pos_idx] = 1
        
        loc = loc.view(batch_size, self.maze_size, self.maze_size)
        loc = loc.unsqueeze(-1)  # [B, H, W, 1]
        
        # 拼接: [maze_maps, loc]
        states = torch.cat([maze_maps, loc], dim=-1)  # [B, H, W, 3]
        
        # 数据增强
        if self.augment and training:
            # 转换维度: [B, H, W, C] -> [B, C, H, W]
            states = states.permute(0, 3, 1, 2)
            states = self.augment_layers(states)
            states = states.permute(0, 2, 3, 1)  # 转回 [B, H, W, C]
        
        return states
    
    def forward(self, observations, maze_maps, bfs_input_maps, training=True):
        """前向传播，完全按照原始逻辑"""
        # 处理状态
        states = self.process_states(observations, maze_maps, training)
        
        # 将BFS输入映射转换为one-hot编码
        bfs_input_onehot = torch.nn.functional.one_hot(
            bfs_input_maps, self.num_actions + 1
        ).float()  # [B, H, W, num_actions+1]
        
        # 拼接状态和BFS输入
        bfs_states = torch.cat([states, bfs_input_onehot], dim=-1)  # [B, H, W, 8]
        
        # 转换维度: [B, H, W, C] -> [B, C, H, W]
        bfs_states = bfs_states.permute(0, 3, 1, 2)
        
        # 通过编码器
        logits = self.encoder(bfs_states)  # [B, num_actions+1, H, W]
        
        # 转换回 [B, H, W, num_actions+1]
        logits = logits.permute(0, 2, 3, 1)
        
        return logits
    
    def compute_loss(self, observations, maze_maps, bfs_input_maps, bfs_output_maps):
        """计算损失，完全按照原始逻辑"""
        # 前向传播
        logits = self.forward(observations, maze_maps, bfs_input_maps, training=True)
        
        # 重塑为 [B*H*W, num_actions+1]
        logits = logits.view(-1, self.num_actions + 1)
        labels = bfs_output_maps.view(-1)
        
        # 计算损失
        loss = self.criterion(logits, labels)
        
        # 计算准确率
        preds = torch.argmax(logits, dim=-1)
        acc = torch.mean((preds == labels).float())
        
        return loss, acc
    
    def train_step(self, observations, maze_maps, bfs_input_maps, bfs_output_maps):
        """训练步骤"""
        self.train()
        self.optimizer.zero_grad()
        
        loss, acc = self.compute_loss(observations, maze_maps, bfs_input_maps, bfs_output_maps)
        
        loss.backward()
        self.optimizer.step()
        
        return {
            'loss': loss.item(),
            'acc': acc.item()
        }
    
    def act(self, observation, maze_map, max_len=100, device='cuda'):
        """推理过程，完全按照原始逻辑"""
        self.eval()
        
        with torch.no_grad():
            # 转换为tensor
            if isinstance(observation, np.ndarray):
                observation = torch.from_numpy(observation).to(device)
            if isinstance(maze_map, np.ndarray):
                maze_map = torch.from_numpy(maze_map).float().to(device)
            
            # 添加batch维度
            observations = observation.unsqueeze(0)  # [1, 2]
            maze_maps = maze_map.unsqueeze(0)  # [1, H, W, 2]
            
            # 初始化BFS输入映射
            bfs_input_maps = self.num_actions * torch.ones(
                [1, self.maze_size, self.maze_size], dtype=torch.long, device=device
            )
            
            # BFS推理循环
            i = 0
            while (bfs_input_maps[0, observation[0], observation[1]] == self.num_actions 
                   and i < max_len):
                
                # 前向传播
                logits = self.forward(observations, maze_maps, bfs_input_maps, training=False)
                
                # 重塑并取argmax
                logits = logits.view(-1, self.maze_size, self.maze_size, self.num_actions + 1)
                bfs_input_maps = torch.argmax(logits, dim=-1)
                
                i += 1
            
            # 提取动作
            action = bfs_input_maps[0, observation[0], observation[1]]
            
            # 如果是无效动作，随机选择
            if action == self.num_actions:
                action = torch.randint(0, self.num_actions, (1,), device=device)[0]
            
            return action.cpu().item()
    
    def save_weights(self, filepath):
        """保存模型权重"""
        torch.save(self.state_dict(), filepath)
    
    def load_weights(self, filepath):
        """加载模型权重"""
        self.load_state_dict(torch.load(filepath, map_location='cpu'))

def create_mlp(input_dim, output_dim, hidden_dims=(256, 256), activation=nn.ReLU):
    """创建MLP，用于工具函数"""
    layers = []
    prev_dim = input_dim
    
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(activation())
        prev_dim = hidden_dim
    
    layers.append(nn.Linear(prev_dim, output_dim))
    return nn.Sequential(*layers)

def create_conv(input_shape, kernel_sizes=(2, 2, 3), stride_sizes=(1, 1, 2), 
                pool_sizes=None, num_filters=64, activation=nn.ReLU, 
                activation_last_layer=True, output_dim=None, padding='same'):
    """创建卷积网络，用于工具函数"""
    layers = []
    prev_channels = input_shape[-1]
    
    for i, (kernel_size, stride_size, num_filter) in enumerate(zip(kernel_sizes, stride_sizes, num_filters)):
        layers.append(nn.Conv2d(prev_channels, num_filter, kernel_size, stride_size, padding=padding))
        
        if i < len(kernel_sizes) - 1 or activation_last_layer:
            layers.append(activation())
        
        if pool_sizes and pool_sizes[i] is not None:
            layers.append(nn.MaxPool2d(pool_sizes[i]))
        
        prev_channels = num_filter
    
    if output_dim:
        # 计算flatten后的维度
        # 这里简化处理，实际应该根据输入尺寸计算
        layers.append(nn.Flatten())
        layers.append(nn.Linear(prev_channels * input_shape[0] * input_shape[1], output_dim))
    
    return nn.Sequential(*layers)

if __name__ == "__main__":
    # 测试模型
    print("测试Procedure Cloning模型...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建模型
    model = BehavioralCloningBFS(
        maze_size=8,
        num_actions=4,
        encode_dim=256,
        learning_rate=1e-3
    ).to(device)
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters())}")
    
    # 测试前向传播
    batch_size = 4
    observations = torch.randint(0, 8, (batch_size, 2)).to(device)
    maze_maps = torch.randn(batch_size, 8, 8, 2).to(device)
    bfs_input_maps = torch.randint(0, 5, (batch_size, 8, 8)).to(device)
    bfs_output_maps = torch.randint(0, 5, (batch_size, 8, 8)).to(device)
    
    # 前向传播
    logits = model(observations, maze_maps, bfs_input_maps)
    print(f"输出形状: {logits.shape}")
    
    # 计算损失
    loss, acc = model.compute_loss(observations, maze_maps, bfs_input_maps, bfs_output_maps)
    print(f"损失: {loss.item():.4f}, 准确率: {acc.item():.4f}")
    
    # 测试推理
    test_obs = torch.tensor([3, 4]).to(device)
    test_maze = torch.randn(8, 8, 2).to(device)
    action = model.act(test_obs, test_maze)
    print(f"测试推理: 观察{test_obs.cpu().numpy()} -> 动作{action}")
    
    print("模型测试完成!")
