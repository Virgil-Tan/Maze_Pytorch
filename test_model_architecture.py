#!/usr/bin/env python3
"""
测试模型架构和迷宫大小匹配
"""

import torch
import numpy as np
from procedure_cloning_model import BehavioralCloningBFS

def test_model_architecture():
    """测试不同迷宫大小的模型架构"""
    
    print("🔍 测试模型架构...")
    
    # 测试不同迷宫大小的模型
    for maze_size in [8, 16, 32, 64, 120]:
        print(f"\n📐 测试 {maze_size}x{maze_size} 迷宫:")
        
        try:
            # 创建模型
            model = BehavioralCloningBFS(maze_size=maze_size)
            
            # 创建测试输入
            batch_size = 1
            obs = torch.tensor([[5, 5]], dtype=torch.long)  # 当前位置
            maze_map = torch.randn(batch_size, maze_size, maze_size, 2)  # 迷宫地图
            bfs_input = torch.full((batch_size, maze_size, maze_size), 4, dtype=torch.long)  # BFS输入
            
            print(f"  输入形状: obs={obs.shape}, maze_map={maze_map.shape}, bfs_input={bfs_input.shape}")
            
            # 测试前向传播
            with torch.no_grad():
                output = model.forward(obs, maze_map, bfs_input)
                print(f"  输出形状: {output.shape}")
                
            # 测试推理
            action = model.act(obs[0], maze_map[0].numpy(), device='cpu')
            print(f"  推理动作: {action}")
            
        except Exception as e:
            print(f"  ❌ 错误: {e}")

def test_model_loading():
    """测试模型加载"""
    
    print("\n🔍 测试模型加载...")
    
    model_paths = [
        "./trained_models/model1.pt",
        "./trained_models/procedure_cloning_final.pt"
    ]
    
    for model_path in model_paths:
        print(f"\n📁 测试模型: {model_path}")
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # 尝试不同迷宫大小
            for maze_size in [8, 16, 32]:
                print(f"  尝试 maze_size={maze_size}:")
                try:
                    model = BehavioralCloningBFS(maze_size=maze_size)
                    model.load_state_dict(checkpoint)
                    print(f"    ✅ 成功加载")
                    
                    # 测试推理
                    obs = torch.tensor([5, 5], dtype=torch.long)
                    maze_map = np.random.randn(maze_size, maze_size, 2)
                    action = model.act(obs, maze_map, device='cpu')
                    print(f"    ✅ 推理成功，动作: {action}")
                    
                except Exception as e:
                    print(f"    ❌ 失败: {e}")
                    
        except Exception as e:
            print(f"  ❌ 加载失败: {e}")

if __name__ == "__main__":
    test_model_architecture()
    test_model_loading()
