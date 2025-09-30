#!/usr/bin/env python3
"""
可视化模型在8x8迷宫中的路径选择
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from maze import Maze
from procedure_cloning_model import BehavioralCloningBFS

def visualize_maze_and_path(env, model, device='cpu', max_steps=50):
    """可视化迷宫和模型路径"""
    # 获取迷宫地图
    maze_map = env.get_maze_map(stacked=True)
    nav_map = env.nav_map
    target_location = env.target_location
    
    # 重置环境
    obs = env.reset()
    
    # 记录路径
    path = []
    actions_taken = []
    
    # 运行模型
    for step in range(max_steps):
        # 获取当前位置坐标
        if np.isscalar(obs):
            x, y = env.get_xy(obs)
        else:
            x, y = obs
        
        path.append((x, y))
        
        # 模型推理
        if np.isscalar(obs):
            obs_tensor = torch.tensor([x, y], dtype=torch.long).to(device)
        else:
            obs_tensor = torch.tensor(obs, dtype=torch.long).to(device)
        
        maze_map_tensor = torch.from_numpy(maze_map).float().to(device)
        
        with torch.no_grad():
            action = model.act(obs_tensor, maze_map_tensor)
        
        actions_taken.append(action)
        
        # 执行动作
        next_obs, reward, done, info = env.step(action)
        
        if done:
            # 记录最终位置
            if np.isscalar(next_obs):
                final_x, final_y = env.get_xy(next_obs)
            else:
                final_x, final_y = next_obs
            path.append((final_x, final_y))
            break
        
        obs = next_obs
    
    return path, actions_taken, maze_map, nav_map, target_location

def plot_maze_and_path(path, actions_taken, maze_map, nav_map, target_location, title="Model Path"):
    """绘制迷宫和路径"""
    size = len(nav_map)
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # 绘制迷宫
    for i in range(size):
        for j in range(size):
            if nav_map[i][j] == 'x':  # 墙
                rect = patches.Rectangle((j, i), 1, 1, linewidth=1, 
                                       edgecolor='black', facecolor='black')
                ax.add_patch(rect)
            elif nav_map[i][j] == 'T':  # 目标
                rect = patches.Rectangle((j, i), 1, 1, linewidth=1, 
                                       edgecolor='black', facecolor='green')
                ax.add_patch(rect)
            else:  # 空地
                rect = patches.Rectangle((j, i), 1, 1, linewidth=1, 
                                       edgecolor='black', facecolor='white')
                ax.add_patch(rect)
    
    # 绘制路径
    if len(path) > 1:
        path_x = [p[1] + 0.5 for p in path]  # 转换为绘图坐标
        path_y = [p[0] + 0.5 for p in path]
        
        # 绘制路径线
        ax.plot(path_x, path_y, 'r-', linewidth=3, alpha=0.7, label='Model Path')
        
        # 标记起点
        ax.plot(path_x[0], path_y[0], 'bo', markersize=10, label='Start')
        
        # 标记终点
        ax.plot(path_x[-1], path_y[-1], 'ro', markersize=10, label='End')
        
        # 添加方向箭头
        for i in range(len(path) - 1):
            dx = path_x[i+1] - path_x[i]
            dy = path_y[i+1] - path_y[i]
            if dx != 0 or dy != 0:  # 只在有移动时绘制箭头
                ax.arrow(path_x[i], path_y[i], dx*0.3, dy*0.3, 
                        head_width=0.1, head_length=0.1, fc='red', ec='red')
    
    # 设置图形属性
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_aspect('equal')
    ax.invert_yaxis()  # 翻转y轴以匹配数组索引
    ax.set_title(f'{title}\nPath Length: {len(path)-1} steps', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 添加动作标注
    action_names = ['Right', 'Down', 'Left', 'Up']
    action_text = []
    for i, action in enumerate(actions_taken):
        if i < len(path) - 1:
            action_text.append(f"Step {i+1}: {action_names[action]}")
    
    if action_text:
        action_str = "\n".join(action_text[:10])  # 只显示前10步
        if len(action_text) > 10:
            action_str += f"\n... and {len(action_text)-10} more steps"
        
        ax.text(0.02, 0.98, action_str, transform=ax.transAxes, 
                verticalalignment='top', fontsize=8, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    return fig

def test_different_maze_types():
    """测试不同类型的迷宫"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 加载训练好的模型
    model_path = './trained_models/procedure_cloning_final.pt'
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    print(f"📁 加载模型: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    # 创建模型实例
    from procedure_cloning_model import BehavioralCloningBFS
    model = BehavioralCloningBFS(maze_size=8)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    # 测试不同的迷宫类型
    maze_types = ['tunnel', 'four_rooms', 'maze']
    seeds = [0, 1, 2]
    
    for maze_type in maze_types:
        print(f"\n🏗️  测试迷宫类型: {maze_type}")
        
        for seed in seeds:
            print(f"  种子 {seed}:")
            
            # 创建环境
            env = Maze(8, maze_type, maze_seed=seed)
            
            # 获取路径
            path, actions, maze_map, nav_map, target = visualize_maze_and_path(
                env, model, device)
            
            print(f"    路径长度: {len(path)-1} 步")
            print(f"    动作序列: {actions[:10]}{'...' if len(actions) > 10 else ''}")
            
            # 绘制并保存
            fig = plot_maze_and_path(path, actions, maze_map, nav_map, target, 
                                   f"8x8 {maze_type.title()} Maze (Seed {seed})")
            
            # 保存图片
            output_dir = './visualizations'
            os.makedirs(output_dir, exist_ok=True)
            output_path = f'{output_dir}/model_path_{maze_type}_seed{seed}.png'
            fig.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"    图片保存: {output_path}")
            
            plt.close(fig)

def test_single_maze():
    """测试单个迷宫"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 加载训练好的模型
    model_path = './trained_models/procedure_cloning_final.pt'
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    print(f"📁 加载模型: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    # 创建模型实例
    from procedure_cloning_model import BehavioralCloningBFS
    model = BehavioralCloningBFS(maze_size=8)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    # 创建环境
    env = Maze(8, 'tunnel', maze_seed=0)
    
    # 获取路径
    path, actions, maze_map, nav_map, target = visualize_maze_and_path(
        env, model, device)
    
    print(f"🎯 迷宫类型: tunnel")
    print(f"🎯 路径长度: {len(path)-1} 步")
    print(f"🎯 动作序列: {actions}")
    
    # 绘制
    fig = plot_maze_and_path(path, actions, maze_map, nav_map, target, 
                           "8x8 Tunnel Maze - Model Path")
    
    # 保存图片
    output_dir = './visualizations'
    os.makedirs(output_dir, exist_ok=True)
    output_path = f'{output_dir}/model_path_tunnel_seed0.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"📸 图片保存: {output_path}")
    
    plt.show()

if __name__ == "__main__":
    print("🎨 可视化模型路径...")
    
    # 测试单个迷宫
    test_single_maze()
    
    # 如果需要测试多种迷宫类型，取消下面的注释
    # test_different_maze_types()
