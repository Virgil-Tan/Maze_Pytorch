#!/usr/bin/env python3
"""
可视化迷宫和模型路径 - 支持命令行参数
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import argparse

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from maze import Maze
from procedure_cloning_model import BehavioralCloningBFS

def visualize_maze_and_path(env, model, device='cpu', max_steps=200, verbose=False, print_maze_tensor=False):
    """可视化迷宫和模型路径"""
    # 获取迷宫地图
    maze_map = env.get_maze_map(stacked=True)
    nav_map = env.nav_map
    target_location = env.target_location
    
    # 获取当前状态（不重置环境，使用已设置的起点）
    if hasattr(env, '_x') and hasattr(env, '_y'):
        # 如果环境已经有位置，使用当前位置
        obs = env._get_obs()
    else:
        # 否则重置环境
        obs = env.reset()
    
    # 记录路径
    path = []
    actions_taken = []
    
    # 动作名称映射
    action_names = ['Right', 'Down', 'Left', 'Up']
    
    if verbose:
        start_pos = obs if not np.isscalar(obs) else env.get_xy(obs)
        distance = abs(start_pos[0] - target_location[0]) + abs(start_pos[1] - target_location[1])
        print(f"🎯 目标位置: {target_location}")
        print(f"🗺️  迷宫大小: {len(nav_map)}x{len(nav_map)}")
        print(f"📍 起始位置: {start_pos}")
        print(f"📏 起点终点距离: {distance} (曼哈顿距离)")
        print("=" * 60)
    
    # 运行模型
    for step in range(max_steps):
        # 获取当前位置坐标
        if np.isscalar(obs):
            x, y = env.get_xy(obs)
        else:
            x, y = obs
        
        path.append((x, y))
        
        if verbose:
            print(f"🚶 步骤 {step + 1}:")
            print(f"   当前位置: ({x}, {y})")
        
        # 模型推理
        if np.isscalar(obs):
            obs_tensor = torch.tensor([x, y], dtype=torch.long).to(device)
        else:
            obs_tensor = torch.tensor(obs, dtype=torch.long).to(device)
        
        maze_map_tensor = torch.from_numpy(maze_map).float().to(device)
        
        if verbose:
            print(f"   📥 模型输入:")
            print(f"      - 位置张量: {obs_tensor.cpu().numpy()} (形状: {obs_tensor.shape})")
            print(f"      - 迷宫地图张量形状: {maze_map_tensor.shape}")
            print(f"      - 迷宫地图数值范围: [{maze_map_tensor.min():.3f}, {maze_map_tensor.max():.3f}]")
            
            # 打印完整的迷宫地图张量（可选）
            if print_maze_tensor:
                print(f"      - 完整迷宫地图张量:")
                maze_map_np = maze_map_tensor.cpu().numpy()
                
                # 分别打印两个通道
                for channel in range(maze_map_np.shape[2]):
                    print(f"        通道 {channel}:")
                    channel_data = maze_map_np[:, :, channel]
                    
                    # 如果迷宫太大，只显示部分区域
                    if channel_data.shape[0] > 16:
                        print(f"          (迷宫太大，只显示前16x16区域)")
                        display_data = channel_data[:16, :16]
                    else:
                        display_data = channel_data
                    
                    # 格式化打印
                    for i, row in enumerate(display_data):
                        row_str = " ".join([f"{val:4.1f}" for val in row])
                        print(f"          [{i:2d}] {row_str}")
                    
                    if channel_data.shape[0] > 16:
                        print(f"          ... (省略 {channel_data.shape[0]-16} 行)")
            
            # 总是显示统计信息
            maze_map_np = maze_map_tensor.cpu().numpy()
            print(f"      - 迷宫地图张量统计:")
            print(f"         通道0 - 均值: {maze_map_np[:,:,0].mean():.3f}, 标准差: {maze_map_np[:,:,0].std():.3f}")
            print(f"         通道1 - 均值: {maze_map_np[:,:,1].mean():.3f}, 标准差: {maze_map_np[:,:,1].std():.3f}")
        
        with torch.no_grad():
            action = model.act(obs_tensor, maze_map_tensor)
        
        if verbose:
            print(f"   📤 模型输出:")
            print(f"      - 动作: {action} ({action_names[action]})")
        
        actions_taken.append(action)
        
        # 执行动作
        next_obs, reward, done, info = env.step(action)
        
        if verbose:
            print(f"   🎮 环境反馈:")
            print(f"      - 下一个位置: {next_obs if not np.isscalar(next_obs) else env.get_xy(next_obs)}")
            print(f"      - 奖励: {reward}")
            print(f"      - 是否完成: {done}")
            if done:
                print(f"      - 到达目标! 🎉")
            print("-" * 40)
        
        if done:
            # 记录最终位置
            if np.isscalar(next_obs):
                final_x, final_y = env.get_xy(next_obs)
            else:
                final_x, final_y = next_obs
            path.append((final_x, final_y))
            print(f"🎉 成功到达目标！总步数: {step + 1}")
            break
        elif step == max_steps - 1:
            print(f"⚠️  达到最大步数限制 ({max_steps})，未到达目标")
            print(f"   当前位置: ({x}, {y}), 目标位置: {target_location}")
            print(f"   剩余距离: {abs(x - target_location[0]) + abs(y - target_location[1])}")
        
        obs = next_obs
    
    if verbose:
        print("=" * 60)
        print(f"🏁 路径总结:")
        print(f"   - 总步数: {len(path)-1}")
        print(f"   - 路径: {path}")
        print(f"   - 动作序列: {[action_names[a] for a in actions_taken]}")
    
    return path, actions_taken, maze_map, nav_map, target_location

def plot_maze_and_path(path, actions_taken, maze_map, nav_map, target_location, title="Model Path"):
    """绘制迷宫和路径"""
    size = len(nav_map)
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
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
        ax.plot(path_x, path_y, 'r-', linewidth=4, alpha=0.8, label='Model Path')
        
        # 标记起点
        ax.plot(path_x[0], path_y[0], 'bo', markersize=12, label='Start', markeredgecolor='darkblue', markeredgewidth=2)
        
        # 标记终点
        ax.plot(path_x[-1], path_y[-1], 'ro', markersize=12, label='End', markeredgecolor='darkred', markeredgewidth=2)
        
        # 添加方向箭头
        for i in range(len(path) - 1):
            dx = path_x[i+1] - path_x[i]
            dy = path_y[i+1] - path_y[i]
            if dx != 0 or dy != 0:  # 只在有移动时绘制箭头
                ax.arrow(path_x[i], path_y[i], dx*0.3, dy*0.3, 
                        head_width=0.15, head_length=0.15, fc='red', ec='red')
    
    # 设置图形属性
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_aspect('equal')
    ax.invert_yaxis()  # 翻转y轴以匹配数组索引
    ax.set_title(f'{title}\nPath Length: {len(path)-1} steps', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # 添加动作标注
    action_names = ['Right', 'Down', 'Left', 'Up']
    action_text = []
    for i, action in enumerate(actions_taken):
        if i < len(path) - 1:
            action_text.append(f"Step {i+1}: {action_names[action]}")
    
    if action_text:
        action_str = "\n".join(action_text[:8])  # 只显示前8步
        if len(action_text) > 8:
            action_str += f"\n... and {len(action_text)-8} more steps"
        
        ax.text(0.02, 0.98, action_str, transform=ax.transAxes, 
                verticalalignment='top', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))
    
    plt.tight_layout()
    return fig

def test_maze_types(model_path, maze_size=8, wall_types=None, seeds=None, device='cuda', verbose=False, print_maze_tensor=False):
    """测试指定类型的迷宫"""
    if wall_types is None:
        wall_types = ['tunnel', 'blocks:2', 'blocks:4']
    if seeds is None:
        seeds = [0, 1, 2]
    
    print(f"🖥️  使用设备: {device}")
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return
    
    print(f"📁 加载模型: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    # 创建模型实例
    model = BehavioralCloningBFS(maze_size=maze_size)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    # 调试：检查模型权重是否不同
    first_weight = next(iter(model.parameters())).data[0, 0, 0, 0].item()
    print(f"🔍 模型第一个权重值: {first_weight:.8f}")
    
    # 创建输出目录
    output_dir = './visualizations'
    os.makedirs(output_dir, exist_ok=True)
    
    for wall_type in wall_types:
        print(f"\n🏗️  测试迷宫类型: {wall_type}")
        
        for seed in seeds:
            print(f"  种子 {seed}:")
            
            # 创建环境（使用固定起点避免随机性）
            env = Maze(maze_size, wall_type, maze_seed=seed, random_start=False)
            
            # 调试：检查起点和终点位置
            target_x, target_y = env.target_location
            print(f"    终点: ({target_x}, {target_y})")
            
            # 获取路径（这里会重置环境并获取实际起点）
            path, actions, maze_map, nav_map, target = visualize_maze_and_path(
                env, model, device, verbose=verbose, print_maze_tensor=print_maze_tensor)
            
            # 获取实际起点（路径的第一个点）
            actual_start = path[0] if path else (0, 0)
            distance = abs(actual_start[0] - target_x) + abs(actual_start[1] - target_y)
            print(f"    实际起点: {actual_start}, 距离: {distance}")
            
            print(f"    路径长度: {len(path)-1} 步")
            print(f"    动作序列: {actions[:10]}{'...' if len(actions) > 10 else ''}")
            
            # 绘制并保存
            fig = plot_maze_and_path(path, actions, maze_map, nav_map, target, 
                                   f"{maze_size}x{maze_size} {wall_type.title()} Maze (Seed {seed})")
            
            # 保存图片
            output_path = f'{output_dir}/model_path_{maze_size}x{maze_size}_{wall_type}_seed{seed}.png'
            fig.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"    图片保存: {output_path}")
            
            plt.close(fig)

def create_comparison_plot(model_path, maze_size=8, wall_types=None, device='cuda'):
    """创建对比图"""
    if wall_types is None:
        wall_types = ['tunnel', 'blocks:2', 'blocks:4']
    
    # 加载模型
    checkpoint = torch.load(model_path, map_location=device)
    model = BehavioralCloningBFS(maze_size=maze_size)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    # 创建对比图
    fig, axes = plt.subplots(1, len(wall_types), figsize=(6*len(wall_types), 6))
    if len(wall_types) == 1:
        axes = [axes]
    
    for i, wall_type in enumerate(wall_types):
        # 创建环境
        env = Maze(maze_size, wall_type, maze_seed=0)
        path, actions, maze_map, nav_map, target = visualize_maze_and_path(
            env, model, device, verbose=False)
        
        ax = axes[i]
        size = len(nav_map)
        
        # 绘制迷宫
        for x in range(size):
            for y in range(size):
                if nav_map[x][y] == 'x':  # 墙
                    rect = patches.Rectangle((y, x), 1, 1, linewidth=1, 
                                           edgecolor='black', facecolor='black')
                    ax.add_patch(rect)
                elif nav_map[x][y] == 'T':  # 目标
                    rect = patches.Rectangle((y, x), 1, 1, linewidth=1, 
                                           edgecolor='black', facecolor='green')
                    ax.add_patch(rect)
                else:  # 空地
                    rect = patches.Rectangle((y, x), 1, 1, linewidth=1, 
                                           edgecolor='black', facecolor='white')
                    ax.add_patch(rect)
        
        # 绘制路径
        if len(path) > 1:
            path_x = [p[1] + 0.5 for p in path]
            path_y = [p[0] + 0.5 for p in path]
            
            ax.plot(path_x, path_y, 'r-', linewidth=3, alpha=0.8)
            ax.plot(path_x[0], path_y[0], 'bo', markersize=10, label='Start')
            ax.plot(path_x[-1], path_y[-1], 'ro', markersize=10, label='End')
        
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.set_title(f'{wall_type.title()}\n{len(path)-1} steps', fontsize=14)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存对比图
    output_dir = './visualizations'
    os.makedirs(output_dir, exist_ok=True)
    output_path = f'{output_dir}/maze_comparison_{maze_size}x{maze_size}.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"📸 对比图保存: {output_path}")
    
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='可视化迷宫和模型路径')
    parser.add_argument('--model_path', type=str, default='./trained_models/procedure_cloning_final.pt',
                       help='模型文件路径 (默认: ./trained_models/procedure_cloning_final.pt)')
    parser.add_argument('--maze_size', type=int, default=8,
                       help='迷宫大小 (默认: 8)')
    parser.add_argument('--wall_types', nargs='+', default=['tunnel', 'blocks:2', 'blocks:4'],
                       choices=['tunnel', 'blocks:2', 'blocks:4'],
                       help='迷宫类型列表 (默认: tunnel blocks:2 blocks:4)')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2],
                       help='测试种子列表 (默认: 0 1 2)')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='计算设备 (默认: cuda)')
    parser.add_argument('--comparison_only', action='store_true',
                       help='只生成对比图，不生成单独的图片')
    parser.add_argument('--individual_only', action='store_true',
                       help='只生成单独图片，不生成对比图')
    parser.add_argument('--verbose', action='store_true',
                       help='显示详细的模型输入输出信息')
    parser.add_argument('--print_maze_tensor', action='store_true',
                       help='打印完整的迷宫地图张量（输出很多，建议只用于小迷宫）')
    
    args = parser.parse_args()
    
    print("🎨 可视化迷宫和模型路径...")
    print(f"📋 参数设置:")
    print(f"   模型路径: {args.model_path}")
    print(f"   迷宫大小: {args.maze_size}x{args.maze_size}")
    print(f"   迷宫类型: {args.wall_types}")
    print(f"   测试种子: {args.seeds}")
    print(f"   计算设备: {args.device}")
    
    if not args.comparison_only:
        # 测试所有迷宫类型
        test_maze_types(
            model_path=args.model_path,
            maze_size=args.maze_size,
            wall_types=args.wall_types,
            seeds=args.seeds,
            device=args.device,
            verbose=args.verbose,
            print_maze_tensor=args.print_maze_tensor
        )
    
    if not args.individual_only:
        # 创建对比图
        print("\n📊 创建对比图...")
        create_comparison_plot(
            model_path=args.model_path,
            maze_size=args.maze_size,
            wall_types=args.wall_types,
            device=args.device
        )
    
    print("\n✅ 可视化完成！")

if __name__ == "__main__":
    main()
