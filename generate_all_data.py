#!/usr/bin/env python3
"""
为所有种子生成训练数据 - 完全按照原项目逻辑
"""

import os
import sys
import torch
import pickle
import argparse

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from maze import Maze
from navigation import get_navigation_policy
from pytorch_dataset import PyTorchOnpolicyDataset

def generate_data_for_seed(seed, size=8, wall_type="tunnel", num_trajectory=4, max_trajectory_length=100, alpha=1.0):
    """为单个种子生成数据 - 完全按照原项目逻辑"""
    print(f"\n🌱 为种子 {seed} 生成数据...")
    
    # 创建环境
    env = Maze(size, wall_type, maze_seed=seed)
    print(f"   ✅ 迷宫环境创建成功: {size}x{size}, 类型: {wall_type}")
    
    # 获取导航策略
    policy_fn, policy_info_spec = get_navigation_policy(env, epsilon_explore=1 - alpha)
    print(f"   ✅ 导航策略获取成功")
    
    # 创建数据集
    dataset = PyTorchOnpolicyDataset(env, policy_fn, episode_step_limit=max_trajectory_length)
    print(f"   ✅ PyTorch数据集创建成功")
    
    # 收集轨迹数据 - 适应PyTorch数据集的限制
    print(f"   🎯 收集轨迹数据...")
    all_episodes = []
    all_valid_steps = []
    
    # PyTorch数据集只支持batch_size=1，所以逐个收集轨迹
    for episode_idx in range(num_trajectory):
        print(f"      收集轨迹 {episode_idx + 1}/{num_trajectory}...")
        episodes, valid_steps = dataset.get_episode(batch_size=1)
        all_episodes.extend(episodes)
        all_valid_steps.extend(valid_steps)
        print(f"      ✅ 轨迹 {episode_idx + 1} 收集完成")
    
    print(f"   ✅ 总共收集了 {len(all_episodes)} 个轨迹")
    
    # 创建数据集目录 - 按照原项目的命名规则
    env_name = f"maze:{size}-{wall_type}"
    hparam_str = f"{env_name}_tabularFalse_alpha{alpha}_seed{seed}_numtraj{num_trajectory}_maxtraj{max_trajectory_length}"
    dataset_dir = os.path.join("/home/tzx/gitOSPro/google-research/procedure_cloning/pytorchMaze/data", hparam_str)
    os.makedirs(dataset_dir, exist_ok=True)
    
    # 保存PyTorch数据
    dataset_path = os.path.join(dataset_dir, 'dataset.pt')
    torch.save({
        'episodes': all_episodes,
        'valid_steps': all_valid_steps
    }, dataset_path)
    
    # 保存构造函数信息 - 按照原项目的格式
    constructor_info = {
        'env_name': env_name,
        'seed': seed,
        'num_trajectory': num_trajectory,
        'max_trajectory_length': max_trajectory_length,
        'alpha': alpha,
        'tabular_obs': False
    }
    ctr_path = os.path.join(dataset_dir, 'dataset-ctr.pkl')
    with open(ctr_path, 'wb') as f:
        pickle.dump(constructor_info, f)
    
    print(f"   💾 数据集保存到: {dataset_dir}")
    print(f"   ✅ 种子 {seed} 数据生成完成")
    
    return dataset_dir

def main():
    """生成所有种子的数据"""
    parser = argparse.ArgumentParser(description='生成训练数据')
    parser.add_argument('--maze_size', type=int, default=8, help='迷宫大小 (默认: 8)')
    parser.add_argument('--wall_type', type=str, default='tunnel', 
                       choices=['tunnel', 'blocks:2', 'blocks:4'], 
                       help='迷宫类型 (默认: tunnel)')
    parser.add_argument('--train_seeds', type=int, default=10, help='训练种子数量 (默认: 10)')
    parser.add_argument('--test_seeds', type=int, default=5, help='测试种子数量 (默认: 5)')
    parser.add_argument('--num_trajectory', type=int, default=4, help='每个种子轨迹数 (默认: 4)')
    parser.add_argument('--max_trajectory_length', type=int, default=100, help='最大轨迹长度 (默认: 100)')
    parser.add_argument('--alpha', type=float, default=1.0, help='策略参数 (默认: 1.0)')
    
    args = parser.parse_args()
    
    print("🚀 为所有种子生成训练数据")
    print("=" * 80)
    print(f"📊 生成参数:")
    print(f"   迷宫大小: {args.maze_size}x{args.maze_size}")
    print(f"   迷宫类型: {args.wall_type}")
    print(f"   训练种子: {args.train_seeds}")
    print(f"   测试种子: {args.test_seeds}")
    print(f"   轨迹数量: {args.num_trajectory}")
    print(f"   最大轨迹长度: {args.max_trajectory_length}")
    print(f"   策略参数: {args.alpha}")
    
    # 生成训练数据
    print(f"\n🎯 生成训练数据...")
    for seed in range(args.train_seeds):
        generate_data_for_seed(seed, args.maze_size, args.wall_type, 
                             args.num_trajectory, args.max_trajectory_length, args.alpha)
    
    # 生成测试数据
    print(f"\n🎯 生成测试数据...")
    for seed in range(args.train_seeds, args.train_seeds + args.test_seeds):
        generate_data_for_seed(seed, args.maze_size, args.wall_type, 
                             args.num_trajectory, args.max_trajectory_length, args.alpha)
    
    print("\n✅ 所有数据生成完成！")

if __name__ == "__main__":
    main()
