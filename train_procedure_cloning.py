#!/usr/bin/env python3
"""
完全按照原始TensorFlow项目实现的Procedure Cloning训练脚本
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from procedure_cloning_model import BehavioralCloningBFS
from dataset import load_2d_datasets
from maze import Maze
from navigation import get_navigation_policy

def evaluate_model(model, env, num_episodes=20, max_steps=100, device='cuda'):
    """评估模型性能"""
    model.eval()
    total_returns = 0.0
    success_count = 0
    
    with torch.no_grad():
        for episode in range(num_episodes):
            obs = env.reset()
            episode_return = 0.0
            
            for step in range(max_steps):
                # 获取迷宫地图
                maze_map = env.get_maze_map(stacked=True)
                
                # 将numpy标量转换为坐标，然后转换为PyTorch张量
                if np.isscalar(obs):
                    x, y = env.get_xy(obs)
                    obs_tensor = torch.tensor([x, y], dtype=torch.long).to(device)
                else:
                    obs_tensor = torch.tensor(obs, dtype=torch.long).to(device)
                
                maze_map_tensor = torch.from_numpy(maze_map).float().to(device)
                
                # 模型推理
                action = model.act(obs_tensor, maze_map_tensor, device=device)
                
                # 执行动作
                next_obs, reward, done, info = env.step(action)
                episode_return += reward
                
                if done:
                    success_count += 1
                    break
                
                obs = next_obs
            
            total_returns += episode_return
    
    avg_return = total_returns / num_episodes
    success_rate = success_count / num_episodes
    
    return avg_return, success_rate

def train_procedure_cloning(env_name="maze:8-tunnel",
                          train_seeds=10,
                          test_seeds=5,
                          num_trajectory=4,
                          batch_size=64,
                          max_trajectory_length=100,
                          learning_rate=5e-4,
                          num_epochs=500,
                          eval_frequency=10,
                          save_dir="./trained_models",
                          device='cuda'):
    """训练Procedure Cloning模型"""
    
    print(f"开始训练Procedure Cloning...")
    print(f"环境: {env_name}")
    print(f"训练种子: {train_seeds}, 测试种子: {test_seeds}")
    print(f"轨迹数量: {num_trajectory}")
    print(f"批次大小: {batch_size}")
    print(f"学习率: {learning_rate}")
    print(f"训练轮数: {num_epochs}")
    print(f"设备: {device}")
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建数据加载器
    print("创建数据加载器...")
    train_loader, test_loader = load_2d_datasets(
        load_dir="/home/tzx/gitOSPro/google-research/procedure_cloning/pytorchMaze/data",
        train_seeds=train_seeds,
        test_seeds=test_seeds,
        batch_size=batch_size,
        env_name=env_name,
        num_trajectory=num_trajectory,
        max_trajectory_length=max_trajectory_length,
        full_sequence=True
    )
    
    print(f"训练数据: {len(train_loader)} 个批次")
    print(f"测试数据: {len(test_loader)} 个批次")
    
    # 创建模型
    print("创建模型...")
    # 从env_name解析迷宫大小，如果没有指定则使用maze_size参数
    if 'maze:' in env_name:
        size = int(env_name.split(':')[1].split('-')[0])
    else:
        size = 8  # 默认值
    
    model = BehavioralCloningBFS(
        maze_size=size,
        num_actions=4,
        encode_dim=256,
        learning_rate=learning_rate
    ).to(device)
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters())}")
    
    # 创建环境用于评估
    name, wall_type = env_name.split('-')
    size = int(name.split(':')[-1])
    eval_env = Maze(size, wall_type, maze_seed=42, random_start=True)
    
    # 训练循环
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []
    eval_returns = []
    eval_success_rates = []
    
    print("开始训练...")
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        epoch_train_acc = 0.0
        num_batches = 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch in train_pbar:
            observations, maze_maps, bfs_input_maps, bfs_output_maps = batch
            observations = observations.to(device)
            maze_maps = maze_maps.to(device)
            bfs_input_maps = bfs_input_maps.to(device)
            bfs_output_maps = bfs_output_maps.to(device)
            
            # 训练步骤
            train_metrics = model.train_step(observations, maze_maps, bfs_input_maps, bfs_output_maps)
            
            epoch_train_loss += train_metrics['loss']
            epoch_train_acc += train_metrics['acc']
            num_batches += 1
            
            # 更新进度条
            train_pbar.set_postfix({
                'Loss': f"{train_metrics['loss']:.4f}",
                'Acc': f"{train_metrics['acc']:.4f}"
            })
        
        avg_train_loss = epoch_train_loss / num_batches
        avg_train_acc = epoch_train_acc / num_batches
        
        # 测试阶段
        model.eval()
        epoch_test_loss = 0.0
        epoch_test_acc = 0.0
        num_test_batches = 0
        
        with torch.no_grad():
            for batch in test_loader:
                observations, maze_maps, bfs_input_maps, bfs_output_maps = batch
                observations = observations.to(device)
                maze_maps = maze_maps.to(device)
                bfs_input_maps = bfs_input_maps.to(device)
                bfs_output_maps = bfs_output_maps.to(device)
                
                loss, acc = model.compute_loss(observations, maze_maps, bfs_input_maps, bfs_output_maps)
                
                epoch_test_loss += loss.item()
                epoch_test_acc += acc.item()
                num_test_batches += 1
        
        avg_test_loss = epoch_test_loss / num_test_batches
        avg_test_acc = epoch_test_acc / num_test_batches
        
        # 记录指标
        train_losses.append(avg_train_loss)
        train_accs.append(avg_train_acc)
        test_losses.append(avg_test_loss)
        test_accs.append(avg_test_acc)
        
        # 评估模型
        if (epoch + 1) % eval_frequency == 0:
            print(f"\n评估模型 (Epoch {epoch+1})...")
            avg_return, success_rate = evaluate_model(model, eval_env, device=device)
            eval_returns.append(avg_return)
            eval_success_rates.append(success_rate)
            
            print(f"平均回报: {avg_return:.4f}")
            print(f"成功率: {success_rate:.4f}")
        
        # 打印进度
        print(f"Epoch {epoch+1}/{num_epochs}:")
        print(f"  训练损失: {avg_train_loss:.4f}, 训练准确率: {avg_train_acc:.4f}")
        print(f"  测试损失: {avg_test_loss:.4f}, 测试准确率: {avg_test_acc:.4f}")
        
        # 保存模型
        if (epoch + 1) % eval_frequency == 0:
            model_path = os.path.join(save_dir, f"procedure_cloning_epoch_{epoch+1}.pt")
            model.save_weights(model_path)
            print(f"模型已保存到: {model_path}")
    
    # 保存最终模型
    final_model_path = os.path.join(save_dir, "procedure_cloning_final.pt")
    model.save_weights(final_model_path)
    print(f"最终模型已保存到: {final_model_path}")
    
    # 绘制训练曲线
    plot_training_curves(train_losses, train_accs, test_losses, test_accs, 
                        eval_returns, eval_success_rates, save_dir)
    
    return model, train_losses, test_losses, eval_returns, eval_success_rates

def plot_training_curves(train_losses, train_accs, test_losses, test_accs,
                        eval_returns, eval_success_rates, save_dir):
    """绘制训练曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 损失曲线
    axes[0, 0].plot(train_losses, label='Train Loss')
    axes[0, 0].plot(test_losses, label='Test Loss')
    axes[0, 0].set_title('Training and Test Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 准确率曲线
    axes[0, 1].plot(train_accs, label='Train Accuracy')
    axes[0, 1].plot(test_accs, label='Test Accuracy')
    axes[0, 1].set_title('Training and Test Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 评估回报
    eval_epochs = list(range(10, len(train_losses) + 1, 10))
    if len(eval_returns) > 0:
        axes[1, 0].plot(eval_epochs[:len(eval_returns)], eval_returns, 'o-', label='Average Return')
        axes[1, 0].set_title('Evaluation Returns')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Average Return')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # 成功率
    if len(eval_success_rates) > 0:
        axes[1, 1].plot(eval_epochs[:len(eval_success_rates)], eval_success_rates, 'o-', label='Success Rate')
        axes[1, 1].set_title('Evaluation Success Rate')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Success Rate')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"训练曲线已保存到: {plot_path}")

def main():
    parser = argparse.ArgumentParser(description='Train Procedure Cloning')
    parser.add_argument('--env_name', type=str, default='maze:8-tunnel',
                       help='Environment name')
    parser.add_argument('--maze_size', type=int, default=8,
                       help='Maze size (8, 16, 32, etc.)')
    parser.add_argument('--wall_type', type=str, default='tunnel',
                       choices=['tunnel', 'blocks:2', 'blocks:4'],
                       help='Maze wall type')
    parser.add_argument('--train_seeds', type=int, default=5,
                       help='Number of training seeds')
    parser.add_argument('--test_seeds', type=int, default=2,
                       help='Number of test seeds')
    parser.add_argument('--num_trajectory', type=int, default=4,
                       help='Number of trajectories per seed')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--max_trajectory_length', type=int, default=100,
                       help='Maximum trajectory length')
    parser.add_argument('--learning_rate', type=float, default=5e-4,
                       help='Learning rate')
    parser.add_argument('--num_epochs', type=int, default=500,
                       help='Number of training epochs')
    parser.add_argument('--eval_frequency', type=int, default=10,
                       help='Evaluation frequency')
    parser.add_argument('--save_dir', type=str, default='./trained_models',
                       help='Directory to save models')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 检查设备
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA不可用，使用CPU")
        args.device = 'cpu'
    
    # 构建环境名称
    env_name = f"maze:{args.maze_size}-{args.wall_type}"
    
    # 训练模型
    model, train_losses, test_losses, eval_returns, eval_success_rates = train_procedure_cloning(
        env_name=env_name,
        train_seeds=args.train_seeds,
        test_seeds=args.test_seeds,
        num_trajectory=args.num_trajectory,
        batch_size=args.batch_size,
        max_trajectory_length=args.max_trajectory_length,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        eval_frequency=args.eval_frequency,
        save_dir=args.save_dir,
        device=args.device
    )
    
    print("训练完成!")
    print(f"最终训练损失: {train_losses[-1]:.4f}")
    print(f"最终测试损失: {test_losses[-1]:.4f}")
    if len(eval_success_rates) > 0:
        print(f"最终成功率: {eval_success_rates[-1]:.4f}")

if __name__ == "__main__":
    main()



