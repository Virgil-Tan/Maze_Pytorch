# PyTorch Procedure Cloning

基于PyTorch的Procedure Cloning实现，完全复刻原始TensorFlow项目的逻辑。

## 📁 项目结构

### 🔧 核心实现文件
- `navigation.py` - 基础导航环境类
- `maze.py` - 迷宫环境实现
- `common.py` - 策略函数工具
- `dataset.py` - 数据集合抽象类
- `pytorch_dataset.py` - PyTorch数据集实现
- `procedure_cloning_model.py` - Procedure Cloning模型架构
- `original_bfs_data_loader.py` - 使用原始迷宫环境的数据加载器

### 🚀 训练脚本
- `train_procedure_cloning.py` - 主训练脚本
- `run_procedure_cloning.sh` - 运行Procedure Cloning训练
- `run_original_training.sh` - 使用原始迷宫环境的训练

### ⚙️ 安装和配置
- `install_gpu.sh` - 安装PyTorch GPU版本和依赖
- `requirements.txt` - Python依赖包列表

## 🎯 快速开始

### 1. 安装依赖
```bash
bash install_gpu.sh
```

### 2. 训练Procedure Cloning模型
```bash
# 使用原始迷宫环境训练（推荐）
bash run_original_training.sh

# 或使用简化版本
bash run_procedure_cloning.sh
```

## 🧠 核心概念

**Procedure Cloning** 是一种模仿学习技术，它学习专家的推理过程（如BFS搜索）而不是仅仅模仿动作。

- **专家策略**: 使用BFS算法生成最优路径
- **模型架构**: CNN-based模型，输入迷宫地图和BFS状态，预测下一个BFS状态
- **训练目标**: 学习BFS推理序列，而不是直接的状态-动作映射

## 📊 数据格式

- **迷宫地图**: `(H, W, 2)` - 通道0是墙壁，通道1是目标位置
- **BFS输入**: `(H, W)` - 当前BFS搜索状态
- **BFS输出**: `(H, W)` - 下一个BFS搜索状态
- **编码**: 坐标和动作被编码为单个整数值 `encoded = n_action * tabular_obs + action`

## 🔍 关键特性

- ✅ 完全移除TensorFlow依赖
- ✅ 使用原始dice_rl迷宫环境
- ✅ 支持GPU训练
- ✅ 严格遵循原始项目逻辑
- ✅ 包含完整的BFS序列生成