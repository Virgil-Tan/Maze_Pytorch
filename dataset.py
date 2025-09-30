# Copyright 2020 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import abc
import collections
import numpy as np
import os
import pickle
import torch

from typing import Any, Callable, Iterable, Optional, Sequence, Tuple, Union
from multiprocessing import dummy as multiprocessing
from torch.utils.data import DataLoader, TensorDataset
# 避免循环导入，直接在这里定义PyTorchOnpolicyDataset
class PyTorchOnpolicyDataset:
    def __init__(self, env, policy_fn, episode_step_limit=None):
        self.env = env
        self.policy_fn = policy_fn
        self.episode_step_limit = episode_step_limit
        self.episodes = []
        self.valid_steps = []
        self.env_name = None
        self.seed = None
        self.num_trajectory = None
        self.max_trajectory_length = None
        self.alpha = None
    
    def get_episode(self, batch_size=1):
        # 这里应该实现获取episode的逻辑
        # 为了简化，我们返回空数据
        return [], []
    
    def get_all_episodes(self):
        # 返回所有episodes和valid_steps
        return self.episodes, self.valid_steps
    
    def get_all_steps(self, num_steps=1):
        # 返回所有步骤数据
        # 这里需要实现获取所有步骤的逻辑
        # 为了简化，我们返回空数据
        return []

CONSTRUCTOR_PREFIX = 'dataset-ctr.pkl'
CHECKPOINT_PREFIX = 'dataset-ckpt'


class StepType(object):
  """Defines the type of step (first/mid/last) with some basic utilities."""
  FIRST = 0
  MID = 1
  LAST = 2

  def __init__(self, step_type):
    self._step_type = step_type

  @classmethod
  def is_first(cls, val):
    if isinstance(val, torch.Tensor):
      return torch.eq(val, StepType.FIRST)
    return np.equal(val, StepType.FIRST)

  @classmethod
  def is_mid(cls, val):
    if isinstance(val, torch.Tensor):
      return torch.eq(val, StepType.MID)
    return np.equal(val, StepType.MID)

  @classmethod
  def is_last(cls, val):
    if isinstance(val, torch.Tensor):
      return torch.eq(val, StepType.LAST)
    return np.equal(val, StepType.LAST)


_EnvStep = collections.namedtuple(
    '_EnvStep', ['step_type', 'step_num', 'observation', 'action', 'reward',
                 'discount', 'policy_info', 'env_info', 'other_info'])


class EnvStep(_EnvStep):
  """A tuple containing the relevant information for a single environment step."""

  def is_first(self):
    return StepType.is_first(self.step_type)

  def is_mid(self):
    return StepType.is_mid(self.step_type)

  def is_last(self):
    return StepType.is_last(self.step_type)

  def is_absorbing(self):
    """Checks if step is an absorbing (terminal) step of an episode."""
    if isinstance(self.discount, torch.Tensor):
      return torch.logical_and(
          torch.eq(self.discount, torch.tensor(0, dtype=self.discount.dtype)),
          self.is_last())
    return np.logical_and(
        np.equal(self.discount, 0),
        self.is_last())

  def has_log_probability(self):
    return 'log_probability' in self.policy_info

  def get_log_probability(self):
    if isinstance(self.policy_info, dict):
      if not self.has_log_probability():
        raise ValueError('No log probability in this EnvStep.')
      return self.policy_info['log_probability']
    else:
      if not hasattr(self.policy_info, 'log_probability'):
        raise ValueError('No log probability in this EnvStep.')
      return self.policy_info.log_probability

  def write(self, **kwargs):
    """Creates a new EnvStep with appropriate fields over-written."""
    new_fields = {}
    for field_name in self._fields:
      if field_name in kwargs:
        new_fields[field_name] = kwargs[field_name]
      else:
        new_fields[field_name] = getattr(self, field_name)

    return EnvStep(**new_fields)


def convert_to_timestep(env_step: EnvStep):
  """Converts an EnvStep to a simple timestep representation.

  Args:
    env_step: An instance of EnvStep.

  Returns:
    A dictionary representation of env_step.
  """
  return {
      'step_type': env_step.step_type,
      'reward': env_step.reward,
      'discount': env_step.discount,
      'observation': env_step.observation
  }


class Dataset(object, metaclass=abc.ABCMeta):
  """Abstract class for on or off-policy dataset."""

  @property
  @abc.abstractmethod
  def spec(self) -> EnvStep:
    """Returns the spec (expected shape and type) of steps."""

  @property
  @abc.abstractmethod
  def num_steps(self) -> Union[int, torch.Tensor]:
    """Returns the number of steps in the dataset.

    Following standard convention, this number excludes terminal steps in the
    episodes. The last step in an episode is typically the last observation and
    no action is taken or reward received.
    """
  @property
  @abc.abstractmethod
  def num_total_steps(self) -> Union[int, torch.Tensor]:
    """Returns the total, unfiltered number of steps in the dataset."""

  @property
  @abc.abstractmethod
  def num_episodes(self) -> Union[int, torch.Tensor]:
    """Returns the number of completed episodes in the dataset.

    Returns the number of completed episodes, meaning contiguous sequence of
    steps starting with StepType.FIRST and ending with StepType.LAST.
    """

  @property
  @abc.abstractmethod
  def num_total_episodes(self) -> Union[int, torch.Tensor]:
    """Returns the number of partial or completed episodes in the dataset."""

  @property
  @abc.abstractmethod
  def constructor_args_and_kwargs(self):
    """Returns args and kwargs to construct a new verion of this dataset."""

  @abc.abstractmethod
  def get_step(self, batch_size: Optional[int] = None,
               num_steps: Optional[int] = None) -> EnvStep:
    """Sample a number of steps from the environment.

    Args:
      batch_size: The desired returned batch size. Defaults to None (unbatched).
      num_steps: The number of desired contiguous steps. Defaults to None
        (single step).

    Returns:
      The step or steps collected in a single EnvStep. The elements of the
        EnvStep will have shape [batch_size, num_steps, ...].
    """

  @abc.abstractmethod
  def get_episode(self, batch_size: Optional[int] = None,
                  truncate_episode_at: Optional[int] = None) -> Tuple[
                      EnvStep, Union[np.ndarray, torch.Tensor]]:
    """Performs steps through the environment to yield full episodes.

    Args:
      batch_size: The desired returned batch size. Defaults to None (unbatched).
      truncate_episode_at: If specified, episodes are cut-off after this many
        steps. If left unspecified, episodes are only cut-off when a step is
        encountered with step_type.last() == True.

    Returns:
      env_step: An EnvStep tuple with the steps of all collected episodes
        appropriately batched. That is, if batch_size is unspecified, the
        env_step will have members of shape [T, ...], whereas if multiple
        episodes are collected, the env_step will have members of shape
        [B, T, ...].
      valid_steps: A mask (array or tensor of True/False) that tells which env
        steps are valid; for example, if two episodes are collected and one is
        shorter than the other. If batch_size is unspecified, valid_steps
        will have shape [T], whereas if multiple episodes are collected, it
        will have shape [B, T].
    """

  def save(self, directory, checkpoint=None):
    """Saves this dataset to a directory."""
    args, kwargs = self.constructor_args_and_kwargs
    constructor_info = {
        'type': type(self),
        'args': args,
        'kwargs': kwargs}

    pickle_filename = os.path.join(directory, CONSTRUCTOR_PREFIX)
    checkpoint_filename = os.path.join(directory, CHECKPOINT_PREFIX)

    with open(pickle_filename, 'wb') as f:
      try:
        pickle.dump(constructor_info, f)
      except pickle.PicklingError:
        raise ValueError('Dataset constructor info does not pickle: %s' %
                         constructor_info)

    if checkpoint is None:
      checkpoint = {'dataset': self}

    # Save checkpoint using torch
    torch.save(checkpoint, checkpoint_filename + '.pt')

  @classmethod
  def load(cls, directory):
    """Loads a dataset from a directory."""
    pickle_filename = os.path.join(directory, CONSTRUCTOR_PREFIX)
    # 检查PyTorch格式的检查点
    pytorch_checkpoint = os.path.join(directory, CHECKPOINT_PREFIX + '.pt')
    # 检查TensorFlow格式的检查点
    tf_checkpoint = os.path.join(directory, 'checkpoint')

    if not os.path.exists(pickle_filename):
      raise ValueError('No file with constructor info exists: %s' %
                       pickle_filename)

    with open(pickle_filename, 'rb') as f:
      print(pickle_filename)
      constructor_info = pickle.load(f)

    # 对于PyTorch数据集，直接加载.pt文件
    if constructor_info['type'] == 'PyTorchOnpolicyDataset':
        pytorch_checkpoint = os.path.join(directory, 'dataset.pt')
        if os.path.exists(pytorch_checkpoint):
            checkpoint = torch.load(pytorch_checkpoint, weights_only=False)
            dataset = PyTorchOnpolicyDataset(None, None)  # 创建空实例
            dataset.episodes = checkpoint['episodes']
            dataset.valid_steps = checkpoint['valid_steps']
            dataset.env_name = checkpoint['env_name']
            dataset.seed = checkpoint['seed']
            dataset.num_trajectory = checkpoint['num_trajectory']
            dataset.max_trajectory_length = checkpoint['max_trajectory_length']
            dataset.alpha = checkpoint['alpha']
        else:
            raise ValueError(f'PyTorch checkpoint not found: {pytorch_checkpoint}')
    else:
        dataset = constructor_info['type'](
            *constructor_info['args'],
            **constructor_info['kwargs'])

    # 尝试加载PyTorch格式的检查点
    if os.path.exists(pytorch_checkpoint):
      checkpoint = torch.load(pytorch_checkpoint, weights_only=False)
      # 直接使用checkpoint中的数据，不需要dataset键
      pass
    # TensorFlow格式不再支持，请使用PyTorch格式的数据
    elif os.path.exists(tf_checkpoint):
      raise ValueError('TensorFlow format no longer supported. Please regenerate data in PyTorch format.')
    else:
      raise ValueError('No suitable checkpoint found in %s.' %
                       directory)

    return dataset


class OnpolicyDataset(Dataset, metaclass=abc.ABCMeta):
  """Abstract class for on-policy dataset.

  An on-policy dataset includes an environment and a policy. Whenever a step
  or episode is requested, the environment is sampled directly to provide this
  experience.
  """


class OffpolicyDataset(Dataset, metaclass=abc.ABCMeta):
  """Abstract class for off-policy dataset.

  An off-policy dataset provides steps or episodes randomly sampled from a
  potentially growing storage of experience.
  """

  @abc.abstractmethod
  def add_step(self, env_step: EnvStep):
    """Adds a potentially batched step of experience into the dataset.

    Args:
      env_step: Experience to add to the dataset. Potentially batched.
    """

  @abc.abstractmethod
  def get_all_steps(self, num_steps: Optional[int] = None,
                    limit: Optional[int] = None) -> EnvStep:
    """Gets all the non-terminal steps in the dataset.

    Args:
      num_steps: The number of desired contiguous steps. Defaults to None
        (single step).
      limit: If specified, only return at most this many steps.

    Returns:
      The steps collected in a single EnvStep.
    """

  @abc.abstractmethod
  def get_all_episodes(self, truncate_episode_at: Optional[int] = None,
                       limit: Optional[int] = None) -> Tuple[
                      EnvStep, Union[np.ndarray, torch.Tensor]]:
    """Gets all full or partial episodes in the dataset.

    Args:
      truncate_episode_at: If specified, episodes are cut-off after this many
        steps. If left unspecified, episodes are only cut-off when a step is
        encountered with step_type.last() == True.
      limit: If specified, only return at most this many episodes.

    Returns:
      env_step: An EnvStep tuple with the steps of all collected episodes.
      valid_steps: A mask (array or tensor of True/False) that tells which env
        steps are valid.
    """


def load_2d_datasets(load_dir,
                     train_seeds,
                     test_seeds,
                     batch_size,
                     env_name,
                     num_trajectory,
                     max_trajectory_length,
                     full_sequence=True):
  """Load 2D maze datasets for Procedure Cloning training - 直接处理PyTorch格式"""
  import sys
  import os
  sys.path.append(os.path.dirname(os.path.abspath(__file__)))
  
  from maze import get_vi_sequence, Maze
  
  observations_train = []
  observations_test = []
  maze_maps_train = []
  maze_maps_test = []
  bfs_input_maps_train = []
  bfs_input_maps_test = []
  bfs_output_maps_train = []
  bfs_output_maps_test = []
  
  # 处理所有种子的数据
  for seed in range(train_seeds + test_seeds):
    print(f"处理种子 {seed} 的数据...")
    
    # 创建环境
    name, wall_type = env_name.split('-')
    size = int(name.split(':')[-1])
    env = Maze(size, wall_type, maze_seed=seed)
    
    # 加载数据
    hparam_str = ('{ENV_NAME}_tabular{TAB}_alpha{ALPHA}_seed{SEED}_'
                  'numtraj{NUM_TRAJ}_maxtraj{MAX_TRAJ}').format(
                      ENV_NAME=env_name,
                      TAB=False,
                      ALPHA=1.0,
                      SEED=seed,
                      NUM_TRAJ=num_trajectory,
                      MAX_TRAJ=max_trajectory_length)
    directory = os.path.join(load_dir, hparam_str)
    dataset_path = os.path.join(directory, 'dataset.pt')
    
    if not os.path.exists(dataset_path):
      print(f"警告: 数据文件不存在 {dataset_path}")
      continue
      
    # 加载PyTorch数据
    checkpoint = torch.load(dataset_path, weights_only=False)
    episodes = checkpoint['episodes']
    valid_steps = checkpoint['valid_steps']
    
    print(f"  加载了 {len(episodes)} 个轨迹")
    
    # 选择训练或测试数据
    if seed < train_seeds:
      observations = observations_train
      maze_maps = maze_maps_train
      bfs_input_maps = bfs_input_maps_train
      bfs_output_maps = bfs_output_maps_train
    else:
      observations = observations_test
      maze_maps = maze_maps_test
      bfs_input_maps = bfs_input_maps_test
      bfs_output_maps = bfs_output_maps_test
    
    # 处理每个轨迹
    for episode in episodes:
      # 处理不同类型的episode
      if isinstance(episode, dict):
        # 跳过字典类型的episode（这些是策略信息）
        continue
      elif isinstance(episode, np.ndarray):
        # episode是一个numpy数组，包含[observation, action]
        episode_observations = episode[0]  # 观察数据
        episode_actions = episode[1] if len(episode) > 1 else None  # 动作数据
      else:
        # 其他类型，跳过
        continue
      
      # 获取迷宫地图
      maze_map = env.get_maze_map(stacked=True)
      
      # 处理观察数据
      obs = episode_observations
      
      # 如果obs是标量，需要转换为坐标
      if np.isscalar(obs):
        x, y = env.get_xy(obs)
        obs_coords = (x, y)
      else:
        obs_coords = obs
      
      # 生成BFS序列
      bfs_sequence = get_vi_sequence(env, obs_coords)  # [L, W, W]
      bfs_input_map = env.n_action * torch.ones([env.size, env.size], dtype=torch.long)
      
      if full_sequence:
        # 使用完整序列
        for j in range(bfs_sequence.shape[0]):
          bfs_input_maps.append(bfs_input_map)
          bfs_output_maps.append(torch.from_numpy(bfs_sequence[j]).long())
          # 将标量观察转换为坐标张量
          obs_tensor = torch.tensor(obs_coords, dtype=torch.long)
          observations.append(obs_tensor)
          maze_maps.append(torch.from_numpy(maze_map).float())
          bfs_input_map = torch.from_numpy(bfs_sequence[j])
      else:
        # 只使用最后一个状态
        bfs_input_maps.append(bfs_input_map)
        bfs_output_maps.append(torch.from_numpy(bfs_sequence[-1]).long())
        # 将标量观察转换为坐标张量
        obs_tensor = torch.tensor(obs_coords, dtype=torch.long)
        observations.append(obs_tensor)
        maze_maps.append(torch.from_numpy(maze_map).float())
  
  print(f"训练数据: {len(observations_train)} 个样本")
  print(f"测试数据: {len(observations_test)} 个样本")
  
  # 创建数据集
  train_data = TensorDataset(
      torch.stack(observations_train, axis=0),
      torch.stack(maze_maps_train, axis=0),
      torch.stack(bfs_input_maps_train, axis=0),
      torch.stack(bfs_output_maps_train, axis=0),
  )
  test_data = TensorDataset(
      torch.stack(observations_test, axis=0),
      torch.stack(maze_maps_test, axis=0),
      torch.stack(bfs_input_maps_test, axis=0),
      torch.stack(bfs_output_maps_test, axis=0),
  )
  
  train_loader = DataLoader(
      train_data, 
      batch_size=batch_size, 
      shuffle=True, 
      drop_last=True,
      num_workers=0,  # 避免多进程问题
      pin_memory=False
  )
  test_loader = DataLoader(
      test_data, 
      batch_size=batch_size, 
      shuffle=True, 
      drop_last=True,
      num_workers=0,  # 避免多进程问题
      pin_memory=False
  )
  
  return train_loader, test_loader
