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

import numpy as np
import torch
from typing import Any, Callable, List, Optional, Tuple, Union

from dataset import OnpolicyDataset, EnvStep, StepType


class PyTorchOnpolicyDataset(OnpolicyDataset):
  """On-policy dataset for PyTorch environment and policy."""

  def __init__(self,
               env,
               policy,
               episode_step_limit: Optional[int] = None):
    """Creates the stepper.

    Args:
      env: A Gymnasium environment.
      policy: The behavior policy function.
      episode_step_limit: If specified, episodes are terminated after this many
        steps. Note that this leads to episodes with n+1 observations.
    """
    self._env = env
    self._policy = policy
    self._episode_step_limit = episode_step_limit
    self._reset()

  def _reset(self):
    """Resets the environment and internal state."""
    self._time_step = self._env.reset()
    self._cur_step_num = 0
    self._policy_state = None
    self._policy_info = {}

  def _get_step(self) -> EnvStep:
    """Gets a single step from the environment."""
    if self._time_step is None:
      self._reset()

    # Get action from policy
    observation = self._time_step[0] if isinstance(self._time_step, tuple) else self._time_step
    result = self._policy(observation, self._policy_state)
    
    # Handle different return formats
    if isinstance(result, tuple) and len(result) == 2:
        action, self._policy_info = result
        self._policy_state = None  # Simple policy doesn't use state
    elif isinstance(result, tuple) and len(result) == 3:
        action, self._policy_state, self._policy_info = result
    else:
        action = result
        self._policy_state = None
        self._policy_info = {}

    # Take step in environment
    if isinstance(action, torch.Tensor):
      action = action.item()
    elif isinstance(action, np.ndarray):
      action = action.item()

    next_time_step = self._env.step(action)
    self._cur_step_num += 1

    # Determine step type
    if self._cur_step_num == 1:
      step_type = StepType.FIRST
    elif (self._episode_step_limit and 
          self._cur_step_num >= self._episode_step_limit):
      step_type = StepType.LAST
    else:
      step_type = StepType.MID

    # Handle different environment return formats
    if isinstance(next_time_step, tuple):
      if len(next_time_step) == 5:
        # Gymnasium format: (obs, reward, terminated, truncated, info)
        next_obs, reward, terminated, truncated, info = next_time_step
        done = terminated or truncated
      elif len(next_time_step) == 4:
        # Gym format: (obs, reward, done, info)
        next_obs, reward, done, info = next_time_step
        terminated = done
        truncated = False
      else:
        raise ValueError(f"Unexpected environment return format: {len(next_time_step)} values")
    else:
      # Object format
      next_obs = next_time_step.observation
      reward = next_time_step.reward
      if hasattr(next_time_step, 'terminated') and hasattr(next_time_step, 'truncated'):
        # Gymnasium object
        terminated = next_time_step.terminated
        truncated = next_time_step.truncated
        done = terminated or truncated
      else:
        # Gym object
        done = next_time_step.done
        terminated = done
        truncated = False
      info = next_time_step.info if hasattr(next_time_step, 'info') else {}

    if done:
      step_type = StepType.LAST
      self._time_step = None
    else:
      self._time_step = next_time_step

    # Create discount
    discount = 0.0 if done else 1.0

    step = EnvStep(
        step_type=step_type,
        step_num=self._cur_step_num - 1,
        observation=observation,
        action=action,
        reward=reward,
        discount=discount,
        policy_info=self._policy_info,
        env_info=info,
        other_info={}
    )

    return step

  def get_step(self, batch_size: Optional[int] = None,
               num_steps: Optional[int] = None) -> EnvStep:
    """Sample a number of steps from the environment."""
    if batch_size is not None and batch_size != 1:
      raise ValueError('Batch size must be 1 or None for on-policy dataset.')

    if num_steps is None:
      num_steps = 1

    steps = []
    for _ in range(num_steps):
      step = self._get_step()
      steps.append(step)

    # Combine steps into single EnvStep
    if num_steps == 1:
      return steps[0]
    else:
      # Stack all fields
      return EnvStep(
          step_type=np.array([s.step_type for s in steps]),
          step_num=np.array([s.step_num for s in steps]),
          observation=np.array([s.observation for s in steps]),
          action=np.array([s.action for s in steps]),
          reward=np.array([s.reward for s in steps]),
          discount=np.array([s.discount for s in steps]),
          policy_info={k: np.array([s.policy_info[k] for s in steps]) 
                      for k in steps[0].policy_info.keys()},
          env_info=[s.env_info for s in steps],
          other_info=[s.other_info for s in steps]
      )

  def get_episode(self, batch_size: Optional[int] = None,
                  truncate_episode_at: Optional[int] = None) -> Tuple[EnvStep, np.ndarray]:
    """Performs steps through the environment to yield full episodes."""
    if batch_size is not None and batch_size != 1:
      raise ValueError('Batch size must be 1 or None for on-policy dataset.')

    episode_limit = truncate_episode_at or self._episode_step_limit

    steps = []
    valid_steps = []
    
    # Reset environment
    self._reset()
    
    step_count = 0
    while True:
      step = self._get_step()
      steps.append(step)
      valid_steps.append(True)
      step_count += 1

      if step.is_last():
        break
        
      if episode_limit and step_count >= episode_limit:
        # Truncate episode
        break

    if not steps:
      raise ValueError('No steps collected.')

    # Combine steps into single EnvStep
    episode = EnvStep(
        step_type=np.array([s.step_type for s in steps]),
        step_num=np.array([s.step_num for s in steps]),
        observation=np.array([s.observation for s in steps]),
        action=np.array([s.action for s in steps]),
        reward=np.array([s.reward for s in steps]),
        discount=np.array([s.discount for s in steps]),
        policy_info={k: np.array([s.policy_info[k] for s in steps]) 
                    for k in steps[0].policy_info.keys()},
        env_info=[s.env_info for s in steps],
        other_info=[s.other_info for s in steps]
    )

    valid_steps = np.array(valid_steps)
    return episode, valid_steps

  @property
  def spec(self) -> EnvStep:
    """Returns the spec (expected shape and type) of steps."""
    # Return a dummy spec
    dummy_step = EnvStep(
        step_type=StepType.FIRST,
        step_num=0,
        observation=self._env.observation_space.sample(),
        action=self._env.action_space.sample(),
        reward=0.0,
        discount=1.0,
        policy_info={'log_probability': 0.0},
        env_info={},
        other_info={}
    )
    return dummy_step

  @property
  def num_steps(self) -> int:
    """Returns the number of steps in the dataset."""
    return 0  # On-policy dataset doesn't store steps

  @property
  def num_total_steps(self) -> int:
    """Returns the total, unfiltered number of steps in the dataset."""
    return 0

  @property
  def num_episodes(self) -> int:
    """Returns the number of completed episodes in the dataset."""
    return 0

  @property
  def num_total_episodes(self) -> int:
    """Returns the number of partial or completed episodes in the dataset."""
    return 0

  @property
  def constructor_args_and_kwargs(self):
    """Returns args and kwargs to construct a new version of this dataset."""
    return [], {'env': self._env, 'policy': self._policy, 
                'episode_step_limit': self._episode_step_limit}


class PyTorchDataset(torch.utils.data.Dataset):
  """PyTorch Dataset wrapper for trajectory data."""
  
  def __init__(self, episodes: List[EnvStep], valid_steps: List[np.ndarray]):
    """Initialize dataset with episodes.
    
    Args:
      episodes: List of episode data
      valid_steps: List of valid step masks
    """
    self.episodes = episodes
    self.valid_steps = valid_steps
    
    # Flatten all steps
    self.steps = []
    for episode, valid in zip(episodes, valid_steps):
      for i, is_valid in enumerate(valid):
        if is_valid:
          step = EnvStep(
              step_type=episode.step_type[i],
              step_num=episode.step_num[i],
              observation=episode.observation[i],
              action=episode.action[i],
              reward=episode.reward[i],
              discount=episode.discount[i],
              policy_info={k: episode.policy_info[k][i] for k in episode.policy_info.keys()},
              env_info=episode.env_info[i],
              other_info=episode.other_info[i]
          )
          self.steps.append(step)
  
  def __len__(self):
    return len(self.steps)
  
  def __getitem__(self, idx):
    step = self.steps[idx]
    return {
        'observation': torch.from_numpy(step.observation).float(),
        'action': torch.tensor(step.action, dtype=torch.long),
        'reward': torch.tensor(step.reward, dtype=torch.float),
        'next_observation': torch.from_numpy(step.observation).float(),  # Same as observation for single step
        'done': torch.tensor(step.discount == 0.0, dtype=torch.bool),
        'policy_info': step.policy_info
    }


def create_data_loader(dataset: PyTorchDataset, 
                      batch_size: int = 32, 
                      shuffle: bool = True,
                      num_workers: int = 0) -> torch.utils.data.DataLoader:
  """Create a PyTorch DataLoader from dataset.
  
  Args:
    dataset: PyTorch dataset
    batch_size: Batch size
    shuffle: Whether to shuffle data
    num_workers: Number of worker processes
    
  Returns:
    DataLoader instance
  """
  return torch.utils.data.DataLoader(
      dataset, 
      batch_size=batch_size, 
      shuffle=shuffle, 
      num_workers=num_workers,
      collate_fn=lambda x: {
          'observation': torch.stack([item['observation'] for item in x]),
          'action': torch.stack([item['action'] for item in x]),
          'reward': torch.stack([item['reward'] for item in x]),
          'next_observation': torch.stack([item['next_observation'] for item in x]),
          'done': torch.stack([item['done'] for item in x]),
          'policy_info': [item['policy_info'] for item in x]
      }
  )
