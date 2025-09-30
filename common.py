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
from typing import Callable, Dict, Any, Tuple, Union


def create_py_policy_from_table(probability_table: np.ndarray, 
                                obs_to_index_fn: Callable) -> Tuple[Callable, Dict]:
  """Creates a callable policy function given a table of state to distribution.

  Args:
    probability_table: A NumPy array determining the action distribution.
    obs_to_index_fn: A function mapping environment observation to index in table.

  Returns:
    policy_fn: A function mapping observations to sampled actions and policy info.
    policy_info_spec: A spec that determines the type of objects returned by policy info.
  """
  def policy_fn(observation, 
                dtype=np.int32):
    try:
      state = obs_to_index_fn(observation)
      if state is None:
        state = 0  # Default state
      
      # Check if probability_table is valid
      if probability_table is None or len(probability_table) == 0:
        # Return random action as fallback
        action = np.random.randint(0, 4)
        policy_info = {'log_probability': np.log(0.25), 'distribution': np.array([0.25, 0.25, 0.25, 0.25])}
        return action, policy_info
      
      # Ensure state is within bounds
      state = max(0, min(state, len(probability_table) - 1))
      
      distributions = probability_table[state]
      batched = np.ndim(distributions) > 1
      if not batched:
        distributions = distributions[None, :]

      cum_probs = distributions.cumsum(axis=-1)
      uniform_samples = np.random.rand(len(cum_probs), 1)
      actions = (uniform_samples < cum_probs).argmax(axis=1)
      probs = distributions[np.arange(len(actions)), actions]

      if not batched:
        action = actions[0]
        log_prob = np.log(1e-8 + probs[0])
      else:
        action = actions
        log_prob = np.log(1e-8 + probs)

      policy_info = {'log_probability': log_prob, 'distribution': distributions}
      return action.astype(dtype), policy_info
    except Exception as e:
      print(f"Policy error: {e}")
      # Return random action as fallback
      action = np.random.randint(0, 4)
      policy_info = {'log_probability': np.log(0.25), 'distribution': np.array([0.25, 0.25, 0.25, 0.25])}
      return action, policy_info

  policy_info_spec = {'log_probability': np.float32,
                      'distribution': np.ndarray}
  return policy_fn, policy_info_spec


def create_torch_policy_from_table(probability_table: torch.Tensor, 
                                  obs_to_index_fn: Callable,
                                  return_distribution: bool = False) -> Tuple[Callable, Dict]:
  """Creates a PyTorch policy function given a table of state to distribution.

  Args:
    probability_table: A PyTorch tensor determining the action distribution.
    obs_to_index_fn: A function mapping environment observation to index in table.
    return_distribution: Whether policy_fn should return a distribution. If not,
      returns sampled actions.

  Returns:
    policy_fn: A function mapping observations to sampled actions and policy info.
    policy_info_spec: A spec that determines the type of objects returned by policy info.
  """
  def policy_fn(observation, probability_table=probability_table,
                obs_to_index_fn=obs_to_index_fn,
                return_distribution=return_distribution):
    state = obs_to_index_fn(observation)
    if isinstance(state, np.ndarray):
      state = torch.from_numpy(state)
    
    distributions = probability_table[state]
    batched = len(distributions.shape) > 1
    if not batched:
      distributions = distributions[None, :]

    if return_distribution:
      action = distributions
      log_prob = torch.log(1e-8 + distributions)
    else:
      # Sample actions
      cum_probs = distributions.cumsum(dim=-1)
      uniform_samples = torch.rand(len(cum_probs), 1, device=distributions.device)
      actions = (uniform_samples < cum_probs).argmax(dim=1)
      probs = distributions[torch.arange(len(actions)), actions]
      
      if not batched:
        action = actions[0]
        log_prob = torch.log(1e-8 + probs[0])
      else:
        action = actions
        log_prob = torch.log(1e-8 + probs)

    policy_info = {'log_probability': log_prob}
    if return_distribution:
      policy_info['distribution'] = distributions
    
    return action, policy_info

  policy_info_spec = {'log_probability': torch.float32}
  if return_distribution:
    policy_info_spec['distribution'] = torch.float32
    
  return policy_fn, policy_info_spec


def create_policy_info_spec(log_probability: bool = True, 
                           distribution: bool = False) -> Dict:
  """Creates a policy info spec.
  
  Args:
    log_probability: Whether to include log_probability in spec.
    distribution: Whether to include distribution in spec.
    
  Returns:
    A dictionary specifying the policy info structure.
  """
  spec = {}
  if log_probability:
    spec['log_probability'] = np.float32
  if distribution:
    spec['distribution'] = np.ndarray
  return spec


def normalize_probabilities(probabilities: Union[np.ndarray, torch.Tensor], 
                          epsilon: float = 1e-8) -> Union[np.ndarray, torch.Tensor]:
  """Normalizes probabilities to sum to 1.
  
  Args:
    probabilities: Array or tensor of probabilities.
    epsilon: Small value to avoid division by zero.
    
  Returns:
    Normalized probabilities.
  """
  if isinstance(probabilities, torch.Tensor):
    return probabilities / (probabilities.sum(dim=-1, keepdim=True) + epsilon)
  else:
    return probabilities / (probabilities.sum(axis=-1, keepdims=True) + epsilon)


def sample_action_from_distribution(distribution: Union[np.ndarray, torch.Tensor],
                                  temperature: float = 1.0) -> Union[np.ndarray, torch.Tensor]:
  """Samples an action from a probability distribution.
  
  Args:
    distribution: Probability distribution over actions.
    temperature: Temperature for sampling (higher = more random).
    
  Returns:
    Sampled action indices.
  """
  if isinstance(distribution, torch.Tensor):
    if temperature != 1.0:
      distribution = distribution / temperature
      distribution = torch.softmax(distribution, dim=-1)
    
    cum_probs = distribution.cumsum(dim=-1)
    uniform_samples = torch.rand(len(cum_probs), 1, device=distribution.device)
    return (uniform_samples < cum_probs).argmax(dim=1)
  else:
    if temperature != 1.0:
      distribution = distribution / temperature
      # Softmax
      exp_dist = np.exp(distribution - np.max(distribution, axis=-1, keepdims=True))
      distribution = exp_dist / np.sum(exp_dist, axis=-1, keepdims=True)
    
    cum_probs = distribution.cumsum(axis=-1)
    uniform_samples = np.random.rand(len(cum_probs), 1)
    return (uniform_samples < cum_probs).argmax(axis=1)


def convert_obs_to_tensor(observation: Union[np.ndarray, torch.Tensor], 
                         device: str = 'cpu') -> torch.Tensor:
  """Converts observation to PyTorch tensor.
  
  Args:
    observation: Input observation.
    device: Device to place tensor on.
    
  Returns:
    PyTorch tensor.
  """
  if isinstance(observation, np.ndarray):
    return torch.from_numpy(observation).to(device)
  elif isinstance(observation, torch.Tensor):
    return observation.to(device)
  else:
    return torch.tensor(observation, device=device)


def convert_tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
  """Converts PyTorch tensor to NumPy array.
  
  Args:
    tensor: Input tensor.
    
  Returns:
    NumPy array.
  """
  if isinstance(tensor, torch.Tensor):
    return tensor.detach().cpu().numpy()
  else:
    return tensor