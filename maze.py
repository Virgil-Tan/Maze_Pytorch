"""Env with random maze layouts."""

import gymnasium as gym
import numpy as np

from gymnasium import spaces
from gymnasium.utils import seeding

from typing import Optional, Tuple, List, Dict, Any
from navigation import Navigation


class Maze(Navigation):
  """A subclass of Navigation with randomly generated maze layout.

  The ASCII representation of the mazes include the following objects:

  - `<SPACE>`: empty
  - `x`: wall
  - `S`: the start location (optional)
  - `T`: the target location.
  """
  KEY_EMPTY = 0
  KEY_WALL = 1
  KEY_TARGET = 2
  KEY_START = 3
  ASCII_MAP = {
      KEY_EMPTY: ' ',
      KEY_WALL: 'x',
      KEY_TARGET: 'T',
      KEY_START: 'S',
  }

  def __init__(self, size, wall_type, maze_seed=0, random_start=True):
    self._size = size
    self._random_start = random_start
    self._maze = self.generate_maze(size, maze_seed, wall_type)
    self._num_maze_keys = len(Maze.ASCII_MAP.keys())
    nav_map = self.maze_to_ascii(self._maze)
    super(Maze, self).__init__(
        nav_map,
        tabular_obs=True,
        done_fn=lambda x, y, tx, ty: x == tx and y == ty)

  @property
  def num_maze_keys(self):
    return self._num_maze_keys

  @property
  def size(self):
    return self._size

  def get_maze_map(self, stacked=True):
    if not stacked:
      return self._maze.copy()
    wall = self._maze.copy()
    target_x, target_y = self.target_location
    assert wall[target_x][target_y] == Maze.KEY_TARGET
    wall[target_x][target_y] = 0
    target = np.zeros((self._size, self._size))
    target[target_x][target_y] = 1
    if not self._random_start:
      assert wall[self._start_x][self._start_y] == Maze.KEY_START
      wall[self._start_x][self._start_y] = 0
    return np.stack([wall, target], axis=-1)

  def generate_maze(self, size, seed, wall_type):
    rng, _ = seeding.np_random(seed)
    maze = np.full((size, size), fill_value=Maze.KEY_EMPTY, dtype=int)

    if wall_type == 'none':
      maze[[0, -1], :] = Maze.KEY_WALL
      maze[:, [0, -1]] = Maze.KEY_WALL
    elif wall_type == 'tunnel':
      self.sample_wall(maze, rng)
    elif wall_type.startswith('blocks:'):
      maze[[0, -1], :] = Maze.KEY_WALL
      maze[:, [0, -1]] = Maze.KEY_WALL
      self.sample_blocks(maze, rng, int(wall_type.split(':')[-1]))
    else:
      raise ValueError('Unknown wall type: %s' % wall_type)

    # 找到最远的两个位置作为起点和终点
    loc_start, loc_target = self.find_farthest_locations(maze, rng)
    
    # 设置目标位置
    maze[loc_target] = Maze.KEY_TARGET
    
    # 设置起点位置（如果不是随机起点）
    if not self._random_start:
      maze[loc_start] = Maze.KEY_START
      self._start_x, self._start_y = loc_start

    return maze

  def sample_blocks(self, maze, rng, num_blocks):
    """Sample single-block 'wall' or 'obstacles'."""
    for _ in range(num_blocks):
      loc = self.sample_location(maze, rng)
      maze[loc] = Maze.KEY_WALL

  def sample_wall(self,
                  maze,
                  rng,
                  shortcut_prob=0.1,
                  inner_wall_thickness=1,
                  outer_wall_thickness=1,
                  corridor_thickness=2):
    room = maze

    # step 1: fill everything as wall
    room[:] = Maze.KEY_WALL

    # step 2: prepare
    # we move two pixels at a time, because the walls are also occupying pixels
    delta = inner_wall_thickness + corridor_thickness
    dx = [delta, -delta, 0, 0]
    dy = [0, 0, delta, -delta]

    def get_loc_type(y, x):
      # remember there is a outside wall of 1 pixel surrounding the room
      if (y < outer_wall_thickness or
          y + corridor_thickness - 1 >= room.shape[0] - outer_wall_thickness):
        return 'invalid'
      if (x < outer_wall_thickness or
          x + corridor_thickness - 1 >= room.shape[1] - outer_wall_thickness):
        return 'invalid'
      # already visited
      if room[y, x] == Maze.KEY_EMPTY:
        return 'occupied'
      return 'valid'

    def connect_pixel(y, x, ny, nx):
      pixel = Maze.KEY_EMPTY
      if ny == y:
        room[y:y + corridor_thickness,
             min(x, nx):max(x, nx) + corridor_thickness] = pixel
      else:
        room[min(y, ny):max(y, ny) + corridor_thickness,
             x:x + corridor_thickness] = pixel

    def carve_passage_from(y, x):
      room[y, x] = Maze.KEY_EMPTY
      for direction in rng.permutation(len(dx)):
        ny = y + dy[direction]
        nx = x + dx[direction]

        loc_type = get_loc_type(ny, nx)
        if loc_type == 'invalid':
          continue
        elif loc_type == 'valid':
          connect_pixel(y, x, ny, nx)
          # recursion
          carve_passage_from(ny, nx)
        else:
          # occupied
          # we create shortcut with some probability, this is because
          # we do not want to restrict to only one feasible path.
          if rng.random() < shortcut_prob:
            connect_pixel(y, x, ny, nx)

    carve_passage_from(outer_wall_thickness, outer_wall_thickness)

  def sample_location(self, maze, rng):
    for _ in range(1000):
      x, y = rng.integers(low=1, high=self._size, size=2)
      if maze[x, y] == Maze.KEY_EMPTY:
        return (x, y)
    raise ValueError('Cannot sample empty location, make maze bigger?')
  
  def find_farthest_locations(self, maze, rng, num_locations=2):
    """找到迷宫中最远的两个空位置"""
    # 收集所有空位置
    empty_locations = []
    for x in range(1, self._size):
      for y in range(1, self._size):
        if maze[x, y] == Maze.KEY_EMPTY:
          empty_locations.append((x, y))
    
    if len(empty_locations) < 2:
      # 如果没有足够的空位置，使用随机选择
      return self.sample_location(maze, rng), self.sample_location(maze, rng)
    
    # 如果位置太多，随机选择一部分来减少计算量
    if len(empty_locations) > 100:
      selected_indices = rng.choice(len(empty_locations), size=100, replace=False)
      empty_locations = [empty_locations[i] for i in selected_indices]
    
    max_distance = 0
    best_pair = None
    
    # 尝试所有可能的配对，找到距离最远的
    for i in range(len(empty_locations)):
      for j in range(i + 1, len(empty_locations)):
        loc1, loc2 = empty_locations[i], empty_locations[j]
        distance = abs(loc1[0] - loc2[0]) + abs(loc1[1] - loc2[1])  # 曼哈顿距离
        if distance > max_distance:
          max_distance = distance
          best_pair = (loc1, loc2)
    
    if best_pair is None:
      # 如果没找到合适的配对，使用随机选择
      return self.sample_location(maze, rng), self.sample_location(maze, rng)
    
    return best_pair

  @staticmethod
  def key_to_ascii(key):
    if key in Maze.ASCII_MAP:
      return Maze.ASCII_MAP[key]
    assert (key >= Maze.KEY_OBJ and key < Maze.KEY_OBJ + Maze.MAX_OBJ_TYPES)
    return chr(ord('1') + key - Maze.KEY_OBJ)

  def maze_to_ascii(self, maze):
    return [[Maze.key_to_ascii(x) for x in row] for row in maze]

  def tabular_obs_action(self, status_obs, action, include_maze_layout=False):
    tabular_obs = self.get_tabular_obs(status_obs)
    multiplier = self._n_action
    if include_maze_layout:
      multiplier += self._num_maze_keys
    return multiplier * tabular_obs + action


def get_value_map(env):
  """Returns [W, W, A] one-hot VI actions."""
  target_location = env.target_location
  nav_map = env.nav_map
  current_points = [target_location]
  chosen_actions = {target_location: 0}
  visited_points = {target_location: True}

  while current_points:
    next_points = []
    for point_x, point_y in current_points:
      for (action, (next_point_x,
                    next_point_y)) in [(0, (point_x - 1, point_y)),
                                       (1, (point_x, point_y - 1)),
                                       (2, (point_x + 1, point_y)),
                                       (3, (point_x, point_y + 1))]:

        if (next_point_x, next_point_y) in visited_points:
          continue

        if not (next_point_x >= 0 and next_point_y >= 0 and
                next_point_x < len(nav_map) and
                next_point_y < len(nav_map[next_point_x])):
          continue

        if nav_map[next_point_x][next_point_y] == 'x':
          continue

        next_points.append((next_point_x, next_point_y))
        visited_points[(next_point_x, next_point_y)] = True
        chosen_actions[(next_point_x, next_point_y)] = action
    current_points = next_points

  value_map = np.zeros([env.size, env.size, env.n_action])
  for (x, y), action in chosen_actions.items():
    value_map[x][y][action] = 1
  return value_map


def get_vi_sequence(env, observation):
  """Returns [L, W, W] optimal actions - 完全按照原项目实现"""
  start_x, start_y = observation
  target_location = env.target_location
  nav_map = env.nav_map
  current_points = [target_location]
  chosen_actions = {target_location: 0}
  visited_points = {target_location: True}
  vi_sequence = []
  vi_map = np.full((env.size, env.size),
                   fill_value=env.n_action,
                   dtype=np.int32)

  found_start = False
  while current_points and not found_start:
    next_points = []
    for point_x, point_y in current_points:
      for (action, (next_point_x,
                    next_point_y)) in [(0, (point_x - 1, point_y)),
                                       (1, (point_x, point_y - 1)),
                                       (2, (point_x + 1, point_y)),
                                       (3, (point_x, point_y + 1))]:

        if (next_point_x, next_point_y) in visited_points:
          continue

        if not (next_point_x >= 0 and next_point_y >= 0 and
                next_point_x < len(nav_map) and
                next_point_y < len(nav_map[next_point_x])):
          continue

        if nav_map[next_point_x][next_point_y] == 'x':
          continue

        next_points.append((next_point_x, next_point_y))
        visited_points[(next_point_x, next_point_y)] = True
        chosen_actions[(next_point_x, next_point_y)] = action
        vi_map[next_point_x, next_point_y] = action

        if next_point_x == start_x and next_point_y == start_y:
          found_start = True
    vi_sequence.append(vi_map.copy())
    current_points = next_points

  return np.array(vi_sequence)
