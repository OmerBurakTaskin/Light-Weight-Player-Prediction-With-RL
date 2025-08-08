import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class ImitationEnv(gym.Env):
    
    def __init__(self, player_df: pd.DataFrame, ball_df: pd.DataFrame):
        super().__init__()
        self.player_df = player_df.reset_index(drop=True)
        self.ball_df = ball_df.reset_index(drop=True)
        self.num_frames = min(len(self.player_df), len(self.ball_df))
        

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )
        
        self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        
        self.agent_pos = np.array([0.0, 0.0], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.frame = 0
        self.agent_pos = self.player_df.loc[0, ["position_x", "position_y"]].values.astype(np.float32)
        return self._get_obs(), {}

    def _get_obs(self):
        ball_pos = self.ball_df.loc[self.frame, ["position_x", "position_y"]].values.astype(np.float32)
        expert_pos = self.player_df.loc[self.frame, ["position_x", "position_y"]].values.astype(np.float32)
        
        expert_relative_pos = expert_pos - self.agent_pos
        ball_relative_pos = ball_pos - self.agent_pos
        
        return np.concatenate([expert_relative_pos, ball_relative_pos])

    def step(self, action: np.ndarray):
        
        move_vector = action 
        
        speed = 15.0 
        self.agent_pos += move_vector * speed
        
        real_pos = self.player_df.loc[self.frame, ["position_x", "position_y"]].values.astype(np.float32)
        dist = np.linalg.norm(self.agent_pos - real_pos)
        reward = -dist / 100.0 # to prevent high loss values
        self.frame += 1
        done = self.frame >= self.num_frames - 1
        obs = self._get_obs()


        return obs, reward, done, False, {}

    
