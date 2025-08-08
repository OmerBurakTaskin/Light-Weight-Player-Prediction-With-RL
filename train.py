import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from player_imitation_env import ImitationEnv 


def train_model():
    print("Loading Data")
    player_data = pd.read_csv("data/player_15.csv")
    ball_data = pd.read_csv("data/ball.csv")

    env = DummyVecEnv([lambda: ImitationEnv(player_data, ball_data)])
    
    policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))  # to high resoluiton imitation
    
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        device="cpu",
        policy_kwargs=policy_kwargs,
        tensorboard_log="./ppo_imitation_tensorboard/"
    )

    print("Starting training")
    model.learn(total_timesteps=500000, progress_bar=True)
    print("Training is done")

    model.save("ppo_imitator_player1")
    print("SAVED MODEL AS ppo_imitator_player1")

    

