from stable_baselines3 import PPO
from player_imitation_env import ImitationEnv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def evaluate_and_illustrate(model_path: str, player_df: pd.DataFrame, ball_df: pd.DataFrame):
    print(f"Loadin model with path: {model_path}")
    model = PPO.load(model_path)
    
    eval_env = ImitationEnv(player_df, ball_df)
    obs, info = eval_env.reset()

    agent_positions = [eval_env.agent_pos.copy()]
    expert_positions = [eval_env.player_df.loc[0, ["position_x", "position_y"]].values]

    eval_env = ImitationEnv(player_df, ball_df)
    obs, info = eval_env.reset()

    agent_positions = [eval_env.agent_pos.copy()]
    expert_positions = [eval_env.player_df.loc[0, ["position_x", "position_y"]].values]

    print("Evaluating the model")
    for frame in range(eval_env.num_frames - 2):
        action, _states = model.predict(obs, deterministic=True)
        
        obs, reward, done, truncated, info = eval_env.step(action)
        
        agent_positions.append(eval_env.agent_pos.copy())
        expert_positions.append(eval_env.player_df.loc[frame + 1, ["position_x", "position_y"]].values)
        
        if done:
            break
            
    eval_env.close()


    agent_positions_np = np.array(agent_positions)
    expert_positions_np = np.array(expert_positions)

    distances = np.linalg.norm(agent_positions_np - expert_positions_np, axis=1)
    mean_error = np.mean(distances)
    print(f"\nMean Error: {mean_error:.2f}")

    print("Creating plot")
    fig, ax = plt.subplots(figsize=(12, 10))
    
    ax.plot(expert_positions_np[:, 0], expert_positions_np[:, 1], color='red', linestyle='-', linewidth=2, label='Real Player')
    ax.plot(agent_positions_np[:, 0], agent_positions_np[:, 1], color='blue', linestyle='--', linewidth=2, label='Agent')
    ax.scatter(expert_positions_np[0, 0], expert_positions_np[0, 1], s=150, c='red', marker='o', edgecolors='black', label='Player Start', zorder=5)
    ax.scatter(agent_positions_np[0, 0], agent_positions_np[0, 1], s=150, c='blue', marker='x', label='Agent Start', zorder=5)

    ax.set_title('Comparison of Locations of Real Player and Agent', fontsize=16)
    ax.set_xlabel('X Pos', fontsize=12)
    ax.set_ylabel('Y Pos', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.set_aspect('equal', adjustable='box')
    
    plt.show()