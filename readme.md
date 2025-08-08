# Behavioral Cloning of a Player's Trajectory using Reinforcement Learning


## 1 Introduction
The task was to develop a model that could replicate the behavior of a single player using positional data from a simulated game environment. The primary goal was to employ Reinforcement Learning as the core mechanism for this behavioral cloning task of selected player . This involved:
- Setting up a simulation
- Selecting an appropriate learning algorithm
- Designing an effective training loop to reward the agent for closely following the expert player's path.

## 2 Methodology
The project was structured around building a custom environment and iteratively refining the agent's learning parameters.

### Simulation Environment
A custom environment was developed following the Gymnasium API. This environment managed:
- Agent positions
- Expert player positions
- Ball positions  
using data provided in `.csv` files.

### Observation Space
The most critical factor for successful learning. Key design:

* **Approach**: Provide agent with relative positional vectors
* **Final observation space**: 4-dimensional vector  
$$\text{obs}=[x_{player\_rel},y_{player\_rel},x_{ball\_rel},y_{ball\_rel}]$$  
where components represent distances from agent to player and ball.

### Action Space
Key refinements in movement capability:

* **Discrete Space (Initial)**:
  - 9 actions (8 directions + stay)
  - Resulted in jagged, unrealistic movements
  
* **Continuous Space (Final)**:
  - 2D vector $\vec{a}=[v_{x},v_{y}]$  
  - Components in range $[-1,1]$
  - Directly controls agent's velocity
  - Enables nuanced, smooth trajectories

### Reward Function
Dense reward function guiding learning process:  
$$R_{t}=-\frac{\|\vec{p}_{agent}-\vec{p}_{expert}\|}{C}$$  
- Scaling constant $C=100.0$ prevents exploding loss
- Ensures numerical stability
- Penalizes deviation from expert path

### Training Algorithm
**PPO (Proximal Policy Optimization)** from StableBaselines3 library:
- Enlarged neural network via `policy_kwargs`
- Two-layer architecture (128 neurons/layer)
- Trained for 500,000 timesteps for convergence

## 3 Results and Evaluation
Agent successfully learned to follow player's general path and movements:  

![Figure 1: Expert (red) vs Agent (blue) trajectories](trajectory_comparison.png)  
*Figure 1: Visual comparison of trajectories*

## 4 Conclusion
Project demonstrates that RL agents can perform behavioral cloning of player movements in simulated environments. The final agent exhibits:
1. Smooth and reactive behavior
2. Close trajectory matching to expert
3. Fulfillment of assignment objectives