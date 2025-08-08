from evalueate_model import evaluate_and_illustrate
import pandas as pd
from train import train_model
from evalueate_model import evaluate_and_illustrate

model_path="ppo_imitator_player1.zip"
player_data= pd.read_csv("data/player_15.csv")
ball_data= pd.read_csv("data/ball.csv")


train_model()

evaluate_and_illustrate(model_path,player_data,ball_data)
