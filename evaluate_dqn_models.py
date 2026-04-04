
import sys
import os
import pygame
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
# import seaborn as sns
import pandas as pd
import glob
import re

# Add src to path so we can import core
project_root = r'd:\code\demo'
sys.path.append(os.path.join(project_root, 'plane_war_rl', 'src'))

from DQN.model.model import DQN
from DQN.envs.envs import GameEnv
from DQN.Service.serve import FrameStacker
from DQN.conf.conf import Config

# --- Scientific Plotting Style ---
# sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 300

def run_evaluation(config_path, weights_dir, output_csv):
    # 1. Configuration and Setup
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Initialize Environment (headless if possible)
    try:
        pygame.display.init() 
    except:
        pass

    env = GameEnv(config)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running evaluation on: {device}")

    base_obs_dim = 108
    act_dim = 15 
    stack_size = Config.stack_size
    
    # Initialize Model Structure
    policy_net = DQN(base_obs_dim, act_dim, stack_size=stack_size).to(device)
    frame_stacker = FrameStacker(stack_size)

    # 2. Find all model files
    if not os.path.exists(weights_dir):
        print(f"Weights directory not found: {weights_dir}")
        return

    # Pattern to match dqn_ep{number}.pth
    model_files = []
    pattern = re.compile(r'dqn_ep(\d+)\.pth')
    
    for filename in os.listdir(weights_dir):
        match = pattern.match(filename)
        if match:
            epoch = int(match.group(1))
            full_path = os.path.join(weights_dir, filename)
            model_files.append((epoch, full_path))
    
    # Sort by epoch
    model_files.sort(key=lambda x: x[0])
    
    # Optional: Sample for quicker testing
    # model_files = model_files[::5] 
    
    if not model_files:
        print("No model files found matching pattern dqn_ep*.pth")
        return

    print(f"Found {len(model_files)} models to evaluate.")

    # 3. Evaluation Loop
    results = [] # List of dicts for DataFrame
    
    episodes_per_model = 10 
    max_steps = 3600 # Limit to prevent infinite episodes (approx 1 min at 60fps)

    for epoch, model_path in model_files:
        print(f"Evaluating model: {os.path.basename(model_path)} (Epoch {epoch})...", end='', flush=True)
        
        # Load weights
        try:
            checkpoint = torch.load(model_path, map_location=device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                policy_net.load_state_dict(checkpoint['model_state_dict'])
            else:
                policy_net.load_state_dict(checkpoint)
            policy_net.eval()
        except Exception as e:
            print(f" Failed to load: {e}")
            continue

        raw_kills = []
        raw_frames = []

        for episode_idx in range(episodes_per_model):
            # Reset Environment
            obs, _ = env.reset()
            frame_stacker.reset(obs)
            
            terminated = False
            truncated = False
            step_count = 0
            
            while not (terminated or truncated) and step_count < max_steps:
                step_count += 1
                # Get Action
                state = frame_stacker.get_stacked_state()
                state_tensor = torch.tensor(state, device=device, dtype=torch.float)
                
                with torch.no_grad():
                    q_values = policy_net(state_tensor)
                    action = q_values.argmax().item()
                
                # Step
                next_obs, reward, terminated, truncated, _ = env.step(action, is_train=False)
                frame_stacker.push(next_obs)
            
            # Record detailed data
            kills = env.engine.kill_count
            frames = env.engine.frame_count
            
            raw_kills.append(kills)
            raw_frames.append(frames)
            
            results.append({
                'Epoch': epoch,
                'Episode': episode_idx + 1,
                'Kills': kills,
                'SurvivalFrames': frames,
                'Score': env.engine.score
            })

        avg_k = sum(raw_kills) / len(raw_kills)
        avg_f = sum(raw_frames) / len(raw_frames)
        print(f" Done. Avg Kills: {avg_k:.1f}, Avg Frames: {avg_f:.1f}")

    # Save Results to CSV
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"\nEvaluation complete. Raw data saved to {output_csv}")
    return output_csv

def plot_scientific_results(csv_path):
    print("Generating scientific plots...")
    df = pd.read_csv(csv_path)
    plots_dir = os.path.dirname(csv_path)
    
    # Group by Epoch to calculate mean and std
    grouped = df.groupby('Epoch')
    epochs = grouped.mean().index
    
    # Metrics to plot
    metrics = [
        ('Kills', 'Average Kills', 'blue'),
        ('SurvivalFrames', 'Survival Frames', 'red')
    ]
    
    # Set style manually since seaborn might be old
    # plt.style.use('seaborn-whitegrid')
    plt.style.use('ggplot')
    
    for col, ylabel, color in metrics:
        mean = grouped[col].mean()
        std = grouped[col].std()
        
        plt.figure(figsize=(10, 6), dpi=300)
        plt.plot(epochs, mean, label='Mean', color=color, linewidth=2)
        plt.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.2, label='Standard Deviation')
        
        plt.title(f'{ylabel} vs Training Epochs', fontsize=16, pad=20)
        plt.xlabel('Training Epochs', fontsize=14)
        plt.ylabel(ylabel, fontsize=14)
        plt.legend(loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = f'scientific_{col.lower()}_vs_epoch'
        plt.savefig(os.path.join(plots_dir, f'{filename}.png'))
        plt.savefig(os.path.join(plots_dir, f'{filename}.pdf'))
        plt.close()

    # Combined Plot
    fig, ax1 = plt.subplots(figsize=(12, 7), dpi=300)
    
    # Survival on Left
    col1 = 'SurvivalFrames'
    color1 = 'tab:red'
    mean1 = grouped[col1].mean()
    
    ax1.set_xlabel('Training Epochs', fontsize=14)
    ax1.set_ylabel('Survival Frames', color=color1, fontsize=14)
    ax1.plot(epochs, mean1, color=color1, linewidth=2, label='Survival Frames')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)

    # Kills on Right
    ax2 = ax1.twinx() 
    col2 = 'Kills'
    color2 = 'tab:blue'
    mean2 = grouped[col2].mean()
    
    ax2.set_ylabel('Average Kills', color=color2, fontsize=14)
    ax2.plot(epochs, mean2, color=color2, linewidth=2, linestyle='--', label='Average Kills')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.grid(False) # Turn off grid for second axis to avoid clutter
    
    plt.title('Model Performance Overview', fontsize=16, pad=20)
    fig.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'scientific_combined_metrics.png'))
    plt.savefig(os.path.join(plots_dir, 'scientific_combined_metrics.pdf'))
    plt.close()

    print(f"Scientific plots saved to {plots_dir}")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, 'plane_war_rl', 'config', 'game_config.yaml')
    weights_dir = os.path.join(current_dir, 'weights')
    output_csv = os.path.join(current_dir, 'dqn_evaluation_metrics.csv')
    
    # Run evaluation
    # Ensure run_evaluation returns the path
    run_evaluation(config_path, weights_dir, output_csv)
    
    # Plot results
    if os.path.exists(output_csv):
        plot_scientific_results(output_csv)
