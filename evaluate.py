"""
模型批量测评脚本
支持测试 DQN 和 PPO 模型，统计存活帧数、击杀数和得分
"""

import sys
import os
import argparse
import glob
import torch
import yaml
import numpy as np
from tabulate import tabulate

# Add src to path
project_root = r'd:\code\demo'
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'plane_war_rl', 'src'))

from DQN.model.model import DQN
from DQN.envs.envs import GameEnv


def load_dqn_model(model_path: str, obs_dim: int, act_dim: int, device: torch.device) -> DQN:
    """加载 DQN 模型权重"""
    model = DQN(obs_dim, act_dim).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()
    return model


def load_ppo_model(model_path: str):
    """加载 PPO 模型"""
    from stable_baselines3 import PPO
    model = PPO.load(model_path)
    return model


def create_ppo_env(config):
    """创建 PPO 专用环境"""
    sys.path.append(os.path.join(project_root, 'PPO'))
    from train_ppo import PlaneWarEnv
    return PlaneWarEnv(config)


def run_single_game_dqn(model: DQN, env: GameEnv, device: torch.device) -> dict:
    """
    运行单局 DQN 游戏，返回统计数据
    """
    obs, _ = env.reset()
    done = False
    
    while not done:
        state_tensor = torch.tensor(obs, device=device, dtype=torch.float)
        with torch.no_grad():
            q_values = model(state_tensor)
            action = q_values.argmax().item()
        
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    
    return {
        'frames': env.engine.frame_count,
        'kills': env.engine.kill_count,
        'score': env.engine.score
    }


def run_single_game_ppo(model, env) -> dict:
    """
    运行单局 PPO 游戏，返回统计数据
    """
    obs, _ = env.reset()
    done = False
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    
    return {
        'frames': env.engine.frame_count,
        'kills': env.engine.kill_count,
        'score': env.engine.score
    }


def evaluate_dqn_model(model_path: str, env: GameEnv, device: torch.device, 
                       obs_dim: int, act_dim: int, num_rounds: int) -> dict:
    """测评单个 DQN 模型"""
    model = load_dqn_model(model_path, obs_dim, act_dim, device)
    results = []
    
    for i in range(num_rounds):
        result = run_single_game_dqn(model, env, device)
        results.append(result)
    
    return compute_stats(os.path.basename(model_path), results)


def evaluate_ppo_model(model_path: str, env, num_rounds: int) -> dict:
    """测评单个 PPO 模型"""
    model = load_ppo_model(model_path)
    results = []
    
    for i in range(num_rounds):
        result = run_single_game_ppo(model, env)
        results.append(result)
    
    return compute_stats(os.path.basename(model_path), results)


def compute_stats(model_name: str, results: list) -> dict:
    """计算统计数据"""
    avg_frames = np.mean([r['frames'] for r in results])
    avg_kills = np.mean([r['kills'] for r in results])
    avg_score = np.mean([r['score'] for r in results])
    
    std_frames = np.std([r['frames'] for r in results])
    std_kills = np.std([r['kills'] for r in results])
    std_score = np.std([r['score'] for r in results])
    
    max_frames = np.max([r['frames'] for r in results])
    max_kills = np.max([r['kills'] for r in results])
    max_score = np.max([r['score'] for r in results])
    
    return {
        'model': model_name,
        'rounds': results,
        'avg_frames': avg_frames,
        'avg_kills': avg_kills,
        'avg_score': avg_score,
        'std_frames': std_frames,
        'std_kills': std_kills,
        'std_score': std_score,
        'max_frames': max_frames,
        'max_kills': max_kills,
        'max_score': max_score
    }


def print_model_report(result: dict):
    """打印单个模型的测评报告"""
    model_name = result['model']
    rounds = result['rounds']
    num_rounds = len(rounds)
    
    print(f"\n{'='*70}")
    print(f"Model: {model_name} ({num_rounds} rounds)")
    print('='*70)
    
    # 构建表格数据
    table_data = []
    for i, r in enumerate(rounds, 1):
        table_data.append([i, r['frames'], r['kills'], f"{r['score']:.2f}"])
    
    # 添加统计行
    table_data.append(['---', '---', '---', '---'])
    table_data.append([
        'Avg', 
        f"{result['avg_frames']:.1f}", 
        f"{result['avg_kills']:.1f}", 
        f"{result['avg_score']:.2f}"
    ])
    table_data.append([
        'Std', 
        f"{result['std_frames']:.1f}", 
        f"{result['std_kills']:.1f}", 
        f"{result['std_score']:.2f}"
    ])
    table_data.append([
        'Max', 
        f"{result['max_frames']:.0f}", 
        f"{result['max_kills']:.0f}", 
        f"{result['max_score']:.2f}"
    ])
    
    headers = ['Round', 'Frames (存活帧数)', 'Kills (击杀)', 'Score (分数)']
    print(tabulate(table_data, headers=headers, tablefmt='grid'))


def print_summary_report(all_results: list):
    """打印所有模型的汇总报告"""
    print(f"\n{'='*80}")
    print("SUMMARY - All Models (按击杀数排序)")
    print('='*80)
    
    # 按平均击杀数排序
    sorted_results = sorted(all_results, key=lambda x: x['avg_kills'], reverse=True)
    
    table_data = []
    for i, r in enumerate(sorted_results, 1):
        table_data.append([
            i,
            r['model'][:30],  # 截断长文件名
            f"{r['avg_frames']:.0f} ± {r['std_frames']:.0f}",
            f"{r['avg_kills']:.1f} ± {r['std_kills']:.1f}",
            f"{r['avg_score']:.1f}",
            f"{r['max_kills']:.0f}"
        ])
    
    headers = ['Rank', 'Model', 'Avg Frames', 'Avg Kills', 'Avg Score', 'Max Kills']
    print(tabulate(table_data, headers=headers, tablefmt='grid'))


def main():
    parser = argparse.ArgumentParser(description='DQN/PPO 模型批量测评脚本')
    parser.add_argument('--rounds', type=int, default=10, 
                        help='每个模型测试的轮数 (默认: 10)')
    parser.add_argument('--type', type=str, choices=['dqn', 'ppo', 'both'], default='dqn',
                        help='模型类型: dqn, ppo, 或 both (默认: dqn)')
    parser.add_argument('--dqn-dir', type=str, default='weights',
                        help='DQN 模型目录 (默认: weights)')
    parser.add_argument('--ppo-dir', type=str, default='PPO/models',
                        help='PPO 模型目录 (默认: PPO/models)')
    parser.add_argument('--model', type=str, default=None,
                        help='指定单个模型文件进行测试')
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载配置
    config_path = os.path.join(project_root, 'plane_war_rl', 'config', 'game_config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    all_results = []
    
    # ========== 评估 DQN 模型 ==========
    if args.type in ['dqn', 'both']:
        print("\n" + "="*70)
        print("DQN Models Evaluation")
        print("="*70)
        
        # 初始化 DQN 环境
        dqn_env = GameEnv(config)
        obs_dim = dqn_env.obs_dim
        act_dim = dqn_env.action_space.n
        print(f"DQN Observation Dim: {obs_dim}, Action Dim: {act_dim}")
        
        # 查找 DQN 模型文件
        if args.model and args.model.endswith('.pth'):
            dqn_model_files = [args.model]
        else:
            models_dir = os.path.join(project_root, args.dqn_dir)
            dqn_model_files = glob.glob(os.path.join(models_dir, '*.pth'))
        
        if dqn_model_files:
            print(f"Found {len(dqn_model_files)} DQN model(s)")
            
            for model_path in dqn_model_files:
                try:
                    print(f"\nEvaluating DQN: {os.path.basename(model_path)}...")
                    result = evaluate_dqn_model(model_path, dqn_env, device, 
                                                obs_dim, act_dim, args.rounds)
                    result['type'] = 'DQN'
                    all_results.append(result)
                    print_model_report(result)
                except Exception as e:
                    print(f"Error evaluating {model_path}: {e}")
                    import traceback
                    traceback.print_exc()
    
    # ========== 评估 PPO 模型 ==========
    if args.type in ['ppo', 'both']:
        print("\n" + "="*70)
        print("PPO Models Evaluation")
        print("="*70)
        
        try:
            # 初始化 PPO 环境
            ppo_env = create_ppo_env(config)
            print(f"PPO Observation Dim: {ppo_env.obs_dim}")
            
            # 查找 PPO 模型文件
            if args.model and args.model.endswith('.zip'):
                ppo_model_files = [args.model]
            else:
                models_dir = os.path.join(project_root, args.ppo_dir)
                ppo_model_files = glob.glob(os.path.join(models_dir, '*.zip'))
            
            if ppo_model_files:
                print(f"Found {len(ppo_model_files)} PPO model(s)")
                
                for model_path in ppo_model_files:
                    try:
                        print(f"\nEvaluating PPO: {os.path.basename(model_path)}...")
                        result = evaluate_ppo_model(model_path, ppo_env, args.rounds)
                        result['type'] = 'PPO'
                        all_results.append(result)
                        print_model_report(result)
                    except Exception as e:
                        print(f"Error evaluating {model_path}: {e}")
                        import traceback
                        traceback.print_exc()
            else:
                print(f"No PPO models found in {args.ppo_dir}")
                
        except Exception as e:
            print(f"Error initializing PPO environment: {e}")
            import traceback
            traceback.print_exc()
    
    # 打印汇总报告
    if len(all_results) > 1:
        print_summary_report(all_results)
    
    print(f"\n{'='*70}")
    print("Evaluation Complete!")
    print('='*70)


if __name__ == "__main__":
    main()
