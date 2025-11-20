#!/usr/bin/env python3
"""
Plot loss landscape from MoA TRM training.
Loads data from CSV and creates comprehensive visualization plots.

Usage:
    python plot_loss_landscape.py [--csv-path PATH] [--output OUTPUT.png]
"""

import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_loss_landscape(csv_path: str, output_path: str = "loss_landscape.png"):
    """
    Plot comprehensive loss landscape from training CSV.
    
    Args:
        csv_path: Path to loss_landscape.csv file
        output_path: Path to save the output plot
    """
    # Load the data
    if not os.path.exists(csv_path):
        print(f"Error: CSV file not found at {csv_path}")
        print(f"Expected location: checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/moa_trm/loss_landscape.csv")
        return
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} data points from {csv_path}")
    
    # Filter to training data only
    train_df = df[df['split'] == 'train'].copy()
    
    if len(train_df) == 0:
        print("Warning: No training data found in CSV")
        return
    
    # Create a figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('MoA TRM Training Loss Landscape', fontsize=16)
    
    # Plot 1: Total Loss
    axes[0, 0].plot(train_df['step'], train_df['total_loss'], label='Total Loss', linewidth=1.5, color='#1f77b4')
    axes[0, 0].set_xlabel('Training Step')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Plot 2: Component Losses
    axes[0, 1].plot(train_df['step'], train_df['lm_loss'], label='LM Loss', linewidth=1.5, color='#ff7f0e')
    axes[0, 1].plot(train_df['step'], train_df['q_halt_loss'], label='Q-Halt Loss', linewidth=1.5, color='#2ca02c')
    axes[0, 1].plot(train_df['step'], train_df['q_continue_loss'], label='Q-Continue Loss', linewidth=1.5, color='#d62728')
    axes[0, 1].set_xlabel('Training Step')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Component Losses')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Plot 3: Accuracy
    axes[1, 0].plot(train_df['step'], train_df['accuracy'], label='Accuracy', linewidth=1.5, color='#9467bd')
    axes[1, 0].plot(train_df['step'], train_df['exact_accuracy'], label='Exact Accuracy', linewidth=1.5, color='#8c564b')
    axes[1, 0].set_xlabel('Training Step')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].set_title('Accuracy Metrics')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Plot 4: Expert Usage
    axes[1, 1].plot(train_df['step'], train_df['mlp_usage_pct'], label='MLP Usage %', linewidth=1.5, color='#e377c2')
    axes[1, 1].plot(train_df['step'], train_df['attn_usage_pct'], label='Attention Usage %', linewidth=1.5, color='#7f7f7f')
    axes[1, 1].set_xlabel('Training Step')
    axes[1, 1].set_ylabel('Usage Percentage')
    axes[1, 1].set_title('Expert Usage')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {output_path}")
    
    # Print analysis
    print("\n" + "="*80)
    print("TRAINING ANALYSIS")
    print("="*80)
    
    last_100 = train_df.tail(100)
    if len(last_100) > 0:
        loss_trend = last_100['total_loss'].diff().mean()
        print(f"\nLast 100 steps analysis:")
        print(f"  Average loss change per step: {loss_trend:.6f}")
        print(f"  Current total loss: {train_df['total_loss'].iloc[-1]:.4f}")
        print(f"  Current accuracy: {train_df['accuracy'].iloc[-1]:.4f}")
        print(f"  Current exact accuracy: {train_df['exact_accuracy'].iloc[-1]:.4f}")
        print(f"  Current MLP usage: {train_df['mlp_usage_pct'].iloc[-1]:.1f}%")
        print(f"  Current Attention usage: {train_df['attn_usage_pct'].iloc[-1]:.1f}%")
        
        print(f"\nRecommendation:")
        if loss_trend < -0.0001:
            print("  ✓ Loss is still decreasing - consider extending epochs")
        elif loss_trend > 0.0001:
            print("  ⚠ Loss is increasing - may be overfitting, check train vs test loss")
        else:
            print("  → Loss has plateaued - training may be complete")
    
    # Check if test data exists
    test_df = df[df['split'] != 'train']
    if len(test_df) > 0:
        print(f"\nTest data found: {len(test_df)} data points")
        if len(test_df) > 0:
            print(f"  Latest test accuracy: {test_df['accuracy'].iloc[-1]:.4f}")
            print(f"  Latest test exact accuracy: {test_df['exact_accuracy'].iloc[-1]:.4f}")
    
    print("="*80)
    
    # Show plot
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Plot MoA TRM loss landscape')
    parser.add_argument(
        '--csv-path',
        type=str,
        default='checkpoints/Sudoku-extreme-1k-aug-1000-ACT-torch/moa_trm/loss_landscape.csv',
        help='Path to loss_landscape.csv file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='loss_landscape.png',
        help='Output path for the plot (default: loss_landscape.png)'
    )
    
    args = parser.parse_args()
    plot_loss_landscape(args.csv_path, args.output)


if __name__ == "__main__":
    main()

