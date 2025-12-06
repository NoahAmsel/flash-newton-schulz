import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description='Plot metrics from CSV stem.')
parser.add_argument('stem', nargs='?', help='CSV file stem (without .csv)')
args = parser.parse_args()

df = pd.read_csv(f"{args.stem}.csv")
df = df[df['polar_error'] < 10]
metrics = ['polar_error', 'orthogonality_error', 'polar_residual']
fig, axes = plt.subplots(len(metrics), 1, figsize=(6, 2 + 2.5*len(metrics)), sharex=True)
for i, metric in enumerate(metrics):
    sns.lineplot(data=df, x='iter', y=metric, hue='algo', style='algo', markers=True, ax=axes[i])
    axes[i].set_yscale('log')
plt.savefig(f'plots/{args.stem}_polar_error_plot.png', bbox_inches='tight')
