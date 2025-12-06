import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv('out.csv')
df = df[df['polar_error'] < 10]
metrics = ['polar_error', 'orthogonality_error', 'polar_residual']
fig, axes = plt.subplots(len(metrics), 1, figsize=(6, 2 + 2.5*len(metrics)), sharex=True)
for i, metric in enumerate(metrics):
    sns.lineplot(data=df, x='iter', y=metric, hue='algo', style='algo', markers=True, ax=axes[i])
    axes[i].set_yscale('log')
plt.savefig('plots/polar_error_plot.png', bbox_inches='tight')
