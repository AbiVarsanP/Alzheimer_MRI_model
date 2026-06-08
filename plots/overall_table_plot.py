import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

models = ['ResNet50', 'MobileNetV2', 'Random Forest', 'Ensemble']
accuracy =    [0.5700, 0.5700, 0.8800, 0.7500]
precision =   [0.5550, 0.5350, 0.8800, 0.6900]
recall =      [0.5275, 0.5050, 0.8775, 0.6675]
f1_score =    [0.5375, 0.5175, 0.8788, 0.6775]
auc =         [0.6200, 0.6100, 0.9400, 0.8100]

metrics = [accuracy, precision, recall, f1_score, auc]
metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']

x = np.arange(len(models))
width = 0.12

fig, ax = plt.subplots(figsize=(11,5))
for i, metric in enumerate(metrics):
    ax.bar(x + (i-2)*width, metric, width, label=metric_names[i])

ax.set_xticks(x)
ax.set_xticklabels(models, rotation=20, ha='right')
ax.set_ylim(0,1)
ax.set_ylabel('Score')
ax.set_title('Overall Model Metrics Comparison')
ax.legend(loc='upper left', ncol=2)
ax.grid(axis='y', linestyle='--', alpha=0.4)

out_dir = os.path.dirname(__file__)
out_path = os.path.join(out_dir, 'overall_table_plot.png')
fig.tight_layout()
plt.savefig(out_path, dpi=200)
print(f'Overall table plot saved to: {out_path}')
