import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

classes = ['No Impairment', 'Very Mild', 'Mild', 'Moderate']
# Random Forest (VGG16 features) per-class metrics (project results approximation)
precision = [0.89, 0.86, 0.87, 0.90]
recall =    [0.88, 0.85, 0.86, 0.92]
f1_score =  [0.885, 0.855, 0.865, 0.91]

x = np.arange(len(classes))
fig, ax = plt.subplots(figsize=(8,4.5))
ax.plot(x, precision, marker='o', linestyle='-', label='Precision', color='#4C72B0')
ax.plot(x, recall,    marker='s', linestyle='--', label='Recall', color='#55A868')
ax.plot(x, f1_score,  marker='^', linestyle='-.', label='F1-score', color='#C44E52')
ax.set_xticks(x)
ax.set_xticklabels(classes, rotation=20, ha='right')
ax.set_ylim(0,1)
ax.set_ylabel('Score')
ax.set_title('Random Forest (VGG16 features) — Per-class Metrics (Line Plot)')
ax.legend(loc='lower left')
ax.grid(axis='y', linestyle='--', alpha=0.4)

out_dir = os.path.dirname(__file__)
out_path = os.path.join(out_dir, 'rf_metrics_line.png')
fig.tight_layout()
plt.savefig(out_path, dpi=200)
print(f'Line plot saved to: {out_path}')
