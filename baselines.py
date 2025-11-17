"""
Launch experiments for baselines (KPCA+SVM and MLP)
"""

from training.baselines import test
import json

output_path = "out/"
dset = 'abide'  # 'abide', 'adni1', 'adni2', 'ppmi'
path = "data/datasets/"
n_iterations=10

with open(f'best_params/{dset}_baselines.json', "r") as f:
    loaded_data = json.load(f)
    test(loaded_data["best_n_components"], loaded_data["hidden_layers"], loaded_data["reg_alpha"], 
        dset, path, loaded_data["alpha_pca"], iterations=n_iterations)