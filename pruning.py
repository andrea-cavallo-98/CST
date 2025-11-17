"""
Run pruning experiments 
"""

from training.pruning import run_pruning_experiment
import json

thr_list = [0.001, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
output_path = "out/"
data_path = "data/datasets/"
dset = "adni1" # 'abide', 'adni1', 'adni2', 'ppmi'

with open(f'best_params/{dset}.json', "r") as f:
        loaded_data = json.load(f)

        for params, sub_dict in loaded_data.items():
                svm_type, scattering_type = params.split("_")

                run_pruning_experiment(
                                dset, data_path, output_path, 
                                num_scales=sub_dict['num_scales'], 
                                num_layers=sub_dict["num_layers"], 
                                thr_list=thr_list, readout=sub_dict["readout"],
                                cov_type=sub_dict["cov_type"], iterations=10,
                                scattering_type=scattering_type, 
                                save=True, nonlinearity=True,
                                alphas = sub_dict["alphas"],
                                n_components=sub_dict["n_components"]
                        )
