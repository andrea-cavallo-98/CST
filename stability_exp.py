
"""
Run the stability experiments on the best parameters
for CSTs, PCA and VNNs on the specified dataset
"""

from training.stability import run_stability_experiment
from training.vnn import stability_vnn
import json

output_path = "out/"
dset = 'abide' # 'abide', 'adni1', 'adni2', 'ppmi, 'synth_tail_{tail_strength}'
data_path = "data/datasets/"
n_iterations = 10

with open(f'best_params/{dset}.json', "r") as f:
    loaded_data = json.load(f)

    for params, sub_dict in loaded_data.items():
        svm_type, scattering_type = params.split("_")

        run_stability_experiment(
            dset, 
            data_path=data_path, 
            output_path=output_path, 
            num_scales=sub_dict['num_scales'], 
            num_layers=sub_dict["num_layers"], 
            cov_type=sub_dict["cov_type"], 
            iterations=n_iterations,
            scattering_type=scattering_type, 
            save=True,
            readout=sub_dict["readout"],
            thr = sub_dict["thr"] ,
            alphas = sub_dict["alphas"],
            n_components=sub_dict["n_components"]
            )

## Run VNNs
# parameters are specified in the function
vnn_stab = stability_vnn(
                    dset=dset, 
                    iterations=n_iterations, 
                    data_path=data_path, 
                    save=True,
                    verbose=False
                )
