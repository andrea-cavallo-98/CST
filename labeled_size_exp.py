"""
Run experiments on varying labeled training dataset size
"""

from training.labeled_size import run_labeled_size_experiment

dset = "adni1" # 'abide', 'adni1', 'adni2', 'ppmi'
aggr_type = "None" # "None" or "mean"
output_path = "out/"
data_path = "data/datasets/"

labeled_size_list = [(4/6, 0.4, 0.5), 
                (3/6, 0.4, 0.5), 
                (2/6, 0.4, 0.5), 
                (1/6, 0.4, 0.5), 
                (.5/6, 0.4, 0.5),
                (.25/6, 0.4, 0.5),
                (.125/6, 0.4, 0.5),
                (.0625/6, 0.4, 0.5),]
labeled_size_list = labeled_size_list[::-1]

print("Diff")
run_labeled_size_experiment(dset, data_path, output_path, 
                        labeled_size_list=labeled_size_list,
                        iterations=10,
                        scattering_type="diff", 
                        save=True, nonlinearity=True,
                        path=data_path, exp_type=aggr_type
                    )
print("Hann")
run_labeled_size_experiment(dset, data_path, output_path, 
                        labeled_size_list=labeled_size_list,
                        iterations=10,
                        scattering_type="hann", 
                        save=True, nonlinearity=True,
                        path=data_path, exp_type=aggr_type
                    )
print("Monic")
run_labeled_size_experiment(dset, data_path, output_path, 
                        labeled_size_list=labeled_size_list,
                        iterations=10,
                        scattering_type="monic", 
                        save=True, nonlinearity=True,
                        path=data_path, exp_type=aggr_type
                    )
