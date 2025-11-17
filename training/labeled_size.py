import numpy as np
from models.scattering_transforms import DiffusionScattering, TightHann, MonicCubic
from utils.utils import compute_eig_normalized_covariance, test_svm, \
    pca_transform_train, apply_pca, train_only_regr, \
    compute_eig_normalized_lazy_covariance
import torch
from data.data_loading import load_dataset
import json


def run_labeled_size_experiment(dset, data_path, output_path, 
                             labeled_size_list=[],
                             iterations=1,
                             scattering_type="diff", 
                             save=True, nonlinearity=True,
                             path=None, exp_type = "None"
                            ):

    """
    Train and evaluate models with increasing size of labeled training size
    """

    best_params_path = f'best_params/{dset}.json' if exp_type == "None" else f'best_params/{dset}_lab_exp.json'

    with open(best_params_path, "r") as f:
        loaded_data = json.load(f)

        param_string = f"regr_{scattering_type}"
        sub_dict = loaded_data[param_string]

        alpha_pca, alpha_raw, alpha_scatt = sub_dict["alphas"]

        tot_res_raw, tot_res_pca, tot_res = [], [], []

        for i in range(len(labeled_size_list)):
            all_res, all_res_pca, all_res_raw = [], [], []

            for it in range(iterations):

                labeled_train_size, valtest_size, test_size = labeled_size_list[i]
                X_unlabeled, X_train, y_train, _, _, X_test, y_test, _, _, _, metric = load_dataset(dset, path=data_path, seed=it, 
                                                                                                    labeled_train_size=labeled_train_size, valtest_size=valtest_size,
                                                                                                    test_size=test_size)

                ## On raw data
                regr_raw = train_only_regr(X_train, y_train, alpha_list=[alpha_raw])
                res_regr_raw = test_svm(X_test, y_test, regr_raw, metric=metric)
                all_res_raw.append(res_regr_raw)
                
                C_diff, C_monic, C_hann = compute_eig_normalized_covariance(X_unlabeled, J=sub_dict["num_scales"])
                C_lapl_diff, C_lapl_monic, C_lapl_hann = compute_eig_normalized_lazy_covariance(X_unlabeled, J=sub_dict["num_scales"])

                if sub_dict["cov_type"] == "standard":
                    if scattering_type == "diff":
                        T = C_diff
                    elif scattering_type == "hann":
                        T = C_hann
                    elif scattering_type == "monic":
                        T = C_monic

                elif sub_dict["cov_type"] == "laplacian":
                    if scattering_type == "diff":
                        T = C_lapl_diff
                    elif scattering_type == "hann":
                        T = C_lapl_hann
                    elif scattering_type == "monic":
                        T = C_lapl_monic
                else:
                    raise NotImplementedError("Covariance type not available")

                if scattering_type == "diff":
                    scatt_class = DiffusionScattering
                elif scattering_type == "hann":
                    scatt_class = TightHann
                elif scattering_type == "monic":
                    scatt_class = MonicCubic

                scatt = scatt_class(sub_dict["num_scales"], sub_dict["num_layers"],T, nonlinearity=nonlinearity, 
                                    readout=sub_dict['readout'], thr=sub_dict["thr"])
                Phi, to_prune = scatt.computeTransform(np.expand_dims(X_train, axis=1))
                Phi_test, _ = scatt.computeTransform(np.expand_dims(X_test, axis=1), to_prune=to_prune)

                regr = train_only_regr(Phi.squeeze(1), y_train, alpha_list=[alpha_scatt])
                res = test_svm(Phi_test.squeeze(1), y_test, regr, metric=metric)
                all_res.append(res)

                n_components = Phi.shape[2] # Use as many components as the dimension of scattering transform
                pca = pca_transform_train(X_unlabeled, n_components)
                X_pca = apply_pca(X_train, pca)
                X_pca_test = apply_pca(X_test, pca)
                regr_pca = train_only_regr(X_pca, y_train, alpha_list=[alpha_pca])
                res_pca = test_svm(X_pca_test, y_test, regr_pca, metric=metric)
                all_res_pca.append(res_pca)


            tot_res.append(torch.tensor(all_res))
            tot_res_pca.append(torch.tensor(all_res_pca))
            tot_res_raw.append(torch.tensor(all_res_raw))

        tot_res = torch.stack(tot_res).T
        tot_res_raw = torch.stack(tot_res_raw).T
        tot_res_pca = torch.stack(tot_res_pca).T

        if save:
            if exp_type == "None":
                torch.save((tot_res, tot_res_raw, tot_res_pca), f"{output_path}labeled_size_{dset}_{scattering_type}_None.pt")
            else:
                torch.save((tot_res, tot_res_raw, tot_res_pca), f"{output_path}labeled_size_{dset}_{scattering_type}.pt")

        return tot_res, tot_res_raw, tot_res_pca


