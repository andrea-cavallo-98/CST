import numpy as np
from models.scattering_transforms import DiffusionScattering, TightHann, MonicCubic
from utils.utils import compute_eig_normalized_covariance, test_svm, \
    pca_transform_train, apply_pca, train_only_regr, \
    compute_eig_normalized_lazy_covariance
import torch
from tqdm import tqdm
from data.data_loading import load_dataset


def run_stability_experiment(dset, data_path, output_path, 
                             num_scales=4, num_layers=2, 
                             thr=0.001, readout='mean',
                             cov_type="laplacian", iterations=1,
                             scattering_type="diffusion", 
                             save=True, nonlinearity=True,
                             alphas = [],
                             n_components=5
                            ):
    
    """
    Run stability experiment for CSTs and PCA
    """

    alpha_pca, alpha_raw, alpha_scatt = alphas

    pca_res_full, res_full = [], []
    pca_stab_full, stab_full = [], []
    all_res_regr_raw = []

    for it in range(iterations):

        X_unlabeled, X_train, y_train, X_val, y_val, X_test, y_test, task_level, F_out, task, metric = load_dataset(dset, path=data_path, seed=it)

        ## On raw data
        regr_raw = train_only_regr(X_train, y_train, alpha_list=[alpha_raw])
        res_regr_raw = test_svm(X_test, y_test, regr_raw, metric=metric)
        all_res_regr_raw.append(res_regr_raw)


        ### Train models on full training set
        ## Baselines: preprocess with PCA (no dimensionality reduction)
        pca = pca_transform_train(X_unlabeled, n_components)
        X_pca = apply_pca(X_train, pca)
        X_pca_test = apply_pca(X_test, pca)
        regr_pca = train_only_regr(X_pca, y_train, alpha_list=[alpha_pca])

        C_diff, C_monic, C_hann = compute_eig_normalized_covariance(X_unlabeled, J=num_scales)
        C_lapl_diff, C_lapl_monic, C_lapl_hann = compute_eig_normalized_lazy_covariance(X_unlabeled, J=num_scales)

        if cov_type == "standard":
            if scattering_type == "diff":
                T = C_diff
            elif scattering_type == "hann":
                T = C_hann
            elif scattering_type == "monic":
                T = C_monic

        elif cov_type == "laplacian":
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

        scatt = scatt_class(num_scales,num_layers,T, nonlinearity=nonlinearity, readout=readout, thr=thr)
        Phi, to_prune = scatt.computeTransform(np.expand_dims(X_train, axis=1))
        Phi_test, _ = scatt.computeTransform(np.expand_dims(X_test, axis=1), to_prune=to_prune)

        regr = train_only_regr(Phi.squeeze(1), y_train, alpha_list=[alpha_scatt])

        ## Evaluate stability by reducing number of samples for covariance 
        step_size = X_unlabeled.shape[0] // 100
        i_range = np.arange(X_unlabeled.shape[1]+1, X_unlabeled.shape[0]+step_size, step_size)
        pca_res_all, res_all = [], []
        pca_stab_all, stab_all = [], []

        for i in tqdm(i_range):
            pert_X = X_unlabeled[-i:]

            ## Baselines: preprocess with PCA (no dimensionality reduction)
            pca = pca_transform_train(pert_X, n_components)
            X_pca_pert = apply_pca(X_test, pca)
            pca_res = test_svm(X_pca_pert, y_test, regr_pca, metric=metric)
            pca_res_all.append(pca_res)
            pca_stab_all.append(((X_pca_pert - X_pca_test)**2).mean())


            C_diff, C_monic, C_hann = compute_eig_normalized_covariance(pert_X, J=num_scales)
            C_lapl_diff, C_lapl_monic, C_lapl_hann = compute_eig_normalized_lazy_covariance(pert_X, J=num_scales)

            if cov_type == "standard":
                if scattering_type == "diff":
                    T = C_diff
                elif scattering_type == "hann":
                    T = C_hann
                elif scattering_type == "monic":
                    T = C_monic

            elif cov_type == "laplacian":
                if scattering_type == "diff":
                    T = C_lapl_diff
                elif scattering_type == "hann":
                    T = C_lapl_hann
                elif scattering_type == "monic":
                    T = C_lapl_monic
            else:
                raise NotImplementedError("Covariance type not available")

            # Scattering transforms
            scatt = scatt_class(num_scales,num_layers,T,nonlinearity=nonlinearity, readout=readout, thr=thr)
            Phi_pert, _ = scatt.computeTransform(np.expand_dims(X_test, axis=1), to_prune=to_prune)

            res = test_svm(Phi_pert.squeeze(1), y_test, regr, metric=metric)
            res_all.append(res)
            stab_all.append(((Phi_pert - Phi_test) ** 2).mean())

        pca_res_full.append(torch.tensor(pca_res_all))
        res_full.append(torch.tensor(res_all))
        
        pca_stab_full.append(torch.tensor(pca_stab_all))
        stab_full.append(torch.tensor(stab_all))


    pca_res_full = torch.stack(pca_res_full)
    res_full = torch.stack(res_full)

    pca_stab_full = torch.stack(pca_stab_full)
    stab_full = torch.stack(stab_full)

    if save:
        torch.save((pca_res_full, res_full, i_range, torch.tensor(all_res_regr_raw)), f"{output_path}stability_{dset}_{scattering_type}_res.pt")
        torch.save((pca_stab_full, stab_full, i_range), f"{output_path}stability_{dset}_{scattering_type}_stab.pt")

    return pca_res_full, res_full, pca_stab_full, stab_full, i_range, torch.tensor(all_res_regr_raw)


if __name__ == "__main__":
    run_stability_experiment("synth", data_path="data/datasets/synth/", output_path="out/", num_scales=4, num_layers=2, cov_type="laplacian", iterations=1)