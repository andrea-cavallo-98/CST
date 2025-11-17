import numpy as np
from models.scattering_transforms import DiffusionScattering, TightHann, MonicCubic
from utils.utils import compute_eig_normalized_covariance, test_svm, \
    pca_transform_train, apply_pca, train_only_regr, \
    compute_eig_normalized_lazy_covariance
import torch
from data.data_loading import load_dataset
from time import time


def run_pruning_experiment(dset, data_path, output_path, 
                             num_scales=4, num_layers=2, 
                             thr_list=[], readout='mean',
                             cov_type="laplacian", iterations=1,
                             scattering_type="diff", 
                             save=True, nonlinearity=True,
                             alphas = [],
                             n_components=5
                            ):

    alpha_pca, alpha_raw, alpha_scatt = alphas


    tot_res, tot_time, tot_feat = [], [], []
    tot_res_raw, tot_res_pca, tot_time_pca = [], [], []


    for it in range(iterations):

        X_unlabeled, X_train, y_train, X_val, y_val, X_test, y_test, task_level, F_out, task, metric = load_dataset(dset, path=data_path, seed=it)

        ## On raw data
        regr_raw = train_only_regr(X_train, y_train, alpha_list=[alpha_raw])
        res_regr_raw = test_svm(X_test, y_test, regr_raw, metric=metric)
        tot_res_raw.append(res_regr_raw)
        

        ### Train models on full training set
        ## Baselines: preprocess with PCA (no dimensionality reduction)
        t1 = time()
        pca = pca_transform_train(X_unlabeled, n_components)
        X_pca = apply_pca(X_train, pca)
        X_pca_test = apply_pca(X_test, pca)
        t2 = time()
        tot_time_pca.append(t2-t1)
        regr_pca = train_only_regr(X_pca, y_train, alpha_list=[alpha_pca])
        res_pca = test_svm(X_pca_test, y_test, regr_pca, metric=metric)
        tot_res_pca.append(res_pca)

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

        all_res, all_time, all_feat = [], [], []
        for thr in thr_list:

            t1 = time()
            scatt = scatt_class(num_scales,num_layers,T, nonlinearity=nonlinearity, readout=readout, thr=thr)
            Phi, to_prune = scatt.computeTransform(np.expand_dims(X_train, axis=1))
            Phi_test, _ = scatt.computeTransform(np.expand_dims(X_test, axis=1), to_prune=to_prune)
            t2 = time()
            all_time.append(t2-t1)
            regr = train_only_regr(Phi.squeeze(1), y_train, alpha_list=[alpha_scatt])
            res = test_svm(Phi_test.squeeze(1), y_test, regr, metric=metric)
            all_res.append(res)
            all_feat.append(Phi.shape[2])

        tot_res.append(torch.tensor(all_res))
        tot_time.append(torch.tensor(all_time))
        tot_feat.append(torch.tensor(all_feat))

    tot_res = torch.stack(tot_res)
    tot_time = torch.stack(tot_time)
    tot_feat = torch.stack(tot_feat)
    tot_res_raw = torch.tensor(tot_res_raw)
    tot_res_pca = torch.tensor(tot_res_pca)
    tot_time_pca = torch.tensor(tot_time_pca)

    if save:
        torch.save((tot_res, tot_time, tot_feat, tot_res_raw, tot_res_pca, tot_time_pca), f"{output_path}pruning_{dset}_{scattering_type}.pt")

    return tot_res, tot_time, tot_feat, tot_res_raw, tot_res_pca, tot_time_pca


