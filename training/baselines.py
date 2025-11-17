import numpy as np
from utils.utils import test_svm, train_only_regr
import pandas as pd
from data.data_loading import load_dataset
from sklearn.metrics import mean_absolute_error
from sklearn.decomposition import KernelPCA
from sklearn.neural_network import MLPRegressor


def test(best_n_components, hidden_layers, reg_alpha, dset, data_path, alpha_pca, labeled_sizes=(1/6, 0.4, 0.5),
         iterations=10):

    """
    Retrain with best parameter configuration and save results on test set
    """

    df_res = pd.DataFrame(columns=['it', 'score_pca', 'test_mae'])
    labeled_train_size, valtest_size, test_size = labeled_sizes


    for it in range(iterations):
        Xunlabeled, Xtrain, ytrain, Xval, yval, Xtest, ytest, _, _, _, metric = load_dataset(dset, seed=it, path=data_path,
                                                                                     labeled_train_size=labeled_train_size, 
                                                                                     valtest_size=valtest_size, test_size=test_size)

        kpca = KernelPCA(n_components=best_n_components, kernel='linear')
        kpca.fit(Xunlabeled)
        X_pca_train = kpca.transform(Xtrain)
        X_pca_test = kpca.transform(Xtest)
        regr_pca = train_only_regr(X_pca_train, ytrain, alpha_list=alpha_pca, X_val=X_pca_test, y_val=yval)
        score_pca = test_svm(X_pca_test, ytest, regr_pca, metric=metric)

        mlp = MLPRegressor(hidden_layer_sizes=hidden_layers, max_iter=500, learning_rate_init=0.01, alpha=reg_alpha)
        mlp.fit(Xtrain, ytrain)
        y_pred_test = mlp.predict(Xtest)
        test_mae = mean_absolute_error(ytest, y_pred_test)


        df_new_row = pd.DataFrame(
                                    data=np.array([[it, score_pca, test_mae]]),                                             
                                    columns=['it', 'score_pca', 'test_mae'])
            
        df_res = pd.concat([df_res,df_new_row], ignore_index=True)

    df_res.to_csv(f"out/test_results_baselines_{dset}.csv")
    
    return df_res
