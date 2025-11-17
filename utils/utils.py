from sklearn.metrics import accuracy_score, roc_auc_score
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error


def compute_metric(output, target, metric):
    if metric == "roc_auc":
        preds = output.argmax(1).type_as(target)
        return roc_auc_score(target.cpu(), preds.cpu())


def compute_eig_normalized_covariance(X, J):
    # Normalized covariance by its largest eigenvalue
    C = np.cov(X.T)

    eigvals = np.linalg.eigvalsh(C)

    # Normalize by max eigenvalue and scale by max_diff
    max_diff = 1/(2 ** (1 / 2**(J-2)))
    max_eig = np.max(eigvals)
    C_norm = C / max_eig * max_diff

    return C_norm, C / max_eig, C / max_eig * 10


def compute_eig_normalized_lazy_covariance(X, J):
    # Normalized covariance by its largest eigenvalue
    C = np.cov(X.T)
    eigvals = np.linalg.eigvalsh(C)

    # Normalize by max eigenvalue and scale by max_diff
    max_diff = 1/(2 ** (1 / 2**(J-2)))
    max_eig = np.max(eigvals)
    C = max_eig * np.eye(C.shape[0]) - C

    C_norm = C / max_eig * max_diff

    return C_norm, C / max_eig, C / max_eig * 10




def train_only_regr(X_train, y_train, alpha_list=[], X_val=None, y_val=None):
    if not alpha_list: # no validation, just use alpha=1
        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)
        return model
    
    if len(alpha_list) == 1:
        model = Ridge(alpha=alpha_list[0])
        model.fit(X_train, y_train)
        return model
    
    if X_val is None or y_val is None:
        raise Exception("Validation set must be given")

    best_model = None
    best_score = np.inf
    best_alpha = None

    for alpha in alpha_list:
        model = Ridge(alpha=alpha)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        score = mean_absolute_error(y_val, y_pred)

        if score < best_score:
            best_score = score
            best_model = model
            best_alpha = alpha

    return best_model, best_alpha




def test_svm(X_test, y_test, clf, metric="accuracy"):
    if metric == "accuracy":
        y_test_pred = clf.predict(X_test)
        test_acc = accuracy_score(y_test, y_test_pred)
    elif metric == "roc_auc":
        y_test_pred = clf.decision_function(X_test)
        test_acc = roc_auc_score(y_test, y_test_pred)
    elif metric == "mae":
        y_pred = clf.predict(X_test)
        test_acc = mean_absolute_error(y_test, y_pred)

    return test_acc




def pca_transform_train(X, n_components):
    # Center the data
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    # Compute covariance matrix
    cov = np.cov(X_centered, rowvar=False)

    # Compute eigenvalues and eigenvectors
    eigvals, eigvecs = np.linalg.eigh(cov)

    # Sort eigenvectors by descending eigenvalues
    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]
    eigvecs = eigvecs[:, :n_components]

    return eigvecs

def apply_pca(X, eigvecs):
    # Center the data
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    X_pca = X_centered @ eigvecs

    return X_pca

