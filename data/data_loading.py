import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_dataset(name, seed=42, path='data/datasets', 
                 labeled_train_size=1/6, valtest_size=0.4, test_size=0.5):

    metric = None

    if name == "abide":
        X = np.load("data/datasets/abide/X_age.npy") # Shape T x N
        y = np.load("data/datasets/abide/y_age.npy")

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        Xlabunlab, Xvaltest, ylabunlab, yvaltest = train_test_split(X, y, test_size=valtest_size, random_state=seed)
        Xval, Xtest, yval, ytest = train_test_split(Xvaltest, yvaltest, test_size=test_size, random_state=seed)
        Xunlabeled, Xtrain, _, ytrain = train_test_split(Xlabunlab, ylabunlab, test_size=labeled_train_size, random_state=seed)
        Xunlabeled = np.concatenate((Xunlabeled, Xtrain))

        task = "regression"
        task_level = "graph"
        metric = "mae"
        F_out = 1

    
    elif name == "ppmi":
        X = np.load("data/datasets/ppmi/X.npy") # Shape T x N
        y = np.load("data/datasets/ppmi/y.npy")

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        Xlabunlab, Xvaltest, ylabunlab, yvaltest = train_test_split(X, y, test_size=valtest_size, random_state=seed)
        Xval, Xtest, yval, ytest = train_test_split(Xvaltest, yvaltest, test_size=test_size, random_state=seed)
        Xunlabeled, Xtrain, _, ytrain = train_test_split(Xlabunlab, ylabunlab, test_size=labeled_train_size, random_state=seed)
        Xunlabeled = np.concatenate((Xunlabeled, Xtrain))

        task = "regression"
        task_level = "graph"
        metric = "mae"
        F_out = 1


    elif name.startswith("adni"):
        X = np.load(f"data/datasets/adni/X_{name}_age.npy") # Shape T x N
        y = np.load(f"data/datasets/adni/y_{name}_age.npy")

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        Xlabunlab, Xvaltest, ylabunlab, yvaltest = train_test_split(X, y, test_size=valtest_size, random_state=seed)
        Xval, Xtest, yval, ytest = train_test_split(Xvaltest, yvaltest, test_size=test_size, random_state=seed)
        Xunlabeled, Xtrain, _, ytrain = train_test_split(Xlabunlab, ylabunlab, test_size=labeled_train_size, random_state=seed)
        Xunlabeled = np.concatenate((Xunlabeled, Xtrain))

        task = "regression"
        task_level = "graph"
        metric = "mae"
        F_out = 1


    elif name.startswith("synth_tail"):

        tail = float(name.split("_")[-1])

        X = np.load(f"data/datasets/synth_tail/X_{tail}.npy") # Shape T x N
        y = np.load(f"data/datasets/synth_tail/y_{tail}.npy")

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        Xlabunlab, Xvaltest, ylabunlab, yvaltest = train_test_split(X, y, test_size=valtest_size, random_state=seed)
        Xval, Xtest, yval, ytest = train_test_split(Xvaltest, yvaltest, test_size=test_size, random_state=seed)
        Xunlabeled, Xtrain, _, ytrain = train_test_split(Xlabunlab, ylabunlab, test_size=labeled_train_size, random_state=seed)
        Xunlabeled = np.concatenate((Xunlabeled, Xtrain))

        task = "regression"
        task_level = "graph"
        metric = "mae"
        F_out = 1

    else:
        raise NotImplementedError(f"Dataset {name} not available")
    

    return Xunlabeled, Xtrain, ytrain, Xval, yval, Xtest, ytest, task_level, F_out, task, metric

