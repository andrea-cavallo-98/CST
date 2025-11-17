import numpy as np
import torch 
from torch import nn, optim
from models.vnn import VNN as CovNN
from utils.utils import *
from copy import deepcopy
from data.data_loading import load_dataset



def stability_vnn(dset="synth", 
                     iterations=1, data_path='./', save=False, verbose=False,
                     ):
    
    """
    Run stability experiment
    for VNNs
    """

    all_stab = []
    best_val_acc = -torch.inf
    Best_VNN = None
    best_params = None

    hidden_sizes, hidden_mlp_sizes = [32],[32,16]
    K = 2

    for it in range(iterations):

        Xcov, Xtrain, ytrain, Xval, yval, Xtest, ytest, task_level, F_out, task, metric = load_dataset(dset, seed=it, path=data_path)
        Xcov, Xtrain, Xval, Xtest = torch.FloatTensor(Xcov), torch.FloatTensor(Xtrain), torch.FloatTensor(Xval), torch.FloatTensor(Xtest)
        if task == 'classification':
            ytrain, yval, ytest = torch.LongTensor(ytrain), torch.LongTensor(yval), torch.LongTensor(ytest)
        elif task == 'regression':
            ytrain, yval, ytest = torch.FloatTensor(ytrain), torch.FloatTensor(yval), torch.FloatTensor(ytest)

        if len(Xtrain.shape) == 2:
            Xtrain = Xtrain.unsqueeze(-1)
            Xval = Xval.unsqueeze(-1)
            Xtest = Xtest.unsqueeze(-1)
            Xcov = Xcov.unsqueeze(-1)


        F_in = Xtrain.shape[2]
        bias = True
        dropout = 0.0
        lr = 0.01
        nEpochs = 500

        N = Xtrain.shape[1]
        if Xcov.shape[2] > 1: 
            C = torch.cov(Xcov.permute(0,2,1).reshape(-1, N).T)
        else:
            C = torch.cov(Xtrain.squeeze().T)
        
        C = C / torch.trace(C) 

        VNN = CovNN(          
                    input_size=F_in, 
                    output_size=F_out,
                    hidden_sizes=hidden_sizes, 
                    hidden_mlp_sizes=hidden_mlp_sizes,
                    K=K, 
                    bias=bias, 
                    dropout=dropout,
                    task_level=task_level,
                    node_readout="mean",
                    use_batch_norms=False,
                    use_layer_norms=False,
                    task=task,
                )
        

        if task == "regression":
            Loss = nn.MSELoss()
            MAE = nn.L1Loss()
        elif task == "classification":
            Loss = nn.NLLLoss()

        optimizer = optim.Adam(VNN.parameters(), lr=lr, weight_decay=0.001)

        batchSize = 1000
        nTrainBatches = int(np.ceil(Xtrain.shape[0] / batchSize))
        nValidBatches = int(np.ceil(Xval.shape[0] / batchSize))
        nTestBatches = int(np.ceil(Xtest.shape[0] / batchSize))

        for epoch in range(nEpochs):
            tot_train_loss, tot_train_acc = [], []
            train_perm_idx = torch.randperm(Xtrain.shape[0])

            for batch in range(nTrainBatches):
                thisBatchIndices = train_perm_idx[batch * batchSize : (batch + 1) * batchSize]
                xTrainBatch = Xtrain[thisBatchIndices]
                yTrainBatch = ytrain[thisBatchIndices]
                VNN.train()
                VNN.zero_grad()
                
                yHatTrain = VNN(xTrainBatch, C)
                lossValueTrain = Loss(yHatTrain, yTrainBatch)
                if task == "classification":
                    accTrain = compute_metric(yHatTrain.squeeze(), yTrainBatch, metric)
                else:
                    accTrain = MAE(yHatTrain, yTrainBatch)
                lossValueTrain.backward()
                optimizer.step()
                tot_train_loss.append(lossValueTrain.detach())
                tot_train_acc.append(accTrain)
                if verbose:
                    print(f"""Epoch {epoch}  train loss {tot_train_loss[-1]} train acc {tot_train_acc[-1]}""")

                
            with torch.no_grad():
                VNN.eval()
                val_perm_idx = torch.randperm(Xval.shape[0])
                tot_val_acc = []
                for batch in range(nValidBatches):
                    thisBatchIndices = val_perm_idx[batch * batchSize : (batch + 1) * batchSize]
                    xValBatch = Xval[thisBatchIndices]
                    yValBatch = yval[thisBatchIndices]

                    yHatValid = VNN(xValBatch, C)
                    Valid_Loss = Loss(yHatValid.squeeze(), yValBatch)
                    if task == "classification":
                        accVal = compute_metric(yHatValid.squeeze(), yValBatch, metric)
                    else:
                        accVal = -MAE(yHatValid.squeeze(), yValBatch).detach() # negative such that we look for the maximum loss
                    tot_val_acc.append(accVal)
                tot_val_acc = torch.tensor(tot_val_acc)
                if verbose:
                    print(f"""Epoch {epoch} val acc {tot_val_acc[-1]}""")
                if tot_val_acc.mean() > best_val_acc:
                    best_val_acc = tot_val_acc.mean()
                    Best_VNN = deepcopy(VNN)
                    best_params = (hidden_sizes, hidden_mlp_sizes, K)
                    
                if verbose: 
                    print(f"""Epoch {epoch} train loss {sum(tot_train_loss)} val loss {Valid_Loss} train acc {sum(tot_train_acc)/nTrainBatches} val acc {tot_val_acc.mean()}""")

        VNN = deepcopy(Best_VNN)
        VNN.eval()


        test_perm_idx = torch.randperm(Xtest.shape[0])
        tot_test_acc = []
        with torch.no_grad():
            for batch in range(nTestBatches):
                thisBatchIndices = test_perm_idx[batch * batchSize : (batch + 1) * batchSize]
                xtestBatch = Xtest[thisBatchIndices]
                ytestBatch = ytest[thisBatchIndices]

                yHatTest = VNN(xtestBatch, C)
                lossValueTest = Loss(yHatTest.squeeze(), ytestBatch.squeeze())
                if task == "classification":
                    acc = compute_metric(yHatTest.squeeze(), ytestBatch, metric).item()
                else:
                    acc = MAE(yHatTest.squeeze(), ytestBatch.squeeze()).detach()
                tot_test_acc.append(acc)


        if verbose:
            print("Loss value test: ", lossValueTest.item(), " test accuracy ", torch.tensor(tot_test_acc).mean())

        step_size = Xcov.shape[0] // 100
        i_range = np.arange(Xcov.shape[1]+1, Xcov.shape[0]+step_size, step_size)
        all_accs = []

        old_C = C.clone()

        for i in i_range:
            Xtrain_pert = Xcov[-i:]
            if Xtrain_pert.shape[2] > 1: 
                C = torch.cov(Xtrain_pert.permute(0,2,1).reshape(-1, N).T)
            else:
                C = torch.cov(Xtrain_pert.squeeze().T)
            C = C / torch.trace(C) 

            test_perm_idx = torch.randperm(Xtest.shape[0])
            tot_test_acc = []
            with torch.no_grad():
                for batch in range(nTestBatches):
                    thisBatchIndices = test_perm_idx[batch * batchSize : (batch + 1) * batchSize]
                    xtestBatch = Xtest[thisBatchIndices]
                    ytestBatch = ytest[thisBatchIndices]

                    yHatTest = VNN(xtestBatch, C)
                    lossValueTest = Loss(yHatTest.squeeze(), ytestBatch.squeeze())
                    if task == "classification":
                        acc = compute_metric(yHatTest.squeeze(), ytestBatch, metric).item()
                    else:
                        acc = MAE(yHatTest.squeeze(), ytestBatch.squeeze()).detach()
                    tot_test_acc.append(acc)
            
            all_accs.append(torch.tensor(tot_test_acc).mean().item())
            if verbose:
                print(f"N Samples: {Xtrain_pert.shape[0]} test acc {torch.tensor(tot_test_acc).mean()} C diff: {((old_C - C)**2).sum()}")

    
        if save:
            torch.save(torch.tensor(all_accs), f"out/stability_vnn_{it}_{dset}.pt")
            torch.save(best_params, f"out/vnn_best_params_{it}_{dset}.pt")
        
        all_stab.append(torch.tensor(all_accs))
    
    return all_stab

