# Data preprocessing. Tedious, but PyPOTS can help.
import numpy as np
from sklearn.preprocessing import StandardScaler
from pygrinder import mcar
import tsdb
import benchpots
import h5py
from torch import tensor
# from ..extension import tsdb
# from ..extension import benchpots
# Model training. This is PyPOTS showtime.
from pypots.imputation import SAITS
from pypots.imputation import CSDI
from pypots.utils.metrics import calc_mae


def save_each_set(saving_path, name, data):
    with h5py.File(saving_path, "w") as handle:  # 打开文件--重命名
        if name in ["train"]:
            handle.create_dataset("X", data=data["X"].astype(np.float32))
        if name in ["val"]:
            handle.create_dataset("X", data=data["X"].astype(np.float32))
            handle.create_dataset("X_ori", data=data["X_ori"].astype(np.float32))


data = benchpots.datasets.preprocess_physionet2012(subset="all", rate=0.1)
trainset = {"X": data["train_X"]}
testset = {"X": data["test_X"]}
valset = {"X": data["val_X"], "X_ori": data["val_X_ori"]}

# save_each_set("Dataset/physionet_2012/2012_train.h5", "train", trainset)
# save_each_set("Dataset/physionet_2012/2012_val.h5", "val", valset)

csdi = CSDI(n_steps=48, n_features=37, n_layers=5, n_heads=8, n_channels=128, d_time_embedding=32,
            d_feature_embedding=32, d_diffusion_embedding=256, batch_size=128, epochs=100, patience=30)
# Here I use the whole dataset as the training set because ground truth is not visible to the model, you can also split it into train/val/test sets
csdi.fit(trainset, valset)  # train the model on the dataset

imputation = csdi.impute(testset).squeeze(1)  # impute the originally-missing values and artificially-missing values
indicating_mask = (~np.isnan(data["test_X_ori"])) ^ (
    ~np.isnan(data["test_X"]))  # indicating mask for imputation error calculation
csdi.save("save_it_here/csdi_physionet2012.pypots")  # save the model for future use
mae = calc_mae(imputation, np.nan_to_num(data["test_X_ori"]),
               indicating_mask)  # calculate mean absolute error on the ground truth (artificially-missing values)
print(mae)

# # saits.load("save_it_here/saits_physionet2012.pypots")  # reload the serialized model file for following imputation or training
