"""
Scripts related to dataset PhysioNet Challenge 2012.

For more information please refer to:
https://github.com/WenjieDu/TSDB/tree/main/dataset_profiles/physionet_2012

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os

import pandas as pd
from tqdm import *

from ..utils.logging import logger


def load_mimic_iii(local_path):
    """Load dataset PhysioNet Challenge 2012, which is a time-series classification dataset.

    Parameters
    ----------
    local_path : str,
        The local path of dir saving the raw data of PhysioNet Challenge 2012.

    Returns
    -------
    data : dict
        A dictionary contains X and y:
            X : pandas.DataFrame,
                Time-series feature vectors.
            y : pandas.Series,
                Classification labels.

    Notes
    -----
    The preprocessing workflow is the same with the one used in paper :cite:`du2023SAITS`.
    All samples contain 48 time steps. Truncated if the sample has more than 48 steps. Padded if
    the sample has less than 48 steps. Static features such as 'Age', 'Gender', 'ICUType', 'Height',
    are removed. Column 'Time' also gets removed. Following 12 samples are dropped because of containing
    no time-series information at all: 147514, 142731, 145611, 140501, 155655, 143656, 156254, 150309,
    140936, 141264, 150649, 142998.
    """

    # iterate over all samples

    all_recordID = []
    df_collector = []
    for filename in tqdm(os.listdir(local_path)):
        recordID = int(filename.split("_")[0])  # 用_分割取第一部分
        with open(os.path.join(local_path, filename), "r") as f:
            df_temp = pd.read_csv(f, sep=',')
        if df_temp.shape[0] < 48:
            continue

        all_recordID.append(recordID)  # only count valid recordID
        df_temp["RecordID"] = recordID
        df_temp = df_temp.iloc[
                  :48
                  ]  # only take 48 hours, some samples may have more records, like 49 hours

        df_collector.append(df_temp)
    df = pd.concat(df_collector, sort=True)

    data = {
        "data": df,
        "static_features": ["Capillary refill rate", "Fraction inspired oxygen", "Glascow coma scale eye opening",
                            "Glascow coma scale motor response", "Glascow coma scale total",
                            "Glascow coma scale verbal response", "Height", "Weight", "Hours"],
        # "static_features": ["Hours"],
    }
    return data
