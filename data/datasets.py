from torch.utils.data import Dataset
import os
import random
import numpy as np
from data_utils import load_img


class ListDateset(Dataset):

    def __init__(self, list_path):
        self.list_path = os.path.dirname(list_path)
        with open(list_path, 'r') as f:
            self.img_files = f.readlines()

    def __getitem__(self, idx):
        img_name = self.img_files[idx][:-1]
        img = load_img(self.list_path + '/image/' + img_name)
        # label_url = '_groundtruth_(1)_train_data' + url[19:]  # 获取标签文件名
        label = load_img(self.list_path + '/label/' + img_name, grayscale=True)
        return img.astype(np.float32), label.astype(np.float32)

    def __len__(self):
        return len(self.img_files)
