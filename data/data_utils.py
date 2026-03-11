import cv2
import numpy as np


def load_img(path, grayscale=False):
    """
    加载图像
    :param path: 图像路径
    :param grayscale: 是否只加载灰度图
    :return: 图像数据
    """
    if grayscale:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path)
        img = np.array(img, dtype='float') / 255.0  # 归一化到0~1
    return img
