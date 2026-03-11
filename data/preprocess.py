import os
import random
import shutil
import cv2
import Augmentor


def remove_label():
    percentage = 0.9
    p = 0
    tf = []
    labels = os.listdir('data/all/train_data')
    for item in labels:
        label = cv2.imread(f'data/train_label/{item}', cv2.IMREAD_GRAYSCALE)
        index0 = 0
        index1 = 0
        index2 = 0
        index3 = 0
        [rows, cols] = label.shape
        for i in range(rows):
            for j in range(cols):
                if label[i][j] == 0:
                    index0 += 1
                elif label[i][j] == 1:
                    index1 += 1
                elif label[i][j] == 2:
                    index2 += 1
                elif label[i][j] == 3:
                    index3 += 1
        ImageSize = 512 * 512
        print(index0, index1, index2, index3)
        if index0 / ImageSize < percentage and index1 / ImageSize < percentage and index2 / ImageSize < percentage and index3 / ImageSize < percentage:
            p += 1
            tf.append(item)

    for i in tf:
        fold = f'image/{percentage}'
        if not os.path.exists(fold):
            os.makedirs(fold)
        fold_image = f'image/{percentage}/image/'
        if not os.path.exists(fold_image):
            os.makedirs(fold_image)
        fold_label = f'image/{percentage}/train_label/'
        if not os.path.exists(fold_label):
            os.makedirs(fold_label)
        shutil.copy(f'data/all/train_data/{i}', f'data/{percentage}/image/{i}')
        shutil.copy(f'data/train_label/{i}', f'data/{percentage}/train_label/{i}')
    print(p / 562)


def train_val_split():
    train_percentage = 0.7
    f0 = None
    for files in os.walk('data/0.9/image', topdown=False):
        f0 = files
    total_num = len(f0[2])
    train_num = int(total_num * train_percentage)
    val_num = int(total_num * (1 - train_percentage))

    total_list = range(total_num)
    train_list = random.sample(total_list, train_num)
    print(f'train size:{train_num}')
    print(f'val size:{val_num}')
    f_train = open('data/0.9/train.txt', 'w')
    f_val = open('data/0.9/val.txt', 'w')
    for i in total_list:
        name = f0[2][i] + '\n'
        if i in train_list:
            f_train.write(name)
        else:
            f_val.write(name)
    f_train.close()
    f_val.close()


def img_augment():
    # 定义原始图像和标签的路径
    image_dir = "data/0.9/image"
    mask_dir = "data/0.9/label"
    output_dir = "augment_data"

    # 创建Pipeline对象，并指定输出目录
    p = Augmentor.Pipeline(
        source_directory=image_dir,  # 图像路径
        output_directory=output_dir  # 增强后的数据保存路径
    )

    # 添加标签路径（ground truth）
    p.ground_truth(mask_dir)  # 标签文件路径

    # 设置随机种子
    p.random_seed = 42

    # 添加增强操作
    p.rotate(probability=0.8, max_left_rotation=10, max_right_rotation=10)  # 随机旋转
    p.flip_left_right(probability=0.5)  # 水平翻转
    p.flip_top_bottom(probability=0.5)  # 垂直翻转
    p.random_distortion(  # 弹性扭曲
        probability=0.3,
        grid_width=4,
        grid_height=4,
        magnitude=5
    )
    # 随机亮度增强/减弱，min_factor, max_factor为变化因子，决定亮度变化的程度
    p.random_brightness(probability=0.1, min_factor=0.7, max_factor=1.2)

    # 随机颜色/对比度增强/减弱
    p.random_color(probability=0.1, min_factor=0.7, max_factor=1.2)
    p.random_contrast(probability=0.1, min_factor=0.7, max_factor=1.2)

    p.skew_tilt(probability=0.3, magnitude=0.3)  # 透视形变（倾斜）
    p.shear(probability=0.2, max_shear_left=10, max_shear_right=10)  # 错切变换

    # 生成增强后的数据（生成200张图像）
    p.sample(1000)  # 每次调用会生成指定数量的图像


if __name__ == '__main__':
    train_val_split()
