import matplotlib.pyplot as plt
from PIL import Image
import torch
from model import UNet_new
import numpy as np
import cv2
from data.data_utils import load_img

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备
image_size = 512


def predict():
    print('[INFO] loading network...')
    model = UNet_new()
    model.load_state_dict(
        torch.load('result/torch_new_aug_50epoch_32batch/model_torch.pt'))
    model.to(device)
    model.eval()

    stride = 512  # 步长
    # test_set = os.listdir('image/test_data')
    test_set = ['test.png']
    for n in range(len(test_set)):
        # path = 'image/test_data/' + test_set[n]
        path = test_set[n]  # 测试图片路径
        image = load_img(path)  # 加载测试图片
        h, w, _ = image.shape  # 图片形状
        # 进行padding操作
        padding_h = (h // stride) * stride
        padding_w = (w // stride) * stride
        padding_img = np.zeros((padding_h, padding_w, 3), dtype=np.float32)
        padding_img[0:h, 0:w, :] = image[:, :, :]
        # padding_img = padding_img.astype('float') / 255

        # print(f'src:{padding_img.shape}')
        mask_whole = np.zeros((padding_h, padding_w), dtype=np.uint8)  # 存储分割结果

        # 按每个步长进行预测，每次预测512*512大小的部分
        for i in range(padding_h // stride):
            for j in range(padding_w // stride):
                crop = padding_img[:, i * stride:i * stride + image_size,
                                   j * stride:j * stride + image_size]  # 输入图像
                crop = np.expand_dims(crop, axis=0)  # 添加batch维度
                crop = torch.tensor(crop, device=device).permute((0, 3, 1, 2))
                # print(f'crop:{crop.shape}')

                output = model(crop)  # 预测

                output = torch.softmax(output, dim=1)
                # print(output)
                output = torch.argmax(output, dim=1)
                output = output.cpu().numpy()
                output = np.squeeze(output)

                # print(output)
                # 存储预测结果
                mask_whole[i * stride:i * stride + image_size,
                           j * stride:j * stride + image_size] = output[:, :]
        cv2.imwrite(f'result/pre.png', mask_whole[0:h, 0:w])  # 保存预测结果
        plt.imsave('result/result_image.png', mask_whole)
        plt.imshow(mask_whole)
        plt.show()


def show_result_in_test():
    img = Image.open('test.png')
    pre = Image.open('result/未整理/result_image.png')
    # 将图片转换为支持透明度的RGBA模式
    pre = pre.convert("RGBA")

    # 获取图片数据，以便直接操作像素
    data = pre.getdata()

    new_data = []
    for item in data:
        # 修改透明度，这里以减半为例。item[3]是原始alpha值。
        new_data.append((item[0], item[1], item[2],
                         int(item[3] * 0.5)))  # 这里0.5代表透明度降低至原来的一半

    pre.putdata(new_data)

    # 创建一个新的图片，用于存储结果
    output = Image.new("RGBA", img.size)
    output.paste(img, (0, 0))
    output.paste(pre, (0, 0), mask=pre)  # 使用overlay的alpha通道作为掩码

    # 保存结果图片
    output.save("res.png", "PNG")


if __name__ == '__main__':
    predict()
    # show_result_in_test()
