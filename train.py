from data.datasets import ListDateset
from torch.utils.data import DataLoader
import argparse
import matplotlib.pyplot as plt
import torch
from model import UNet_new
from tqdm import tqdm
import numpy as np
import sys
import time

parser = argparse.ArgumentParser()

parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
parser.add_argument("--batch_size", type=int, default=8, help="批次大小")
parser.add_argument("--n_cpu", type=int, default=1, help="加载batch数据的CPU个数")
parser.add_argument("--learning_rate", type=float, default=0.0001, help="学习率")
parser.add_argument("--data_root", type=str, default="data/0.9/", help="数据根目录")
parser.add_argument("--device",
                    type=str,
                    default="gpu",
                    help="训练设备('gpu' 或 'cpu')")
opt = parser.parse_args()

if opt.device == "gpu" and torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


def train_epoch(net, train_loader, optimizer, criterion, epoch):
    total_loss = 0
    total_accuracy = 0
    net.train()
    loop = tqdm(train_loader, total=len(train_loader))
    for img, label in loop:
        img = img.to(device).permute((0, 3, 1, 2))
        label = label.to(device).long()
        output = net(img)  # 预测输出

        loss = criterion(output, label)  # 计算损失
        optimizer.zero_grad()  # 梯度归零
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数

        total_loss += loss.item()

        # 计算准确率
        res = torch.softmax(output, dim=1)  # 获取概率分布
        res = torch.argmax(res, dim=1)  # 获取预测类别
        correct = (res == label).sum().item()  # 预测正确的像素个数
        total_accuracy += correct / label.numel()  # 准确率

        loop.set_description(f'Epoch [{epoch}/{opt.epochs}]')
        loop.set_postfix(loss=loss.item())

    return total_loss / len(train_loader), total_accuracy / len(train_loader)


def evaluate(net, val_loader, criterion):
    # 验证模型
    net.eval()
    total_loss = 0
    total_accuracy = 0
    with torch.no_grad():
        for img, label in val_loader:
            img = img.to(device).permute((0, 3, 1, 2))
            label = label.to(device).long()
            output = net(img)
            loss = criterion(output, label)
            total_loss += loss.item()

            res = torch.softmax(output, dim=1)
            res = torch.argmax(res, dim=1)
            correct = (res == label).sum().item()
            total_accuracy += correct / label.numel()
    return total_loss / len(val_loader), total_accuracy / len(val_loader)


def train():
    net = UNet_new()  # 模型
    net.to(device)

    train_set = ListDateset(opt.data_root + 'train.txt')
    val_set = ListDateset(opt.data_root + 'val.txt')

    print(f'The number of train image is {len(train_set)}')
    print(f'The number of val image is {len(val_set)}')

    train_loader = DataLoader(train_set,
                              batch_size=opt.batch_size,
                              shuffle=True)
    val_loader = DataLoader(val_set, batch_size=opt.batch_size, shuffle=True)

    optimizer = torch.optim.Adam(net.parameters(), lr=opt.learning_rate)  # 优化器
    criterion = torch.nn.CrossEntropyLoss()  # 交叉熵损失函数

    total_train_loss = []  # 记录每一轮训练损失
    total_train_acc = []  # 记录每一轮训练准确率
    total_val_loss = []  # 记录每一轮验证损失
    total_val_acc = []  # 记录每一轮验证准确率
    best_val_loss = float('inf')

    for epoch in range(1, opt.epochs + 1):
        train_loss, train_acc = train_epoch(net, train_loader, optimizer,
                                            criterion, epoch)
        val_loss, val_acc = evaluate(net, val_loader, criterion)

        print(f'Epoch: {epoch} - Train_loss: {train_loss:.4f} - '
              f'Train_acc: {train_acc:.3f} -  Val_loss: {val_loss:.4f} - '
              f'val_acc: {val_acc:.3f}')

        total_train_loss.append(train_loss)
        total_train_acc.append(train_acc)
        total_val_loss.append(val_loss)
        total_val_acc.append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(net.state_dict(), 'checkpoint.pt')

    print('Train finish!')

    plt.style.use('ggplot')
    plt.figure()
    plt.plot(np.arange(0, opt.epochs), total_train_loss, label='train_loss')
    plt.plot(np.arange(0, opt.epochs), total_train_acc, label='train_acc')
    plt.plot(np.arange(0, opt.epochs), total_val_loss, label='val_loss')
    plt.plot(np.arange(0, opt.epochs), total_val_acc, label='val_acc')

    plt.xlabel('Epoch #')
    plt.ylabel('Loss/Accuracy')
    plt.legend(loc='center left')
    plt.savefig('train_plot.png')


if __name__ == '__main__':
    log_file = open('out.log', 'a', buffering=1)
    sys.stdout = log_file
    print("---------LOG at {}---------".format(
        time.strftime('%Y-%m-%d %H:%M:%S')))
    train()
