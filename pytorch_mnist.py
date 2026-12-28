import torch
import torchvision.datasets as dataset

import torchvision.transforms as transforms
from bokeh import download

import torch.utils.data as data_utils

# ##预处理
# ===================数据加载=======================

train_data = dataset.MNIST(
    root='./mnist',
    train=True,
    transform=transforms.ToTensor(),
    download = True
)

test_data = dataset.MNIST(
    root='./mnist',
    train=False,
    transform=transforms.ToTensor(),
    download = True
)

# print(train_data)
# print(test_data)

# =================分批加载=================


train_loader = data_utils.DataLoader(
    train_data,
    # 分批加载，每次64份，提升效率
    batch_size=64,
    # 打乱数据，提高模型泛化能力
    shuffle=True
)


test_loader = data_utils.DataLoader(
    test_data,
    batch_size=64,
    shuffle=True)
#
# print(train_loader)
# print(test_loader)

# 遍历数组，enumerate()遍历函数
for index ,(images,labels) in enumerate(train_loader):
    print(index)
    print(images)
    print(labels)
    break