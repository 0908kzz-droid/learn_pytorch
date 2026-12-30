import torch
import torchvision.datasets as dataset
import torchvision.transforms as transforms
import torch.utils.data as data_utils
# from torchvision.datasets import mnist

from CNN import CNN         # 自己创建的类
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

#///////////////创建CNN对象////////////////
cnn = CNN()
# 如果安装了cuda,可加上下一句
cnn = cnn.cuda()

#==================损失函数================
loss_func = torch.nn.CrossEntropyLoss()
#==================优化函数==============================
optimizer =torch.optim.Adam(cnn.parameters(), lr=0.01)      # 传入cnn的所有参数，提交学习率

# 遍历数组，enumerate()遍历函数
# ===================训练过程========================

# epoch一次训练数据全部训练一遍
#
# for epoch in range(10):
#     for index, (images, labels) in enumerate(train_loader):
#         # print(index)
#         # print(images)
#         # print(labels)
#         # cnn(images)
#
#         # 有cuda可以加下两句
#         images = images.cuda()
#         labels = labels.cuda()
#
#         # 前向传播
#         outputs = cnn(images)
#         # 传入输出层节点和其真实标签来计算损失函数
#         loss = loss_func(outputs, labels)
#         # 清空梯度
#         optimizer.zero_grad()
#         # 反向传播
#         loss.backward()
#         optimizer.step()
#         print(
#             "当前为第{}轮，当前批次为{}/{}，loss 为".format(epoch+1,index+1, len(train_data) // 64),
#             loss.item()
#         )
#         if index+1 == 60:
#             break
#     break


# =================测试集验证=======================
loss_test = 0
for index2,(images,labels) in enumerate(test_loader):
    images = images.cuda()
    labels = labels.cuda()
    outputs = cnn(images)
    print(outputs)
    # print(outputs.max(1))
    print(outputs.size())
    print(labels.size())
    loss_test += loss_func(outputs, labels)
    _,pred = outputs.data.max(1)
    print(pred)
    break