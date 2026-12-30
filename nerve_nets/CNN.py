import  torch

### 构造卷积层和全连接层
### 在forward函数中前向传播

class CNN(torch.nn.Module):
    # 构造函数
    def __init__(self):
        super(CNN,self).__init__()
        self.conv = torch.nn.Sequential(
            # 1. 卷积操作
            torch.nn.Conv2d(
                in_channels=1,
                out_channels=32,    # 进行32次卷积操作，输出图为32张
                kernel_size=5,      # 卷积核为 5×5
                stride=1,           # 边缘填充 1
                padding=2           # 步长 2
            ),

            # 2. 归一化BN层
            torch.nn.BatchNorm2d(
                num_features=32
            ),
            # 3. 激活层 Relu 函数
            torch.nn.ReLU(),
            # 4. 最大池化
            torch.nn.MaxPool2d(2)   # 14 * 14
        )

        # 计算输入节点公式
        # 输入特征图 ：28 * 28
        # 卷积核 ： 5
        # 步长 ：2
        # 边缘填充： 1
        # 目标特征图高度：h2 = (28-5+2*2)/1+1 = 28
        # 目标特征图宽度：w2 = h2 = 28
        # 最大池化: 2  所以输出： 14*14
        # 进行: 32次卷积
        # 节点： 14*14*32


        # 线性全连接操作
        # fc层
        self.fc = (
            torch.nn.Linear(in_features=14*14*32,out_features=10))  # 0~9 输出内容一共有10种可能

    # 前向传播
    def forward(self, x):
        out = self.conv(x)
        # 将图像数据展开成一维
        # 输入张量(n ,c ,h ,w)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out






