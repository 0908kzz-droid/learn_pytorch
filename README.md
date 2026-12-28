##  这是一篇关于`python`以及`pytorch`的学习笔记



### :one: **`MNIST`数据集**

* 是手写数字识别数据集 (0~9)

* 组成

  > 训练集`train set`
  >
  > 测试集`test set`

* 包含信息

  > | 属性     | 数值               |
  > | -------- | ------------------ |
  > | 图片宽度 | 28                 |
  > | 图片高度 | 28                 |
  > | 通道数   | 1（灰度图）        |
  > | 像素值   | 0～255（原始图像） |
  > | 类别数量 | 10                 |

### :two:环境构建以及安装包需求

* [`anaconda`配置](https://www.anaconda.com/download?installer=miniconda)(这里个人感觉`miniconda`足够了，如果空间不够充足可以考虑一下)

  > *`butbut`*如果下载`miniconda`是没有像`anaconda`那样的图形交互界面的，需要了解一下基本的指令
  >
  > [:point_right:想试试`miniconda`可以看这里](https://www.bilibili.com/video/BV11Nb46REKq/?spm_id_from=333.337.search-card.all.click&vd_source=9f50977b0c20de9ef957ffcf949e6d17)

  

* `pycharm`按照老师的教程即可

  

* 使用`conda`进行包管理

  以上准备工作就绪后，打开命令提示符（终端）后，会有`(base)`出现在路径前

```bash
# 创建环境并激活
conda create -n learn_py python=3.14
conda activate learn_py
# 配置requirements.txt（一键安装脚本，一般放置在项目根目录）配置好后运行
python -m pip install -r requirements.txt

```

后期补充：如果在测试环节中出现报错“缺少依赖”，可通过以下指令对症下药

```bash
python -m pip install matplotlib # 只是举例，requirements.txt 已经写好了
```



###  当前结构

```bash
nerve_nets
├── README.md
├── mnist
│   └── MNIST
│       └── raw
└── pytorch_mnist.py
```

有点简陋了，由于是入门笔记，随着学习也会不断更新的
