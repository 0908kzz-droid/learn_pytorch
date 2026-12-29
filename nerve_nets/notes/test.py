### 查看cuda是否安装成功

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x = torch.randn(1000, 1000).to(device)

print(x.device)
print("PyTorch版本：", torch.__version__)
print("CUDA版本：", torch.version.cuda)
print("cuDNN版本：", torch.backends.cudnn.version())
print("GPU名称：", torch.cuda.get_device_name(0))