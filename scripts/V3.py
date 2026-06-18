import torch
import torchvision.models as models

# 检查设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 获取 MobileNetV3-Large 模型
# pretrained=True 会自动下载官方的 Large 版本预训练权重
mobilenet_v3_large = models.mobilenet_v3_large(pretrained=True)

# 移动到 GPU (如果可用)
mobilenet_v3_large = mobilenet_v3_large.to(device)

print("✅ MobileNetV3-Large 模型加载成功！")
