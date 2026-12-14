# yolov8泥石流数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f17f570c85b14af7a519d08afb77edda.png)
6653张
泥石流目标检测数据集，6653张，23000标注，提供yolo和voc两种标注方式
标注数量：
debris-flow: 11111
muddy: 634
rock: 11487
图像数量：
image num: 6653![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/254d1e5336e04630b1a23608745bafa3.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/14db977bcfe0455998de02ad1b99d04a.png)
实现泥石流目标检测任务，我们可以使用YOLOv5模型来进行目标检测。数据集包含6653张图像和23000个标注，分为三个类别：`debris-flow`, `muddy`, 和 `rock`。使用YOLOv5来完成这个任务。

### 目录结构
首先，确保你的项目目录结构如下：
```
/mudflow_detection_project
    /datasets
        /train
            /images
                *.jpg
            /labels
                *.txt
        /valid
            /images
                *.jpg
            /labels
                *.txt
    /scripts
        train.py
        datasets.py
        config.yaml
        requirements.txt
```

### config.yaml
配置文件 `config.yaml` 包含训练参数、数据路径等信息。

```yaml
# config.yaml
train: ../datasets/train/images/
val: ../datasets/valid/images/

nc: 3
names: ['debris-flow', 'muddy', 'rock']
```

### requirements.txt
列出所有需要安装的Python包。

```plaintext
torch>=1.8
torchvision>=0.9
pycocotools
opencv-python
matplotlib
albumentations
labelme2coco
```

### datasets.py
定义数据集类以便于加载泥石流的数据集，并进行数据增强。

```python
import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

class MudflowDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.img_files = list((self.root_dir / 'images').glob('*.jpg'))
        self.label_files = [Path(str(img_file).replace('images', 'labels').replace('.jpg', '.txt')) for img_file in self.img_files]

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        label_path = self.label_files[idx]

        image = Image.open(img_path).convert("RGB")
        boxes = []
        labels = []

        with open(label_path, 'r') as file:
            lines = file.readlines()
            for line in lines:
                class_id, x_center, y_center, width, height = map(float, line.strip().split())
                boxes.append([x_center, y_center, width, height])
                labels.append(int(class_id))

        if self.transform:
            transformed = self.transform(image=np.array(image), bboxes=boxes, class_labels=labels)
            image = transformed['image']
            boxes = transformed['bboxes']
            labels = transformed['class_labels']

        target = {}
        target['boxes'] = torch.tensor(boxes, dtype=torch.float32)
        target['labels'] = torch.tensor(labels, dtype=torch.int64)

        return image, target

# 定义数据增强
data_transforms = {
    'train': A.Compose([
        A.Resize(width=640, height=640),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=180, p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='yolo')),
    'test': A.Compose([
        A.Resize(width=640, height=640),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(format='yolo')),
}
```

### train.py
编写训练脚本来训练YOLOv5模型。

```python


### 解释
1. **模型选择**：使用YOLOv5模型，可以选择不同的版本（如yolov5s, yolov5m, yolov5l, yolov5x）。
2. **类别权重**：计算每个类别的权重，并在损失函数中应用这些权重以平衡类别之间的差异。
3. **数据增强**：使用 `Albumentations` 库进行数据增强，包括翻转、旋转、亮度对比度调整等。
4. **优化器和学习率调度器**：使用AdamW优化器和StepLR学习率调度器来动态调整学习率。
5. **训练过程**：在每个epoch中，更新模型参数并保存模型状态。

### 下一步
根据实际情况调整超参数（如学习率、批量大小、epochs等）以获得更好的性能。此外，可以考虑使用更复杂的模型架构（如 YOLOv5 或 SSD）来进一步提升检测精度。


