水电站、水库、大坝、水利工程等关键区域的智能巡检、安全监控、非法闯入检测利用YOLO模型训练无人机巡视视角人车检测数据集  无人机车辆检测数据集
@[toc]
代码示例，仅供参考学习使用。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c3bcedf86b6840be96b6fd4b98428c0a.png)

### **无人机巡视视角人车检测数据集**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 无人机巡视视角人车检测数据集 |
| **主要用途** | 水电站、水库等场景的空中视角目标检测 |
| **适用任务** | 目标检测（Object Detection） |
| **图像数量** | 2,800+ 张（精确数量需根据实际统计） |
| **图像格式** | `.jpg` |
| **标注格式** | `.xml`（PASCAL VOC 格式） |
| **标签对应** | 每张 `.jpg` 图像均配有同名 `.xml` 标注文件，一一对应 |
| **目标类别** | 人（person）、车（vehicle）等（具体类别以实际标注为准） |
| **拍摄视角** | 无人机空中俯视视角 |
| **应用场景** | 水电站、水库、大坝、水利工程等关键区域的智能巡检、安全监控、非法闯入检测等 |
| **数据特点** | 高空视角、小目标较多、复杂背景、光照变化多样 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fe0d858f79694b79be35a7ac4e22be67.png)

### **数据集结构示例**

```
drone_inspection_dataset/
├── images/
│   └── img_0001.jpg
│   └── img_0002.jpg
│   └── ...
├── labels/
│   └── img_0001.xml
│   └── img_0002.xml
│   └── ...
```

---

### **说明**

- 该数据集适用于训练 YOLO、Faster R-CNN、SSD 等主流目标检测模型。
- 可通过工具（如 `labelImg`）查看 `.xml` 标注内容，或转换为 YOLO 格式（`.txt`）用于 YOLO 系列模型训练。
- 建议在训练时进行数据增强（如旋转、缩放、亮度调整），以提升模型在不同环境下的鲁棒性。
你提供的 **无人机巡视视角人车检测数据集**，专用于 **水电站、水库等关键基础设施的空中监控场景**，具有极高的工业应用价值。

---

## ✅ 数据集概览

| 项目 | 内容 |
|------|------|
| **数据集名称** | 无人机巡视视角人车检测数据集 |
| **图像数量** | 2800+ 张（JPG） |
| **标签格式** | XML（Pascal VOC 格式） |
| **任务类型** | 多类别目标检测（人、车） |
| **应用场景** | 水电站/水库周界安防、非法闯入检测、智能巡检 |
| **推荐模型** | YOLOv8（Ultralytics） |

> ⚠️ 当前为 **VOC XML 格式**，需转换为 **YOLO 格式（.txt）** 才能用于 YOLOv8 训练。

---

从 **环境搭建 → VOC转YOLO → 数据划分 → 模型训练 → 推理 → 评估** 的完整流程。

---

# 🚀 一、环境搭建（CUDA + Anaconda + Python + 依赖）

```bash
# 1. 创建虚拟环境
conda create -n drone_detection python=3.9
conda activate drone_detection

# 2. 安装 PyTorch（CUDA 11.8 示例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. 安装 YOLOv8（Ultralytics）
pip install ultralytics

# 4. 安装其他依赖
pip install opencv-python numpy lxml matplotlib tqdm pillow
```

✅ 验证安装：

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())  # 应输出 True
```

---

# 📂 二、数据集结构（原始）

```
drone_dataset_raw/
├── images/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── annotations/
│   ├── img001.xml
│   ├── img002.xml
│   └── ...
```

---

# 🔁 三、VOC XML 转 YOLO 格式脚本

```python
# voc_to_yolo.py
import os
import xml.etree.ElementTree as ET

def convert_voc_to_yolo(voc_dir, yolo_labels_dir, images_dir, class_names):
    os.makedirs(yolo_labels_dir, exist_ok=True)
    class_to_id = {name: i for i, name in enumerate(class_names)}

    for xml_file in os.listdir(voc_dir):
        if not xml_file.endswith('.xml'):
            continue
        xml_path = os.path.join(voc_dir, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        image_name = root.find('filename').text
        if image_name.endswith('.jpg'):
            txt_file = image_name.replace('.jpg', '.txt')
        else:
            txt_file = os.path.splitext(image_name)[0] + '.txt'

        img_width = int(root.find('size/width').text)
        img_height = int(root.find('size/height').text)

        yolo_lines = []
        for obj in root.findall('object'):
            cls_name = obj.find('name').text
            if cls_name not in class_to_id:
                continue
            cls_id = class_to_id[cls_name]

            bndbox = obj.find('bndbox')
            x1 = float(bndbox.find('xmin').text)
            y1 = float(bndbox.find('ymin').text)
            x2 = float(bndbox.find('xmax').text)
            y2 = float(bndbox.find('ymax').text)

            # 转换为 YOLO 格式（归一化）
            x_center = (x1 + x2) / 2 / img_width
            y_center = (y1 + y2) / 2 / img_height
            width = (x2 - x1) / img_width
            height = (y2 - y1) / img_height

            yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

        with open(os.path.join(yolo_labels_dir, txt_file), 'w') as f:
            f.write('\n'.join(yolo_lines))

    print("✅ VOC to YOLO 转换完成！")

# 使用示例
class_names = ['person', 'car']  # 请根据你的实际类别修改
convert_voc_to_yolo(
    voc_dir='drone_dataset_raw/annotations',
    yolo_labels_dir='drone_dataset/labels/all',
    images_dir='drone_dataset_raw/images',
    class_names=class_names
)
```

---

# 🔀 四、划分数据集为 train/val/test

```python
# split_dataset.py
import os
import random
from shutil import copyfile

def split_dataset(images_dir, labels_dir, output_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    os.makedirs(f'{output_dir}/images/train', exist_ok=True)
    os.makedirs(f'{output_dir}/images/val', exist_ok=True)
    os.makedirs(f'{output_dir}/images/test', exist_ok=True)
    os.makedirs(f'{output_dir}/labels/train', exist_ok=True)
    os.makedirs(f'{output_dir}/labels/val', exist_ok=True)
    os.makedirs(f'{output_dir}/labels/test', exist_ok=True)

    images = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_files = images[:n_train]
    val_files = images[n_train:n_train + n_val]
    test_files = images[n_train + n_val:]

    def copy_files(files, phase):
        for f in files:
            # 复制图像
            src_img = os.path.join(images_dir, f)
            dst_img = os.path.join(output_dir, 'images', phase, f)
            copyfile(src_img, dst_img)
            # 复制标签
            label = f.replace('.jpg', '.txt')
            src_label = os.path.join(labels_dir, label)
            dst_label = os.path.join(output_dir, 'labels', phase, label)
            if os.path.exists(src_label):
                copyfile(src_label, dst_label)

    copy_files(train_files, 'train')
    copy_files(val_files, 'val')
    copy_files(test_files, 'test')
    print("✅ 数据集划分完成！")

# 使用示例
split_dataset(
    images_dir='drone_dataset_raw/images',
    labels_dir='drone_dataset/labels/all',
    output_dir='drone_dataset'
)
```

---

# 📄 五、创建 `data.yaml`

```yaml
# drone_dataset/data.yaml
train: drone_dataset/images/train
val: drone_dataset/images/val
test: drone_dataset/images/test

nc: 2
names: ['person', 'car']
```

---

# 🚀 六、训练代码（`train.py`）—— 使用 YOLOv8 官方预训练模型

```python
# train.py
from ultralytics import YOLO

def train_model():
    # 加载预训练模型
    model = YOLO('yolov8m.pt')  # 可换为 yolov8l.pt 提升精度

    # 开始训练
    results = model.train(
        data='drone_dataset/data.yaml',
        epochs=300,
        imgsz=640,
        batch=32,
        name='drone_person_car_yolov8m',
        project='runs/drone',
        device=0,
        workers=8,
        optimizer='AdamW',
        lr0=0.001,
        patience=50,
        augment=True,
        mosaic=1.0,
        mixup=0.2,
        copy_paste=0.3,           # 对小目标（如远处人车）有效
        close_mosaic=30,
        cache='disk',
        val=True
    )
    print("✅ 训练完成！")
    return results

if __name__ == "__main__":
    train_model()
```

> 📌 模型保存路径：`runs/drone/drone_person_car_yolov8m/weights/best.pt`

---

# 🔍 七、推理代码（`infer.py`）

```python
# infer.py
from ultralytics import YOLO
import cv2

def detect_person_car(model_path, source, conf=0.4):
    model = YOLO(model_path)
    results = model(source, conf=conf, imgsz=640, stream=True)

    for r in results:
        im_array = r.plot()
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)

        if isinstance(source, str) and source.endswith(('.jpg', '.png')):
            cv2.imwrite('result_' + os.path.basename(source), im)
            print("✅ 检测结果已保存")
        else:
            cv2.imshow('Drone Detection', im)
            if cv2.waitKey(1) == ord('q'):
                break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    model_path = 'runs/drone/drone_person_car_yolov8m/weights/best.pt'
    detect_person_car(model_path, 'test.jpg')  # 或视频/摄像头
```

---

# 📊 八、评估代码（`evaluate.py`）

```python
# evaluate.py
from ultralytics import YOLO

model = YOLO('runs/drone/drone_person_car_yolov8m/weights/best.pt')
metrics = model.val(data='drone_dataset/data.yaml', split='test', device=0)

print(f"mAP@50: {metrics.box.map50:.4f}")
print(f"mAP@50-95: {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall: {metrics.box.r:.4f}")
```

---



---


