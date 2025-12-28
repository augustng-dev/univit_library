# UniViT - Thư Viện Vision Transformer Hợp Nhất

<div align="center">

**Thư viện Python toàn diện cho các mô hình Vision Transformer của NVIDIA**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-black.svg)](https://github.com/psf/black)

</div>

## Mục lục

- [Tổng quan](#tổng-quan)
- [Tính năng](#tính-năng)
- [Cài đặt](#cài-đặt)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
- [Các mô hình được hỗ trợ](#các-mô-hình-được-hỗ-trợ)
- [Ví dụ](#ví-dụ)
- [Tài liệu API](#tài-liệu-api)
- [Triển khai](#triển-khai)
- [Mở rộng thư viện](#mở-rộng-thư-viện)
- [Đóng góp](#đóng-góp)
- [Giấy phép](#giấy-phép)

## Tổng quan

UniViT là thư viện Python được thiết kế để cung cấp giao diện thống nhất và dễ sử dụng cho các mô hình Vision Transformer của NVIDIA bao gồm FasterViT, RADIO và C-RADIO. Thư viện được xây dựng với các nguyên tắc kỹ thuật phần mềm hiện đại, cung cấp API nhất quán theo phong cách Ultralytics YOLO để tải, suy luận và xuất mô hình một cách liền mạch.

Thư viện trừu tượng hóa sự phức tạp khi làm việc với các kiến trúc mô hình khác nhau trong khi vẫn duy trì quyền truy cập đầy đủ vào các khả năng của mô hình cơ bản. Cho dù bạn cần trích xuất đặc trưng cho các mô hình nền tảng, phân loại với FasterViT, hay suy luận hiệu suất cao với TensorRT, UniViT đều cung cấp phương pháp tiếp cận thống nhất cho tất cả các tác vụ này.

Các mục tiêu thiết kế chính bao gồm kiến trúc sạch tuân theo các nguyên tắc SOLID, xử lý lỗi toàn diện với các exception có ý nghĩa, khả năng xuất mô hình sẵn sàng cho sản xuất, và khả năng mở rộng dễ dàng cho các mô hình và trường hợp sử dụng tùy chỉnh.

## Tính năng

| Tính năng | Mô tả |
|-----------|-------|
| **API Thống nhất** | Giao diện nhất quán cho tất cả các loại mô hình, tương tự như Ultralytics YOLO |
| **Tự động nhận diện** | Tự động nhận dạng mô hình từ registry mà không cần chỉ định loại thủ công |
| **Hỗ trợ Độ chính xác Đa dạng** | FP32, FP16 và lượng tử hóa INT8 với hiệu chuẩn |
| **Xuất TensorRT** | Engine suy luận hiệu suất cao với hình dạng động |
| **Xuất ONNX** | Định dạng ONNX chuẩn với tối ưu hóa và xác thực |
| **Tải Đa định dạng** | Hỗ trợ cho các định dạng .pt, .pth, .onnx và .tensorrt |
| **Sẵn sàng cho Sản xuất** | Tối ưu hóa cho Cloud, edge và desktop |
| **Tối ưu hóa Mô hình** | Pruning, độ chính xác hỗn hợp và hỗ trợ lượng tử hóa |
| **Tiện ích Toàn diện** | Quản lý bộ nhớ, suy luận phân tán và các tiện ích |

## Cài đặt

### Sử dụng uv (Khuyến nghị)

Trình quản lý gói uv được khuyến nghị cho việc cài đặt nhanh hơn và đáng tin cậy hơn.

```bash
# Tạo môi trường ảo mới
uv venv univit-env
source univit-env/bin/activate  # Linux/Mac
# hoặc
.\univit-env\Scripts\activate  # Windows

# Cài đặt UniViT
cd univit_library
uv pip install -e .
```

### Sử dụng pip

```bash
# Cài đặt từ source
cd univit_library
pip install -e .

# Cài đặt với tất cả các dependencies
pip install univit[all]

# Cài đặt với hỗ trợ ONNX
pip install univit[onnx]

# Cài đặt với hỗ trợ TensorRT
pip install univit[tensorrt]
```

### Dependencies Cốt lõi

- Python 3.10 hoặc cao hơn
- PyTorch 2.0 hoặc cao hơn
- torchvision
- timm
- NumPy
- Pillow
- requests

### Dependencies Tùy chọn

- tensorrt: Cho việc xuất và suy luận TensorRT engine
- onnx, onnxruntime: Cho việc xuất và suy luận ONNX
- pycuda: Cho tích hợp TensorRT CUDA

## Bắt đầu nhanh

### Suy luận Cơ bản với FasterViT

```python
from univit import FasterViTAdapter

# Khởi tạo và tải mô hình
model = FasterViTAdapter("faster_vit_0_224")
model.load()

# Dự đoán trên một ảnh đơn lẻ
result = model("path/to/image.jpg")
print(f"Lớp dự đoán: {result['predictions'][0][0]}")
print(f"Độ tin cậy: {result['probabilities'][0][0]:.4f}")
```

### Trích xuất Đặc trưng với RADIO

```python
from univit import RadioAdapter

# Khởi tạo mô hình nền tảng RADIO
model = RadioAdapter("radio_v2_5_b")
model.load()

# Trích xuất đặc trưng
result = model("path/to/image.jpg")
features = result["features"]
print(f"Hình dạng đặc trưng: {features.shape}")  # (1, 768)
```

### Sử dụng Context Manager

```python
from univit import FasterViTAdapter

# Dọn dẹp tài nguyên tự động
with FasterViTAdapter("faster_vit_0_224") as model:
    model.load()
    result = model("image.jpg")
    # Bộ nhớ được tự động giải phóng khi thoát khỏi context
```

### Xử lý Batch

```python
from univit import FasterViTAdapter

model = FasterViTAdapter("faster_vit_0_224")
model.load()

# Xử lý nhiều ảnh một cách hiệu quả
images = ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]
results = model.predict_batch(images, batch_size=2)

for i, result in enumerate(results):
    print(f"Ảnh {i}: Lớp {result['predictions'][0][0]}")
```

## Các mô hình được hỗ trợ

### Mô hình FasterViT

FasterViT cung cấp các vision transformer phân cấp hiệu quả được tối ưu hóa cho suy luận thời gian thực.

| Mô hình | Kích thước Đầu vào | Số lớp | Tham số | Tốc độ |
|---------|-------------------|--------|---------|--------|
| faster_vit_0_224 | 224×224 | 1000 | ~5M | Nhanh nhất |
| faster_vit_1_224 | 224×224 | 1000 | ~8M | Nhanh |
| faster_vit_2_224 | 224×224 | 1000 | ~12M | Trung bình |
| faster_vit_3_224 | 224×224 | 1000 | ~20M | Cân bằng |

### Mô hình RADIO

RADIO là mô hình nền tảng được huấn luyện với nhiều mô hình teacher cho việc trích xuất đặc trưng đa năng.

| Mô hình | Kích thước Đầu vào | Kích thước Đầu ra | Teachers |
|---------|-------------------|-------------------|----------|
| radio_v2_1 | 512×512 | 512 | DFN CLIP, SigLIP, DINOv2 |
| radio_v2_5_b | 768×768 | 768 | DFN CLIP, SigLIP, DINOv2, SAM |
| radio_v2_5_h | 1024×1024 | 1024 | DFN CLIP, SigLIP, DINOv2, SAM, Florence2 |
| eradio_v2 | 512×512 | 768 | Biến thể hiệu quả |

### Mô hình C-RADIO

C-RADIO là biến thể thương mại với khả năng nâng cao và Giấy phép Mở của NVIDIA.

| Mô hình | Kích thước Đầu vào | Kích thước Đầu ra | Giấy phép |
|---------|-------------------|-------------------|----------|
| cradio_v3_b | 1024×1024 | 1024 | Giấy phép Mở của NVIDIA |

## Ví dụ

### Chạy các ví dụ

```bash
# Ví dụ suy luận cơ bản
python examples/basic_examples.py

# Ví dụ xuất mô hình
python examples/export_examples.py

# Ví dụ tối ưu hóa mô hình
python examples/optimization_examples.py

# Ví dụ triển khai
python examples/deployment_examples.py

# Ví dụ nâng cao (video streams, API servers)
python examples/advanced_examples.py

# Ví dụ đăng ký mô hình tùy chỉnh
python examples/custom_model_examples.py
```

### Xuất sang ONNX

```python
from univit import FasterViTAdapter, ONNXExporter, Precision

model = FasterViTAdapter("faster_vit_0_224")
model.load()

# Xuất sang ONNX với độ chính xác FP32
ONNXExporter.export(
    model.model,
    (1, 3, 224, 224),
    "fastervit_fp32.onnx",
    precision=Precision.FP32,
)

# Xuất với FP16 để giảm kích thước file
ONNXExporter.export(
    model.model,
    (1, 3, 224, 224),
    "fastervit_fp16.onnx",
    precision=Precision.FP16,
)
```

### Xuất sang TensorRT

```python
from univit import FasterViTAdapter, TensorRTExporter, Precision

model = FasterViTAdapter("faster_vit_0_224")
model.load()

# Xuất với độ chính xác FP16
TensorRTExporter.export(
    model.model,
    (1, 3, 224, 224),
    "fastervit_fp16.engine",
    precision=Precision.FP16,
)

# Xuất với độ chính xác INT8 và hiệu chuẩn
calibration_images = ["calib1.jpg", "calib2.jpg", ...]  # Khuyến nghị 16+ ảnh
TensorRTExporter.export(
    model.model,
    (1, 3, 224, 224),
    "fastervit_int8.engine",
    precision=Precision.INT8,
    calibration_images=calibration_images,
)
```

### Tối ưu hóa Mô hình

```python
from univit import FasterViTAdapter

model = FasterViTAdapter("faster_vit_0_224")
model.load()

# Áp dụng pruning (độ thưa 30%)
model.prune_model(amount=0.3, method="l1")

# Bật độ chính xác hỗn hợp (FP16)
model.enable_mixed_precision()

# Chuẩn bị cho Quantization Aware Training
model.apply_qat()

# Chạy suy luận
result = model("image.jpg")
```

### Cấu hình Mục tiêu Triển khai

```python
from univit import DeploymentTarget

# Triển khai Cloud (A100, FP32, Batch=64)
cloud_config = {
    "precision": DeploymentTarget.CLOUD.get_recommended_precision(),  # fp32
    "batch_size": DeploymentTarget.CLOUD.get_max_batch_size(),  # 64
}

# Triển khai Desktop (RTX 4090, FP16, Batch=8)
desktop_config = {
    "precision": DeploymentTarget.DESKTOP.get_recommended_precision(),  # fp16
    "batch_size": DeploymentTarget.DESKTOP.get_max_batch_size(),  # 8
}

# Triển khai Edge (Jetson, INT8, Batch=1)
edge_config = {
    "precision": DeploymentTarget.EDGE.get_recommended_precision(),  # int8
    "batch_size": DeploymentTarget.EDGE.get_max_batch_size(),  # 1
}
```

### Đăng ký Mô hình Tùy chỉnh

```python
from univit import ModelConfig, register_model, FasterViTAdapter

# Tạo cấu hình mô hình tùy chỉnh (ví dụ: phát hiện cháy)
fire_config = ModelConfig(
    name="fire_fastervit",
    model_type="fastervit",
    num_classes=2,  # Cháy / Không cháy
    input_size=(224, 224),
    default_params={
        "depths": [2, 3, 6, 5],
        "dim": 64,
        "num_heads": [2, 4, 8, 16],
    },
    metadata={
        "task": "phát hiện cháy",
        "classes": ["cháy", "bình thường"],
    },
)

# Đăng ký mô hình
register_model(fire_config)

# Sử dụng mô hình tùy chỉnh
model = FasterViTAdapter(fire_config)
model.load()

result = model("image.jpg")
```

## Tài liệu API

### Các lớp Cấu hình

- `ModelConfig`: Lớp cấu hình cơ sở cho tất cả các mô hình
- `DeploymentTarget`: Enum cho mục tiêu triển khai (CLOUD, DESKTOP, EDGE)
- `Precision`: Enum cho độ chính xác mô hình (FP32, FP16, INT8)

### Các lớp Adapter

- `BaseUniViTWrapper`: Lớp cơ sở trừu tượng định nghĩa giao diện chung
- `FasterViTAdapter`: Adapter cho các mô hình phân loại FasterViT
- `RadioAdapter`: Adapter thống nhất cho các mô hình RADIO, C-RADIO và E-RADIO

### Các lớp Exporter

- `ONNXExporter`: Xuất mô hình sang định dạng ONNX với tối ưu hóa
- `TensorRTExporter`: Xuất mô hình sang định dạng TensorRT engine

### Các hàm Tiện ích

- `setup_logger()`: Cấu hình logging có cấu trúc
- `cleanup_memory()`: Giải phóng bộ nhớ GPU và rác Python
- `download_weights()`: Tải trọng số mô hình từ URL
- `count_parameters()`: Đếm tham số mô hình
- `get_model_size()`: Tính toán kích thước bộ nhớ mô hình
- `image_to_tensor()`: Chuyển đổi ảnh sang tensor
- `tensor_to_image()`: Chuyển đổi tensor sang ảnh
- `validate_image()`: Xác thực ảnh có thể sử dụng được
- `Timer()`: Context manager cho việc đo thời gian
- `DistributedManager()`: Trình quản lý cho suy luận phân tán

## Triển khai

### Triển khai Cloud

Được tối ưu hóa cho máy chủ GPU hiệu suất cao với kích thước batch lớn.

| Tham số | Giá trị |
|---------|---------|
| Độ chính xác | FP32 |
| Kích thước Batch | Lên đến 64 |
| Thiết bị | A100, V100, H100 |
| Trường hợp sử dụng | Suy luận máy chủ, pipeline huấn luyện |

### Triển khai Desktop

Được tối ưu hóa cho GPU người dùng với tốc độ và độ chính xác cân bằng.

| Tham số | Giá trị |
|---------|---------|
| Độ chính xác | FP16 |
| Kích thước Batch | Lên đến 8 |
| Thiết bị | RTX 3090, RTX 4090 |
| Trường hợp sử dụng | Phát triển, tạo mẫu, suy luận cục bộ |

### Triển khai Edge

Được tối ưu hóa cho thiết bị nhúng với ràng buộc tài nguyên nghiêm ngặt.

| Tham số | Giá trị |
|---------|---------|
| Độ chính xác | INT8 |
| Kích thước Batch | 1 |
| Thiết bị | Jetson, TensorRT-LLM |
| Trường hợp sử dụng | Robotics, thiết bị IoT, xe tự hành |

## Mở rộng Thư viện

### Tạo Adapter Tùy chỉnh

Để thêm hỗ trợ cho loại mô hình mới, tạo một lớp adapter mới kế thừa từ `BaseUniViTWrapper`:

```python
from univit import BaseUniViTWrapper, ModelConfig

class CustomModelAdapter(BaseUniViTWrapper):
    """Adapter cho mô hình tùy chỉnh"""
    
    def __init__(self, config: Union[ModelConfig, str], device: str = "auto"):
        super().__init__(config, device)
    
    def _build_model(self) -> nn.Module:
        """Xây dựng kiến trúc mô hình"""
        # Triển khai xây dựng mô hình
        pass
    
    def _load_weights(self, weights_path: Optional[str] = None):
        """Tải trọng số đã huấn luyện"""
        # Triển khai tải trọng số
        pass
    
    def _preprocess(self, image, target_size: int) -> torch.Tensor:
        """Tiền xử lý ảnh đầu vào"""
        # Triển khai tiền xử lý
        pass
    
    def _postprocess(self, output: torch.Tensor) -> Dict:
        """Hậu xử lý đầu ra mô hình"""
        # Triển khai hậu xử lý
        pass
```

### Đăng ký Mô hình Tùy chỉnh

```python
from univit import ModelConfig, register_model

# Định nghĩa cấu hình
custom_config = ModelConfig(
    name="custom_model",
    model_type="custom",
    version="1.0.0",
    num_classes=10,
    input_size=(224, 224),
    # Thêm các tham số khác khi cần
)

# Đăng ký mô hình
register_model(custom_config)
```

## Đóng góp

Đóng góp được hoan nghênh! Vui lòng đọc hướng dẫn đóng góp trước khi gửi pull request.

1. Fork repository
2. Tạo nhánh tính năng (`git checkout -b feature/TinhNangTuyetVoi`)
3. Commit các thay đổi (`git commit -m 'Thêm một số TinhNangTuyetVoi'`)
4. Push lên nhánh (`git push origin feature/TinhNangTuyetVoi`)
5. Mở Pull Request

## Giấy phép

Dự án này được cấp phép theo Giấy phép MIT - xem file LICENSE để biết chi tiết.

Các mô hình được hỗ trợ bởi thư viện này có giấy phép riêng:

- **FasterViT**: Được cấp phép theo giấy phép FasterViT
- **RADIO**: Được cấp phép theo giấy phép RADIO
- **C-RADIO**: Được cấp phép theo Giấy phép Mở của NVIDIA

Vui lòng tham khảo các repository mô hình tương ứng để biết thông tin chi tiết về giấy phép.

## Ghi nhận

- [NVIDIA FasterViT](https://github.com/NVlabs/FasterViT)
- [NVIDIA RADIO](https://github.com/NVlabs/RADIO)
- [PyTorch](https://pytorch.org/)
- [timm](https://github.com/huggingface/pytorch-image-models)

---

<div align="center">

**Được xây dựng với sự quan tâm bởi Đội ngũ UniViT**

</div>
