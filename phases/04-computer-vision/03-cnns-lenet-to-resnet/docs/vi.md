# CNN, Từ LeNet Đến ResNet

> Mọi CNN lớn trong ba mươi năm qua đều dùng chung công thức conv, nonlinearity, downsample, chỉ gắn thêm một ý tưởng mới. Hãy học các ý tưởng đó theo đúng thứ tự.

**Loại:** Học + Thực hành
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Phase 3 Lesson 11 (PyTorch), Phase 4 Lesson 01 (Nền tảng hình ảnh), Phase 4 Lesson 02 (Convolution từ đầu)
**Thời lượng:** ~75 phút

## Mục Tiêu Học Tập

- Truy lại dòng phát triển kiến trúc LeNet-5 -> AlexNet -> VGG -> Inception -> ResNet và nêu được ý tưởng mới mà mỗi họ kiến trúc đóng góp
- Cài đặt LeNet-5, một block kiểu VGG, và một ResNet BasicBlock bằng PyTorch, mỗi cái dưới 40 dòng code
- Giải thích vì sao residual connection biến một mạng 1.000 tầng từ không thể train được thành state-of-the-art
- Đọc một backbone hiện đại (ResNet-18, ResNet-50) và dự đoán được output shape, receptive field, và số lượng tham số trước khi nhìn vào source code

## Vấn Đề

Năm 2011, bộ phân loại ImageNet tốt nhất đạt khoảng 74% top-5 accuracy. Năm 2012, AlexNet đạt 85%. Năm 2015, ResNet đạt 96%. Không có dữ liệu mới. Không có thế hệ GPU mới. Những bước tiến đó đến từ các ý tưởng kiến trúc. Một kỹ sư vision thực chiến cần biết ý tưởng nào đến từ paper nào, vì mọi backbone production bạn triển khai vào năm 2026 đều là sự tái tổ hợp của chính những mảnh ghép đó, và vì các ý tưởng này liên tục được chuyển giao sang lĩnh vực khác: grouped convolution đi từ CNN sang transformer, residual connection đi từ ResNet vào mọi LLM đang tồn tại, batch normalisation hiện diện trong diffusion model.

Học các mạng này theo đúng thứ tự cũng giúp bạn tránh được một sai lầm phổ biến: với tới model lớn nhất có sẵn trong khi một mạng cỡ LeNet đã đủ giải quyết vấn đề. MNIST không cần ResNet. Hiểu đường cong scaling của từng họ kiến trúc sẽ cho bạn biết nên đứng ở đâu trên đường cong đó.

## Khái Niệm

### Bốn ý tưởng làm thay đổi vision

```mermaid
timeline
    title Four ideas, four families
    1998 : LeNet-5 : Conv + pool + FC for digits, trained on CPU, 60k params
    2012 : AlexNet : Deeper + ReLU + dropout + two GPUs, won ImageNet by 10 points
    2014 : VGG / Inception : 3x3 stacks (VGG), parallel filter sizes (Inception)
    2015 : ResNet : Identity skip connections unlock 100+ layer training
```

Không có gì khác trong vision cổ điển quan trọng bằng bốn bước nhảy vọt này.

### LeNet-5 (1998)

Bộ nhận diện chữ số của Yann LeCun. 60.000 tham số. Hai block conv-pool, hai lớp fully connected, activation dùng tanh. Nó định nghĩa khuôn mẫu mà mọi CNN sau này kế thừa:

```
input (1, 32, 32)
  conv 5x5 -> (6, 28, 28)
  avg pool 2x2 -> (6, 14, 14)
  conv 5x5 -> (16, 10, 10)
  avg pool 2x2 -> (16, 5, 5)
  flatten -> 400
  dense -> 120
  dense -> 84
  dense -> 10
```

Mọi thứ mà thế giới hiện đại gọi là CNN, tức là các lớp convolution xen kẽ downsampling rồi đưa vào một classifier head nhỏ, chính là LeNet nhưng nhiều tầng hơn, kênh lớn hơn, và activation tốt hơn.

### AlexNet (2012)

Ba thay đổi cùng nhau đã phá vỡ ImageNet:

1. **ReLU** thay cho tanh. Gradient không còn bị vanishing. Tốc độ training tăng gấp sáu lần.
2. **Dropout** trong phần fully connected head. Regularisation trở thành một layer, không còn là một mẹo vặt.
3. **Độ sâu và độ rộng**. Năm lớp conv, ba lớp dense, 60 triệu tham số, train trên hai GPU với model được chia đôi giữa chúng.

Hình 2 của paper vẫn thể hiện việc chia GPU thành hai luồng song song. Sự song song đó là giải pháp tình thế về phần cứng, không phải là một insight kiến trúc, nhưng ba ý tưởng nêu trên vẫn còn trong mọi model bạn dùng ngày nay.

### VGG (2014)

VGG đặt câu hỏi: điều gì xảy ra nếu chỉ dùng convolution 3x3 và đi thật sâu?

```
stack:   conv 3x3 -> conv 3x3 -> pool 2x2
repeat:  16 or 19 conv layers
```

Hai conv 3x3 nhìn thấy cùng một vùng input 5x5 như một conv 5x5, nhưng ít tham số hơn (2*9*C^2 = 18C^2 so với 25*C^2) và có thêm một ReLU ở giữa. VGG biến quan sát này thành cả một kiến trúc. Sự đơn giản, chỉ một loại block được lặp lại, đã khiến nó trở thành điểm tham chiếu cho mọi thứ ra đời sau đó.

Chi phí: 138 triệu tham số, train chậm, inference tốn kém.

### Inception (2014, cùng năm)

Câu trả lời của Google cho câu hỏi "nên dùng kernel size nào?" là: dùng tất cả, song song với nhau.

```mermaid
flowchart LR
    IN["Input feature map"] --> A["1x1 conv"]
    IN --> B["3x3 conv"]
    IN --> C["5x5 conv"]
    IN --> D["3x3 max pool"]
    A --> CAT["Concatenate<br/>along channel axis"]
    B --> CAT
    C --> CAT
    D --> CAT
    CAT --> OUT["Next block"]

    style IN fill:#dbeafe,stroke:#2563eb
    style CAT fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

Mỗi nhánh chuyên trách một việc, 1x1 để trộn kênh, 3x3 cho texture cục bộ, 5x5 cho pattern lớn hơn, pooling cho các đặc trưng bất biến theo dịch chuyển, và phép concat cho phép layer tiếp theo chọn ra nhánh nào hữu ích. Inception v1 dùng convolution 1x1 bên trong mỗi nhánh như một bottleneck để giữ số lượng tham số ở mức hợp lý.

### Vấn đề suy thoái (degradation problem)

Đến năm 2015, VGG-19 hoạt động tốt còn VGG-32 thì không. Độ sâu lẽ ra phải giúp ích, nhưng qua khoảng 20 tầng thì cả training loss lẫn test loss đều xấu đi. Đó không phải overfitting. Đó là do optimiser không tìm được trọng số hữu ích vì gradient bị co lại theo kiểu nhân dồn qua từng tầng.

```
Plain deep network:
  y = f_L( f_{L-1}( ... f_1(x) ... ) )

Gradient wrt early layer:
  dL/dW_1 = dL/dy * df_L/df_{L-1} * ... * df_2/df_1 * df_1/dW_1

Each multiplicative term has magnitude roughly (weight magnitude) * (activation gain).
Stack 100 of them with gains < 1 and the gradient is effectively zero.
```

VGG hoạt động tốt ở 19 tầng vì batch norm (được công bố cùng lúc) giữ cho activation có tỷ lệ ổn định. Nhưng ngay cả batch norm cũng không cứu được độ sâu vượt quá khoảng 30 tầng.

### ResNet (2015)

He, Zhang, Ren, Sun đề xuất một thay đổi giải quyết được tất cả:

```
standard block:   y = F(x)
residual block:   y = F(x) + x
```

Phần `+ x` nghĩa là layer luôn có thể chọn không làm gì cả bằng cách đưa `F(x)` về 0. Một ResNet 1.000 tầng bây giờ tệ nhất cũng chỉ bằng một mạng 1 tầng, vì mỗi block thêm vào đều có một lối thoát hiểm tầm thường. Với đảm bảo đó, optimiser sẵn sàng làm cho mỗi block *hơi* hữu ích một chút, và hơi hữu ích một chút, xếp chồng 100 lần, chính là state-of-the-art.

```mermaid
flowchart LR
    X["Input x"] --> F["F(x)<br/>conv + BN + ReLU<br/>conv + BN"]
    X -.->|identity skip| PLUS(["+"])
    F --> PLUS
    PLUS --> RELU["ReLU"]
    RELU --> OUT["y"]

    style X fill:#dbeafe,stroke:#2563eb
    style PLUS fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

Hai biến thể của block này xuất hiện ở khắp mọi nơi:

- **BasicBlock** (ResNet-18, ResNet-34): hai conv 3x3, skip bao quanh cả hai.
- **Bottleneck** (ResNet-50, -101, -152): 1x1 giảm chiều, 3x3 ở giữa, 1x1 tăng chiều, skip bao quanh cả bộ ba. Rẻ hơn khi số kênh lớn.

Khi đường skip phải đi qua một downsample (stride=2), đường identity được thay bằng một conv 1x1 stride=2 để khớp shape.

### Vì sao residual quan trọng ngoài phạm vi vision

Ý tưởng này thật ra không chỉ nhắm tới phân loại ảnh. Nó là về việc biến mạng sâu từ trạng thái "bắt tay cầu nguyện và hy vọng gradient sống sót" thành một công cụ kỹ thuật đáng tin cậy, có thể scale được. Mọi transformer bạn sẽ đọc ở phase tiếp theo đều có đúng loại skip connection này trong từng block. Không có ResNet thì không có GPT.

```figure
pooling
```

## Thực Hành

### Bước 1: LeNet-5

Một LeNet tối giản, trung thành với bản gốc. Activation dùng tanh, average pooling. Nhượng bộ duy nhất với hiện đại là ta dùng `nn.CrossEntropyLoss` ở phía sau thay vì các kết nối Gaussian nguyên bản.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.AvgPool2d(2)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(torch.tanh(self.conv1(x)))
        x = self.pool(torch.tanh(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)

net = LeNet5()
x = torch.randn(1, 1, 32, 32)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Output kỳ vọng: `output: torch.Size([1, 10])`, `params: 61,706`. Đó là toàn bộ bộ phân loại chữ số đã khởi đầu cho vision hiện đại.

### Bước 2: Một VGG block

Một block có thể tái sử dụng: hai conv 3x3, ReLU, batch norm, max pool.

```python
class VGGBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.pool(x)

class MiniVGG(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stack = nn.Sequential(
            VGGBlock(3, 32),
            VGGBlock(32, 64),
            VGGBlock(64, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.stack(x))

net = MiniVGG()
x = torch.randn(1, 3, 32, 32)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Ba VGG block trên input cỡ CIFAR, một adaptive pool, một lớp linear. ~290 nghìn tham số. Thừa sức cho CIFAR-10.

### Bước 3: Một ResNet BasicBlock

Khối xây dựng cốt lõi của ResNet-18 và ResNet-34.

```python
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)
```

`bias=False` trên các lớp conv là một quy ước đi cùng batch norm, vì tham số beta của BN đã đảm nhiệm bias rồi, nên giữ thêm bias của conv là lãng phí. `shortcut` chỉ cần một conv thật sự khi stride hoặc số kênh thay đổi, còn lại nó chỉ là một identity không làm gì cả.

### Bước 4: Một ResNet nhỏ gọn

Xếp chồng bốn nhóm BasicBlock để có một ResNet hoạt động được cho input cỡ CIFAR.

```python
class TinyResNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_group(32, 32, num_blocks=2, stride=1)
        self.layer2 = self._make_group(32, 64, num_blocks=2, stride=2)
        self.layer3 = self._make_group(64, 128, num_blocks=2, stride=2)
        self.layer4 = self._make_group(128, 256, num_blocks=2, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def _make_group(self, in_c, out_c, num_blocks, stride):
        blocks = [BasicBlock(in_c, out_c, stride=stride)]
        for _ in range(num_blocks - 1):
            blocks.append(BasicBlock(out_c, out_c, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.head(x)

net = TinyResNet()
x = torch.randn(1, 3, 32, 32)
print(f"output: {net(x).shape}")
print(f"params: {sum(p.numel() for p in net.parameters()):,}")
```

Bốn nhóm, mỗi nhóm hai block. Stride 2 ở đầu các nhóm 2, 3, 4. Số kênh tăng gấp đôi ở mỗi lần downsample. Khoảng 2,8 triệu tham số. Đó chính là công thức chuẩn có thể scale gọn gàng lên tới ResNet-152.

### Bước 5: So sánh hiệu quả tham số trên đặc trưng

Chạy cùng một input qua cả ba mạng và so sánh số lượng tham số.

```python
def summary(name, net, x):
    y = net(x)
    params = sum(p.numel() for p in net.parameters())
    print(f"{name:12s}  input {tuple(x.shape)} -> output {tuple(y.shape)}  params {params:>10,}")

x = torch.randn(1, 3, 32, 32)
summary("LeNet5",     LeNet5(),       torch.randn(1, 1, 32, 32))
summary("MiniVGG",    MiniVGG(),      x)
summary("TinyResNet", TinyResNet(),   x)
```

Ba model, ba thời kỳ, chênh nhau ba bậc độ lớn về số lượng tham số. Với accuracy trên CIFAR-10, bạn cần đại khái: LeNet 60%, MiniVGG 89%, TinyResNet 93% sau vài epoch train.

## Ứng Dụng

`torchvision.models` cung cấp cho bạn các phiên bản pretrained của tất cả những mô hình trên. Chữ ký gọi hàm giống hệt nhau giữa các họ kiến trúc, đó chính là mục đích của khái niệm trừu tượng hóa backbone.

```python
from torchvision.models import resnet18, ResNet18_Weights, vgg16, VGG16_Weights

r18 = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
r18.eval()

print(f"ResNet-18 params: {sum(p.numel() for p in r18.parameters()):,}")
print(r18.layer1[0])
print()

v16 = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
v16.eval()
print(f"VGG-16   params: {sum(p.numel() for p in v16.parameters()):,}")
```

ResNet-18 có 11,7 triệu tham số. VGG-16 có 138 triệu. Accuracy top-1 trên ImageNet gần tương đương nhau (69,8% so với 71,6%). Residual connection mang lại cho bạn mức hiệu quả tham số gấp 12 lần. Đó là lý do vì sao các biến thể ResNet thống trị từ năm 2016 cho tới khi ViT xuất hiện năm 2021, và vẫn thống trị trong các triển khai thực tế nơi compute là ràng buộc.

Với transfer learning, công thức luôn giống nhau: load pretrained, đóng băng backbone, thay thế classifier head.

```python
for p in r18.parameters():
    p.requires_grad = False
r18.fc = nn.Linear(r18.fc.in_features, 10)
```

Ba dòng code. Giờ bạn đã có một classifier 10 lớp cho CIFAR kế thừa các representation mà ImageNet đã trả giá để có được.

## Sản Phẩm Bàn Giao

Bài học này tạo ra:

- `outputs/prompt-backbone-selector.md`, một prompt chọn ra họ CNN phù hợp (LeNet/VGG/ResNet/MobileNet/ConvNeXt) dựa trên task, kích thước dataset, và ngân sách compute.
- `outputs/skill-residual-block-reviewer.md`, một skill đọc một PyTorch module và chỉ ra các lỗi liên quan đến skip connection (thiếu shortcut khi đổi stride, thứ tự activation của shortcut, vị trí đặt BN so với phép cộng).

## Bài Tập

1. **(Dễ)** Đếm tham số bằng tay cho `TinyResNet` theo từng layer. So sánh với `sum(p.numel() for p in net.parameters())`. Phần lớn ngân sách tham số nằm ở đâu, ở conv, ở BN, hay ở classifier head?
2. **(Trung bình)** Cài đặt block Bottleneck (1x1 -> 3x3 -> 1x1 với skip) và dùng nó để xây một mạng kiểu ResNet-50 cho CIFAR. So sánh số tham số với `TinyResNet`.
3. **(Khó)** Bỏ skip connection khỏi `BasicBlock`, train một mạng "plain" 34 block và một ResNet 34 block trên CIFAR-10 trong 10 epoch mỗi mạng. Vẽ đồ thị training loss theo epoch cho cả hai. Tái hiện kết quả Hình 1 của He et al., nơi mạng sâu "plain" hội tụ về loss cao hơn mạng nông song sinh của nó.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Backbone | "Cái model" | Chuỗi các block convolution tạo ra feature map đưa vào task head |
| Residual connection | "Skip connection" | `y = F(x) + x`; cho phép optimiser học identity bằng cách đưa F về 0, nhờ đó độ sâu tùy ý đều train được |
| BasicBlock | "Hai conv 3x3 kèm skip" | Khối xây dựng của ResNet-18/34: conv-BN-ReLU-conv-BN-cộng-ReLU |
| Bottleneck | "1x1 giảm chiều, 3x3, 1x1 tăng chiều" | Khối của ResNet-50/101/152; rẻ khi số kênh lớn vì conv 3x3 chạy trên chiều rộng đã bị thu nhỏ |
| Degradation problem | "Càng sâu càng tệ" | Qua khoảng 20 lớp conv plain, cả training error lẫn test error đều tăng; được giải quyết bằng residual connection, không phải bằng thêm dữ liệu |
| Stem | "Lớp đầu tiên" | Conv khởi đầu chuyển input 3 kênh thành chiều rộng đặc trưng cơ sở; thường là 7x7 stride 2 cho ImageNet, 3x3 stride 1 cho CIFAR |
| Head | "Bộ phân loại" | Các lớp sau block backbone cuối cùng: adaptive pool, flatten, (các) linear |
| Transfer learning | "Trọng số pretrained" | Nạp một backbone đã train trên ImageNet và fine-tune chỉ phần head cho task của bạn |

## Đọc Thêm

- [Deep Residual Learning for Image Recognition (He et al., 2015)](https://arxiv.org/abs/1512.03385), paper ResNet, mọi hình vẽ trong đó đều đáng để nghiên cứu
- [Very Deep Convolutional Networks (Simonyan & Zisserman, 2014)](https://arxiv.org/abs/1409.1556), paper VGG, vẫn là tài liệu tham khảo tốt nhất cho câu hỏi "vì sao 3x3"
- [ImageNet Classification with Deep CNNs (Krizhevsky et al., 2012)](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html), paper AlexNet, paper đã kết thúc thời đại hand-crafted feature
- [Going Deeper with Convolutions (Szegedy et al., 2014)](https://arxiv.org/abs/1409.4842), Inception v1, ý tưởng filter song song vẫn còn xuất hiện trong vision transformer
