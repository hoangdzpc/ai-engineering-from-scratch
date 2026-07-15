# Image Fundamentals - Pixel, Channel, Color Space

> Một ảnh là một tensor gồm các mẫu ánh sáng (light samples). Mọi vision model bạn từng dùng đều bắt đầu từ sự thật này.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 1 Lesson 12 (Tensor Operations), Phase 3 Lesson 11 (Intro to PyTorch)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Giải thích cách một scene liên tục (continuous scene) được rời rạc hóa thành pixel, và vì sao các quyết định về sampling/quantization đặt ra giới hạn trần (ceiling) cho mọi model phía sau
- Đọc, cắt lát (slice), và kiểm tra ảnh dưới dạng NumPy array, chuyển đổi thành thạo giữa layout HWC và CHW
- Chuyển đổi giữa RGB, grayscale, HSV, và YCbCr, đồng thời giải thích vì sao mỗi color space tồn tại
- Áp dụng tiền xử lý ở mức pixel (normalize, standardize, resize, channel-first) đúng như cách torchvision yêu cầu

## Vấn đề

Mọi paper bạn đọc, mọi pretrained weight bạn tải về, mọi vision API bạn gọi đều giả định một cách encode đầu vào cụ thể. Đưa một ảnh `uint8` vào nơi model muốn `float32`, nó vẫn chạy được, nhưng sẽ âm thầm sinh ra kết quả rác. Đưa ảnh BGR vào một network được huấn luyện trên RGB, độ chính xác sụt tới mười điểm phần trăm. Đưa vào model một input dạng channels-last trong khi nó cần channels-first, lớp conv đầu tiên sẽ hiểu nhầm chiều height là một feature channel. Không lỗi nào trong số này ném ra exception cả. Chúng chỉ âm thầm phá hỏng metric của bạn, và bạn mất cả tuần để lùng tìm một bug thực chất nằm ở cách bạn load file.

Một phép convolution không hề phức tạp một khi bạn biết nó đang trượt (slide) qua cái gì. Phần khó là "một ảnh" lại mang ý nghĩa khác nhau đối với camera, JPEG decoder, PIL, OpenCV, torchvision, và một CUDA kernel. Mỗi stack có thứ tự trục (axis order), khoảng giá trị byte (byte range), và quy ước channel riêng. Một kỹ sư vision không nắm vững những điều này sẽ triển khai (ship) những pipeline hỏng.

Bài học này củng cố lại nền tảng để phần còn lại của Phase có thể xây dựng trên đó. Đến cuối bài, bạn sẽ biết pixel là gì, vì sao mỗi pixel có ba con số thay vì một, "normalize with ImageNet stats" thực chất làm gì, và cách chuyển đổi giữa hai hoặc ba layout mà mọi bài học khác trong Phase này sẽ mặc định sử dụng.

## Khái niệm

### Toàn bộ pipeline tiền xử lý, nhìn tổng quan

Mọi hệ thống vision chạy production đều là cùng một chuỗi phép biến đổi khả nghịch (reversible transforms). Sai một bước, model sẽ nhìn thấy một input khác với input nó từng được huấn luyện.

```mermaid
flowchart LR
    A["Image file<br/>(JPEG/PNG)"] --> B["Decode<br/>uint8 HWC"]
    B --> C["Convert<br/>colorspace<br/>(RGB/BGR/YCbCr)"]
    C --> D["Resize<br/>shorter side"]
    D --> E["Center crop<br/>model size"]
    E --> F["Divide by 255<br/>float32 [0,1]"]
    F --> G["Subtract mean<br/>Divide by std"]
    G --> H["Transpose<br/>HWC → CHW"]
    H --> I["Batch<br/>CHW → NCHW"]
    I --> J["Model"]

    style A fill:#fef3c7,stroke:#d97706
    style J fill:#ddd6fe,stroke:#7c3aed
    style G fill:#fecaca,stroke:#dc2626
    style H fill:#bfdbfe,stroke:#2563eb
```

Hai ô màu đỏ và xanh dương là nơi 80% các lỗi âm thầm (silent failures) xảy ra: thiếu standardization và sai layout.

### Một pixel là một mẫu (sample), không phải một hình vuông

Một cảm biến (sensor) của camera đếm số photon rơi xuống một lưới các đầu dò (detector) siêu nhỏ. Mỗi đầu dò tích lũy ánh sáng trong một khoảng thời gian rất ngắn và phát ra một điện áp tỷ lệ với số photon chạm vào nó. Sensor sau đó rời rạc hóa điện áp đó thành một số nguyên. Một đầu dò trở thành một pixel.

```
Continuous scene                 Sensor grid                     Digital image
(infinite detail)                (H x W detectors)               (H x W integers)

    ~~~~~                        +--+--+--+--+--+                 210 198 180 155 120
   ~   ~   ~                     |  |  |  |  |  |                 205 195 178 152 118
  ~ light ~      ---->           +--+--+--+--+--+     ---->       200 190 175 150 115
   ~~~~~                         |  |  |  |  |  |                 195 185 170 148 112
                                 +--+--+--+--+--+                 188 180 165 145 108
```

Có hai lựa chọn xảy ra ở bước này, và chúng ấn định giới hạn trần cho mọi thứ phía sau:

- **Spatial sampling** quyết định có bao nhiêu đầu dò trên mỗi độ (degree) của scene. Quá ít, các cạnh (edge) sẽ bị răng cưa (aliasing). Quá nhiều, dung lượng lưu trữ và compute sẽ bùng nổ.
- **Intensity quantization** quyết định điện áp được chia thành bao nhiêu mức (bucket) một cách chi tiết. 8 bit cho 256 mức và là chuẩn cho hiển thị (display). 10, 12, 16 bit cho gradient mượt hơn, quan trọng trong medical imaging, HDR, và raw sensor pipeline.

Một pixel không phải là một ô vuông có màu và có diện tích. Nó là một phép đo đơn lẻ. Khi bạn resize hay xoay ảnh, thực chất bạn đang resample lại cái lưới đo đạc đó.

### Vì sao có ba channel

Một đầu dò đếm photon trên toàn bộ dải quang phổ nhìn thấy được, đó chính là grayscale. Để có màu, sensor phủ lên lưới một mosaic gồm các filter đỏ, lục, lam. Sau bước demosaicing, mỗi vị trí không gian đều có ba số nguyên: phản hồi của đầu dò lọc đỏ, lọc lục, và lọc lam ở lân cận đó. Ba số nguyên này chính là bộ ba RGB của một pixel.

```
One pixel in memory:

    (R, G, B) = (210, 140, 30)   <- reddish-orange

An H x W RGB image:

    shape (H, W, 3)     stored as   H rows of W pixels of 3 values
                                    each in [0, 255] for uint8
```

Con số ba không có gì huyền bí. Camera depth thêm một channel Z. Vệ tinh thêm các dải hồng ngoại và tử ngoại. Ảnh y tế thường chỉ có một channel (X-ray, CT) hoặc rất nhiều (hyperspectral). Số lượng channel chính là trục cuối cùng; các lớp conv học cách trộn (mix) thông tin qua trục đó.

### Hai quy ước layout: HWC và CHW

Cùng một tensor, hai cách sắp xếp thứ tự. Mỗi thư viện chọn một cách.

```
HWC (height, width, channels)           CHW (channels, height, width)

   W ->                                    H ->
  +-----+-----+-----+                     +-----+-----+
H |R G B|R G B|R G B|                   C |R R R R R R|
| +-----+-----+-----+                   | +-----+-----+
v |R G B|R G B|R G B|                   v |G G G G G G|
  +-----+-----+-----+                     +-----+-----+
                                          |B B B B B B|
                                          +-----+-----+

   PIL, OpenCV, matplotlib,              PyTorch, most deep learning
   almost every image file on disk       frameworks, cuDNN kernels
```

CHW tồn tại vì các kernel convolution trượt qua H và W. Đặt trục channel lên đầu nghĩa là mỗi kernel nhìn thấy một mặt phẳng 2D liên tục (contiguous) cho mỗi channel, giúp việc vector hóa (vectorize) diễn ra gọn gàng. Các định dạng file trên đĩa giữ HWC vì nó khớp với cách các scanline được đọc ra từ sensor.

Dòng convert một dòng bạn sẽ gõ hàng nghìn lần:

```
img_chw = img_hwc.transpose(2, 0, 1)      # NumPy
img_chw = img_hwc.permute(2, 0, 1)        # PyTorch tensor
```

Layout bộ nhớ, minh họa trực quan:

```mermaid
flowchart TB
    subgraph HWC["HWC — pixels stored interleaved (PIL, OpenCV, JPEG)"]
        H1["row 0: R G B | R G B | R G B ..."]
        H2["row 1: R G B | R G B | R G B ..."]
        H3["row 2: R G B | R G B | R G B ..."]
    end
    subgraph CHW["CHW — channels stored as stacked planes (PyTorch, cuDNN)"]
        C1["plane R: entire H x W of red values"]
        C2["plane G: entire H x W of green values"]
        C3["plane B: entire H x W of blue values"]
    end
    HWC -->|"transpose(2, 0, 1)"| CHW
    CHW -->|"transpose(1, 2, 0)"| HWC
```

### Byte range và dtype

Ba quy ước phổ biến nhất:

| Convention | dtype | Range | Where you see it |
|------------|-------|-------|------------------|
| Raw | `uint8` | [0, 255] | Files on disk, PIL, OpenCV output |
| Normalized | `float32` | [0.0, 1.0] | After `img.astype('float32') / 255` |
| Standardized | `float32` | roughly [-2, +2] | After subtracting mean and dividing by std |

Các mạng convolutional được huấn luyện trên input đã standardized. ImageNet stats `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` chính là trung bình cộng (arithmetic mean) và độ lệch chuẩn (standard deviation) của ba channel, tính trên toàn bộ tập huấn luyện ImageNet, với các pixel đã được normalize về [0, 1]. Đưa `uint8` thô vào một model đang mong đợi float đã standardized là lỗi âm thầm phổ biến nhất trong applied vision.

### Color space và vì sao chúng tồn tại

RGB là định dạng thu nhận (capture format) nhưng không phải lúc nào cũng là biểu diễn hữu ích nhất cho một model.

```
 RGB               HSV                       YCbCr / YUV

 R red             H hue (angle 0-360)       Y luminance (brightness)
 G green           S saturation (0-1)        Cb chroma blue-yellow
 B blue            V value/brightness (0-1)  Cr chroma red-green

 Linear to         Separates color from      Separates brightness from
 sensor output     brightness. Useful for    color. JPEG and most video
                   color thresholding, UI    codecs compress the chroma
                   sliders, simple filters   channels harder because the
                                             human eye is less sensitive
                                             to chroma detail than to Y.
```

Với hầu hết CNN hiện đại bạn đưa vào RGB. Bạn sẽ gặp các color space khác khi:

- **HSV** - code CV cổ điển, phân đoạn (segmentation) dựa trên màu, white-balancing.
- **YCbCr** - đọc nội bộ JPEG, video pipeline, các model super-resolution chỉ thao tác trên channel Y.
- **Grayscale** - OCR, document model, bất cứ trường hợp nào màu sắc là nhiễu (nuisance variable) chứ không phải tín hiệu.

Grayscale từ RGB là một tổng có trọng số (weighted sum), không phải trung bình cộng, vì mắt người nhạy với màu lục hơn màu đỏ hoặc lam:

```
Y = 0.299 R + 0.587 G + 0.114 B       (ITU-R BT.601, the classic weights)
```

### Tỷ lệ khung hình, resize, và nội suy (interpolation)

Mỗi model có một kích thước input cố định (224x224 với hầu hết ImageNet classifier, 384x384 hoặc 512x512 với các detector hiện đại). Ảnh của bạn hiếm khi khớp sẵn với kích thước đó. Ba lựa chọn resize quan trọng:

- **Resize cạnh ngắn hơn, rồi center crop** - công thức chuẩn của ImageNet. Giữ nguyên tỷ lệ khung hình, bỏ đi một dải pixel ở rìa.
- **Resize và pad** - giữ nguyên tỷ lệ khung hình và mọi pixel, thêm vào các dải đen (black bar). Chuẩn cho detection và OCR.
- **Resize trực tiếp về kích thước đích** - kéo giãn ảnh. Rẻ về chi phí tính toán, làm méo hình học, phù hợp cho nhiều bài toán classification.

Phương pháp nội suy quyết định các pixel trung gian được tính như thế nào khi lưới mới không khớp với lưới cũ:

```
Nearest neighbour     fastest, blocky, only choice for masks/labels
Bilinear              fast, smooth, default for most image resizing
Bicubic               slower, sharper on upscaling
Lanczos               slowest, best quality, used for final display
```

Nguyên tắc chung: bilinear cho training, bicubic hoặc lanczos cho asset bạn sẽ nhìn bằng mắt, nearest cho bất cứ thứ gì chứa integer class ID.

```figure
conv-output-size
```

## Thực hành (Build It)

### Bước 1: Load một ảnh và kiểm tra shape của nó

Dùng Pillow để load bất kỳ ảnh JPEG hay PNG nào, convert sang NumPy, và in ra những gì bạn nhận được. Để có một ví dụ xác định (deterministic) chạy được offline, hãy tự tổng hợp (synthesize) một ảnh.

```python
import numpy as np
from PIL import Image

def synthetic_rgb(h=128, w=192, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    r = (np.sin(xx * 6) * 0.5 + 0.5) * 255
    g = yy * 255
    b = (1 - yy) * xx * 255
    rgb = np.stack([r, g, b], axis=-1) + rng.normal(0, 6, (h, w, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8)

arr = synthetic_rgb()
# Or load from disk:
# arr = np.asarray(Image.open("your_image.jpg").convert("RGB"))

print(f"type:   {type(arr).__name__}")
print(f"dtype:  {arr.dtype}")
print(f"shape:  {arr.shape}     # (H, W, C)")
print(f"min:    {arr.min()}")
print(f"max:    {arr.max()}")
print(f"pixel at (0, 0): {arr[0, 0]}")
```

Kết quả mong đợi: `shape: (H, W, 3)`, `dtype: uint8`, range `[0, 255]`. Đó là biểu diễn chuẩn tắc trên đĩa (on-disk), bất kể byte đó đến từ một camera, một JPEG decoder, hay một generator tổng hợp.

### Bước 2: Tách channel và sắp xếp lại layout

Tách R, G, B riêng biệt, sau đó convert từ HWC sang CHW cho PyTorch.

```python
R = arr[:, :, 0]
G = arr[:, :, 1]
B = arr[:, :, 2]
print(f"R shape: {R.shape}, mean: {R.mean():.1f}")
print(f"G shape: {G.shape}, mean: {G.mean():.1f}")
print(f"B shape: {B.shape}, mean: {B.mean():.1f}")

arr_chw = arr.transpose(2, 0, 1)
print(f"\nHWC shape: {arr.shape}")
print(f"CHW shape: {arr_chw.shape}")
```

Ba mặt phẳng grayscale, mỗi mặt cho một channel. CHW chỉ đơn giản là sắp xếp lại trục; không nhất thiết phải copy dữ liệu nếu layout bộ nhớ cho phép.

### Bước 3: Chuyển đổi Grayscale và HSV

Grayscale bằng tổng có trọng số, sau đó tự viết tay phép chuyển RGB sang HSV.

```python
def rgb_to_grayscale(rgb):
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return (rgb.astype(np.float32) @ weights).astype(np.uint8)

def rgb_to_hsv(rgb):
    rgb_f = rgb.astype(np.float32) / 255.0
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    cmax = np.max(rgb_f, axis=-1)
    cmin = np.min(rgb_f, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 0
    rmax = mask & (cmax == r)
    gmax = mask & (cmax == g)
    bmax = mask & (cmax == b)
    h[rmax] = ((g[rmax] - b[rmax]) / delta[rmax]) % 6
    h[gmax] = ((b[gmax] - r[gmax]) / delta[gmax]) + 2
    h[bmax] = ((r[bmax] - g[bmax]) / delta[bmax]) + 4
    h = h * 60.0

    s = np.where(cmax > 0, delta / cmax, 0)
    v = cmax
    return np.stack([h, s, v], axis=-1)

gray = rgb_to_grayscale(arr)
hsv = rgb_to_hsv(arr)
print(f"gray shape: {gray.shape}, range: [{gray.min()}, {gray.max()}]")
print(f"hsv   shape: {hsv.shape}")
print(f"hue range: [{hsv[..., 0].min():.1f}, {hsv[..., 0].max():.1f}] degrees")
print(f"sat range: [{hsv[..., 1].min():.2f}, {hsv[..., 1].max():.2f}]")
print(f"val range: [{hsv[..., 2].min():.2f}, {hsv[..., 2].max():.2f}]")
```

Hue ra kết quả theo đơn vị độ (degrees), saturation và value trong [0, 1]. Điều này khớp với quy ước `hsv_full` của OpenCV.

### Bước 4: Normalize, standardize, và đảo ngược lại

Đi từ byte thô đến đúng cái tensor mà một model ImageNet pretrained mong đợi, rồi quay ngược lại.

```python
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess_imagenet(rgb_uint8):
    x = rgb_uint8.astype(np.float32) / 255.0
    x = (x - mean) / std
    x = x.transpose(2, 0, 1)
    return x

def deprocess_imagenet(chw_float32):
    x = chw_float32.transpose(1, 2, 0)
    x = x * std + mean
    x = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    return x

x = preprocess_imagenet(arr)
print(f"preprocessed shape: {x.shape}     # (C, H, W)")
print(f"preprocessed dtype: {x.dtype}")
print(f"preprocessed mean per channel:  {x.mean(axis=(1, 2)).round(3)}")
print(f"preprocessed std  per channel:  {x.std(axis=(1, 2)).round(3)}")

roundtrip = deprocess_imagenet(x)
max_diff = np.abs(roundtrip.astype(int) - arr.astype(int)).max()
print(f"roundtrip max pixel diff: {max_diff}    # should be 0 or 1")
```

Mean từng channel nên gần bằng không, std nên gần bằng một. Cặp hàm preprocess/deprocess này chính xác là những gì mọi lời gọi `transforms.Normalize` của torchvision đang làm phía dưới.

### Bước 5: Resize với ba phương pháp nội suy

So sánh nearest, bilinear, và bicubic trên một phép upscale để sự khác biệt trở nên rõ ràng.

```python
target = (arr.shape[0] * 3, arr.shape[1] * 3)

nearest = np.asarray(Image.fromarray(arr).resize(target[::-1], Image.NEAREST))
bilinear = np.asarray(Image.fromarray(arr).resize(target[::-1], Image.BILINEAR))
bicubic = np.asarray(Image.fromarray(arr).resize(target[::-1], Image.BICUBIC))

def local_roughness(x):
    gy = np.diff(x.astype(float), axis=0)
    gx = np.diff(x.astype(float), axis=1)
    return float(np.abs(gy).mean() + np.abs(gx).mean())

for name, out in [("nearest", nearest), ("bilinear", bilinear), ("bicubic", bicubic)]:
    print(f"{name:>8}  shape={out.shape}  roughness={local_roughness(out):6.2f}")
```

Nearest đạt điểm roughness cao nhất vì nó giữ nguyên các cạnh sắc nét (hard edge). Bilinear mượt nhất. Bicubic nằm ở giữa, giữ được độ sắc nét cảm nhận (perceived sharpness) mà không có artifact bậc thang (stair-step).

## Ứng dụng (Use It)

`torchvision.transforms` gộp toàn bộ những gì ở trên vào một pipeline có thể ghép nối (composable) duy nhất. Đoạn code dưới đây tái tạo chính xác những gì `preprocess_imagenet` làm, cộng thêm resize và crop.

```python
import torch
from torchvision import transforms
from PIL import Image

img = Image.fromarray(synthetic_rgb(256, 256))

pipeline = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

x = pipeline(img)
print(f"tensor type:  {type(x).__name__}")
print(f"tensor dtype: {x.dtype}")
print(f"tensor shape: {tuple(x.shape)}      # (C, H, W)")
print(f"per-channel mean: {x.mean(dim=(1, 2)).tolist()}")
print(f"per-channel std:  {x.std(dim=(1, 2)).tolist()}")

batch = x.unsqueeze(0)
print(f"\nbatched shape: {tuple(batch.shape)}   # (N, C, H, W) — ready for a model")
```

Bốn bước, theo đúng thứ tự này: `Resize(256)` co giãn cạnh ngắn hơn về 256; `CenterCrop(224)` lấy một patch 224x224 từ chính giữa; `ToTensor()` chia cho 255 và hoán đổi HWC thành CHW; `Normalize` trừ đi mean ImageNet và chia cho std. Đảo ngược thứ tự này sẽ âm thầm thay đổi những gì thực sự đến được model.

## Triển khai (Ship It)

Bài học này tạo ra:

- `outputs/prompt-vision-preprocessing-audit.md` - một prompt biến bất kỳ model card hay dataset card nào thành một checklist các invariant tiền xử lý mà một team cần tuân thủ.
- `outputs/skill-image-tensor-inspector.md` - một skill mà, với bất kỳ tensor hoặc array nào có hình dạng ảnh, sẽ báo cáo dtype, layout, range, và cho biết nó có vẻ là raw, normalized, hay standardized.

## Bài tập

1. **(Dễ)** Load một ảnh JPEG bằng OpenCV (`cv2.imread`) và bằng Pillow. In ra cả hai shape và pixel tại `(0, 0)`. Giải thích sự khác biệt về thứ tự channel, rồi viết một dòng convert để mảng OpenCV giống hệt mảng Pillow.
2. **(Trung bình)** Viết `standardize(img, mean, std)` và hàm nghịch đảo của nó, sao cho cùng nhau vượt qua bài test `roundtrip_max_diff <= 1` trên bất kỳ ảnh uint8 nào. Các hàm của bạn phải hoạt động được trên một ảnh đơn ở dạng HWC lẫn trên một batch ở dạng NCHW, với cùng một lời gọi.
3. **(Khó)** Lấy một tensor 3 channel đã được ImageNet-standardized và cho nó chạy qua một conv 1x1 học một tổ hợp có trọng số (weighted mixture) của RGB thành một channel grayscale duy nhất. Khởi tạo trọng số bằng `[0.299, 0.587, 0.114]`, đóng băng (freeze) chúng, và kiểm chứng output khớp với hàm `rgb_to_grayscale` tự viết tay của bạn trong sai số dấu phẩy động (floating-point error). Còn phép biến đổi color-space cổ điển nào khác có thể viết dưới dạng convolution 1x1?

## Thuật ngữ chính

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Pixel | "Một ô vuông có màu" | Một mẫu cường độ ánh sáng tại một vị trí lưới, ba con số cho màu, một con số cho grayscale |
| Channel | "Màu sắc" | Một trong các lưới không gian song song được xếp chồng vào một tensor ảnh, trục cuối trong HWC, trục đầu trong CHW |
| HWC / CHW | "Cái shape" | Thứ tự trục của một tensor ảnh, đĩa và PIL dùng HWC, PyTorch và cuDNN dùng CHW |
| Normalize | "Scale ảnh" | Chia cho 255 để pixel nằm trong [0, 1], cần thiết nhưng chưa đủ |
| Standardize | "Zero-center" | Trừ mean và chia cho std theo từng channel, để phân phối input khớp với những gì model đã được huấn luyện |
| Grayscale conversion | "Lấy trung bình các channel" | Một tổng có trọng số với hệ số 0.299/0.587/0.114, khớp với cách mắt người cảm nhận độ sáng (luminance) |
| Interpolation | "Cách resize chọn pixel" | Quy tắc quyết định giá trị output khi lưới mới không khớp với lưới cũ, nearest cho label, bilinear cho training, bicubic cho hiển thị |
| Aspect ratio | "Width chia height" | Tỷ lệ phân biệt "resize and pad" với "resize and stretch" |

## Đọc thêm

- [Charles Poynton - A Guided Tour of Color Space](https://poynton.ca/PDFs/Guided_tour.pdf) - bài trình bày kỹ thuật rõ ràng nhất về lý do có nhiều color space đến vậy và khi nào mỗi loại quan trọng
- [PyTorch Vision Transforms Docs](https://pytorch.org/vision/stable/transforms.html) - toàn bộ pipeline các transform bạn sẽ thực sự ghép nối khi chạy production
- [How JPEG Works (Colt McAnlis)](https://www.youtube.com/watch?v=F1kYBnY6mwg) - một chuyến tham quan trực quan sắc bén về chroma subsampling, DCT, và vì sao JPEG encode YCbCr thay vì RGB
- [ImageNet Preprocessing Conventions (torchvision models)](https://pytorch.org/vision/stable/models.html) - nguồn tham chiếu chính xác cho `mean=[0.485, 0.456, 0.406]` và vì sao mọi model trong zoo đều mong đợi giá trị đó
