# OCR & Hiểu tài liệu (Document Understanding)

> OCR là một pipeline ba giai đoạn, phát hiện các ô chứa văn bản, nhận dạng ký tự, rồi sắp xếp bố cục. Mọi hệ thống OCR hiện đại đều sắp xếp lại các giai đoạn này hoặc gộp chúng làm một.

**Loại:** Học + Ứng dụng
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 4 Lesson 06 (Detection), Phase 7 Lesson 02 (Self-Attention)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Nắm được pipeline OCR cổ điển (detect -> recognise -> layout) và các phương án end-to-end hiện đại (Donut, Qwen-VL-OCR)
- Triển khai CTC loss (Connectionist Temporal Classification) để huấn luyện OCR dạng sequence-to-sequence
- Sử dụng PaddleOCR hoặc EasyOCR để phân tích tài liệu trong production mà không cần huấn luyện
- Phân biệt OCR, layout parsing và document understanding, và chọn đúng công cụ cho từng tác vụ

## Vấn đề

Hình ảnh chứa đầy văn bản xuất hiện ở khắp nơi: hóa đơn, receipt, giấy tờ tùy thân, sách scan, biểu mẫu, bảng trắng, biển hiệu, ảnh chụp màn hình. Trích xuất dữ liệu có cấu trúc từ chúng, không chỉ là các ký tự mà còn là "đây là tổng số tiền", là một trong những bài toán ứng dụng thị giác máy tính có giá trị cao nhất.

Lĩnh vực này chia thành ba lớp kỹ năng:

1. **OCR thuần túy**: biến pixel thành văn bản.
2. **Layout parsing**: nhóm output của OCR thành các vùng (tiêu đề, nội dung, bảng, header).
3. **Document understanding**: trích xuất các trường có cấu trúc ("invoice_total = $42.50") từ layout.

Mỗi lớp đều có cách tiếp cận cổ điển và hiện đại, và khoảng cách giữa "tôi muốn lấy văn bản từ ảnh" và "tôi cần tổng số tiền từ hóa đơn này" lớn hơn nhiều so với những gì đa số các team nhận ra.

## Khái niệm

### Pipeline cổ điển

```mermaid
flowchart LR
    IMG["Image"] --> DET["Text detection<br/>(DB, EAST, CRAFT)"]
    DET --> BOX["Word/line<br/>bounding boxes"]
    BOX --> CROP["Crop each region"]
    CROP --> REC["Recognition<br/>(CRNN + CTC)"]
    REC --> TXT["Text strings"]
    TXT --> LAY["Layout<br/>ordering"]
    LAY --> OUT["Reading-order text"]

    style DET fill:#dbeafe,stroke:#2563eb
    style REC fill:#fef3c7,stroke:#d97706
    style OUT fill:#dcfce7,stroke:#16a34a
```

- **Text detection** tạo ra các tứ giác (quadrilaterals) theo từng dòng hoặc từng từ.
- **Recognition** crop mỗi vùng về một chiều cao cố định, chạy qua CNN + BiLSTM + CTC để sinh ra chuỗi ký tự.
- **Layout** tái tạo lại thứ tự đọc (trên xuống dưới, trái sang phải với chữ Latin; khác đi với tiếng Ả Rập, tiếng Nhật).

### CTC trong một đoạn văn

Recognition trong OCR tạo ra một chuỗi có độ dài thay đổi từ một feature map có độ dài cố định. CTC (Graves và cộng sự, 2006) cho phép huấn luyện việc này mà không cần alignment ở cấp ký tự. Model xuất ra một phân phối trên (vocab + blank) tại mỗi time step; CTC loss marginalise (lấy tổng biên) trên tất cả các alignment mà sau khi gộp các ký tự lặp và loại bỏ blank sẽ cho ra đúng văn bản mục tiêu.

```
raw output: "h h h _ _ e e l l _ l l o _ _"
after merge repeats and remove blanks: "hello"
```

CTC là lý do CRNN hoạt động tốt vào năm 2015 và vẫn còn huấn luyện phần lớn các model OCR trong production vào năm 2026.

### Các model end-to-end hiện đại

- **Donut** (Kim và cộng sự, 2022), một ViT encoder + một text decoder; đọc ảnh và sinh ra JSON trực tiếp. Không cần text detector, không cần layout module.
- **TrOCR**, ViT + transformer decoder cho OCR ở cấp độ dòng.
- **Qwen-VL-OCR / InternVL**, các vision-language model đầy đủ được fine-tune cho tác vụ OCR; độ chính xác tốt nhất vào năm 2026 trên các tài liệu phức tạp.
- **PaddleOCR**, pipeline DB + CRNN cổ điển đóng gói thành một package production trưởng thành; vẫn là con ngựa thồ (workhorse) mã nguồn mở.

Các model end-to-end cần nhiều dữ liệu và compute hơn nhưng tránh được sự tích lũy sai số của pipeline nhiều giai đoạn.

### Layout parsing

Với các tài liệu có cấu trúc, chạy một layout detector (LayoutLMv3, DocLayNet) để gán nhãn cho mỗi vùng: Title, Paragraph, Figure, Table, Footnote. Thứ tự đọc lúc này trở thành "duyệt qua các vùng theo thứ tự layout, rồi nối lại."

Với các biểu mẫu, dùng model **Key-Value extraction** (Donut cho tài liệu giàu tính trực quan, LayoutLMv3 cho bản scan thông thường). Chúng nhận đầu vào là ảnh + văn bản đã detect + vị trí, rồi dự đoán các cặp key-value có cấu trúc.

### Các chỉ số đánh giá

- **Character Error Rate (CER)**, khoảng cách Levenshtein / độ dài của reference. Càng thấp càng tốt. Mục tiêu production: < 2% trên bản scan sạch.
- **Word Error Rate (WER)**, tương tự nhưng ở cấp độ từ.
- **F1 trên các trường có cấu trúc**, dùng cho tác vụ key-value; đo xem `{invoice_total: 42.50}` có xuất hiện đúng hay không.
- **Edit distance trên JSON**, dùng cho document parsing end-to-end; paper Donut giới thiệu normalised tree edit distance.

## Xây dựng nó

### Bước 1: CTC loss + bộ giải mã greedy

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0):
    """
    log_probs:      (T, N, C) log-softmax over vocab including blank at index 0
    targets:        (N, S) int targets (no blanks)
    input_lengths:  (N,) per-sample time steps used
    target_lengths: (N,) per-sample target length
    """
    return F.ctc_loss(log_probs, targets, input_lengths, target_lengths,
                      blank=blank, reduction="mean", zero_infinity=True)


def greedy_ctc_decode(log_probs, blank=0):
    """
    log_probs: (T, N, C) log-softmax
    returns: list of index sequences (blanks removed, repeats merged)
    """
    preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    out = []
    for seq in preds:
        decoded = []
        prev = None
        for idx in seq:
            if idx != prev and idx != blank:
                decoded.append(idx)
            prev = idx
        out.append(decoded)
    return out
```

`F.ctc_loss` dùng cài đặt CuDNN hiệu quả khi có sẵn. Bộ giải mã greedy đơn giản hơn beam search và thường chỉ chênh trong khoảng 1% CER so với beam search.

### Bước 2: Bộ nhận dạng CRNN tối giản

CNN + BiLSTM tối giản cho OCR cấp độ dòng.

```python
class TinyCRNN(nn.Module):
    def __init__(self, vocab_size=40, hidden=128, feat=32):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, feat, 3, 1, 1), nn.BatchNorm2d(feat), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(feat, feat * 2, 3, 1, 1), nn.BatchNorm2d(feat * 2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(feat * 2, feat * 4, 3, 1, 1), nn.BatchNorm2d(feat * 4), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(feat * 4, feat * 4, 3, 1, 1), nn.BatchNorm2d(feat * 4), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
        )
        self.rnn = nn.LSTM(feat * 4, hidden, bidirectional=True, batch_first=True)
        self.head = nn.Linear(hidden * 2, vocab_size)

    def forward(self, x):
        # x: (N, 1, H, W)
        f = self.cnn(x)                # (N, C, H', W')
        f = f.mean(dim=2).transpose(1, 2)  # (N, W', C)
        h, _ = self.rnn(f)
        return F.log_softmax(self.head(h).transpose(0, 1), dim=-1)  # (W', N, vocab)
```

Input có chiều cao cố định (CNN max-pool chiều cao xuống 1). Chiều rộng chính là chiều thời gian dùng cho CTC.

### Bước 3: OCR tổng hợp (synthetic)

Sinh ra các chuỗi chữ số đen trên nền trắng để chạy một smoke test end-to-end.

```python
import numpy as np

def synthetic_line(text, height=32, char_width=16):
    W = char_width * len(text)
    img = np.ones((height, W), dtype=np.float32)
    for i, c in enumerate(text):
        x = i * char_width
        shade = 0.0 if c.isalnum() else 0.5
        img[6:height - 6, x + 2:x + char_width - 2] = shade
    return img


def build_batch(strings, vocab):
    H = 32
    W = 16 * max(len(s) for s in strings)
    imgs = np.ones((len(strings), 1, H, W), dtype=np.float32)
    target_lengths = []
    targets = []
    for i, s in enumerate(strings):
        imgs[i, 0, :, :16 * len(s)] = synthetic_line(s)
        ids = [vocab.index(c) for c in s]
        targets.extend(ids)
        target_lengths.append(len(ids))
    return torch.from_numpy(imgs), torch.tensor(targets), torch.tensor(target_lengths)


vocab = ["_"] + list("0123456789abcdefghijklmnopqrstuvwxyz")
imgs, targets, lengths = build_batch(["hello", "world"], vocab)
print(f"images: {imgs.shape}   targets: {targets.shape}   lengths: {lengths.tolist()}")
```

Một dataset OCR thực tế sẽ thêm font chữ, noise, xoay, làm mờ, và màu sắc. Pipeline ở trên vẫn giữ nguyên hệt như vậy.

### Bước 4: Phác thảo huấn luyện

```python
model = TinyCRNN(vocab_size=len(vocab))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(200):
    strings = ["abc" + str(step % 10)] * 4 + ["xyz" + str((step + 1) % 10)] * 4
    imgs, targets, target_lens = build_batch(strings, vocab)
    log_probs = model(imgs)  # (W', 8, vocab)
    input_lens = torch.full((8,), log_probs.size(0), dtype=torch.long)
    loss = ctc_loss(log_probs, targets, input_lens, target_lens, blank=0)
    opt.zero_grad(); loss.backward(); opt.step()
```

Loss sẽ giảm từ khoảng 3 xuống khoảng 0.2 sau 200 bước trên dữ liệu tổng hợp đơn giản này.

## Ứng dụng nó

Ba hướng đi production:

- **PaddleOCR**, trưởng thành, nhanh, đa ngôn ngữ. Sử dụng chỉ với một dòng: `paddleocr.PaddleOCR(lang="en").ocr(image_path)`.
- **EasyOCR**, thuần Python, đa ngôn ngữ, backbone PyTorch.
- **Tesseract**, cổ điển; vẫn hữu ích cho các tài liệu scan cũ khi các model khác gặp khó khăn.

Với document parsing end-to-end, dùng Donut hoặc một VLM:

```python
from transformers import DonutProcessor, VisionEncoderDecoderModel

processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-cord-v2")
```

Với receipt, hóa đơn, và biểu mẫu có cấu trúc lặp lại, hãy fine-tune Donut. Với tài liệu bất kỳ hoặc OCR cần khả năng suy luận (reasoning), một VLM như Qwen-VL-OCR là lựa chọn mặc định hiện nay.

## Sản phẩm bàn giao

Lesson này tạo ra:

- `outputs/prompt-ocr-stack-picker.md`, một prompt giúp chọn Tesseract / PaddleOCR / Donut / VLM-OCR dựa trên loại tài liệu, ngôn ngữ, và cấu trúc.
- `outputs/skill-ctc-decoder.md`, một skill viết bộ giải mã CTC greedy và beam-search từ đầu, bao gồm cả length normalisation.

## Bài tập

1. **(Dễ)** Huấn luyện TinyCRNN trên các chuỗi số ngẫu nhiên 5 chữ số trong 500 bước. Báo cáo CER trên một tập held-out.
2. **(Trung bình)** Thay bộ giải mã greedy bằng beam search (beam_width=5). Báo cáo mức chênh lệch CER. Beam search thắng trên loại input nào?
3. **(Khó)** Dùng PaddleOCR trên một tập 20 hóa đơn, trích xuất các dòng mặt hàng (line items), và tính F1 so với ground truth gán nhãn thủ công cho các cặp {item_name, price}.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| OCR | "Text từ pixel" | Biến các vùng ảnh thành chuỗi ký tự |
| CTC | "Loss không cần alignment" | Loss huấn luyện một sequence model mà không cần nhãn ở từng time step; marginalise trên các alignment |
| CRNN | "Model OCR cổ điển" | Bộ trích xuất đặc trưng dạng Conv + BiLSTM + CTC; baseline năm 2015 vẫn được dùng trong production |
| Donut | "OCR end-to-end" | ViT encoder + text decoder; sinh JSON trực tiếp từ ảnh |
| Layout parsing | "Tìm các vùng" | Phát hiện và gán nhãn các vùng Title/Table/Figure/Paragraph trong tài liệu |
| Reading order | "Chuỗi văn bản" | Thứ tự sắp xếp các vùng đã nhận dạng thành một câu; đơn giản với chữ Latin, phức tạp với layout hỗn hợp |
| CER / WER | "Tỉ lệ lỗi" | Khoảng cách Levenshtein / độ dài reference tính theo cấp ký tự hoặc cấp từ |
| VLM-OCR | "LLM biết đọc" | Một vision-language model được huấn luyện hoặc prompt cho tác vụ OCR; SOTA hiện tại trên các tài liệu phức tạp |

## Đọc thêm

- [CRNN (Shi và cộng sự, 2015)](https://arxiv.org/abs/1507.05717), kiến trúc CNN+RNN+CTC gốc
- [CTC (Graves và cộng sự, 2006)](https://www.cs.toronto.edu/~graves/icml_2006.pdf), paper CTC gốc; chứa đầy đủ và cô đọng các ý tưởng thuật toán
- [Donut (Kim và cộng sự, 2022)](https://arxiv.org/abs/2111.15664), document understanding transformer không cần OCR
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), stack OCR production mã nguồn mở
