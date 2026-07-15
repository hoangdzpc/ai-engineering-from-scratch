# Audio Classification, Từ k-NN trên MFCCs đến AST và BEATs

> Mọi thứ từ "tiếng chó sủa và tiếng còi báo động" cho đến "đây là ngôn ngữ gì" đều là audio classification. Feature là mel. Kiến trúc thay đổi qua từng thập kỷ. Cách đánh giá vẫn là AUC, F1, và per-class recall.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 6 · 02 (Spectrograms & Mel), Phase 3 · 06 (CNNs), Phase 5 · 08 (CNNs & RNNs for Text)
**Thời gian:** ~75 phút

## The Problem

Bạn có một clip dài 10 giây. Bạn muốn biết: "đây là gì?" Âm thanh đô thị (còi báo động, máy khoan, chó sủa), lệnh thoại (yes/no/stop), nhận diện ngôn ngữ (en/es/ar), cảm xúc người nói (giận dữ/bình thường), hay âm thanh môi trường (trong nhà/ngoài trời, tiếng ồn đám đông). Tất cả những cái này đều là *audio classification*, và vào năm 2026 kiến trúc baseline đã khá chín muồi: log-mel → CNN hoặc Transformer → softmax.

Khó khăn cốt lõi không nằm ở network. Nó nằm ở dữ liệu. Các audio dataset thường có class imbalance rất nặng, domain shift mạnh (sạch so với nhiễu), và label noise (ai là người quyết định "tiếng ồn đô thị" khác với "tiếng ồn nhà hàng"?). 80% của bài toán là curation, augmentation, và evaluation, chứ không phải chuyện đổi CNN sang Transformer.

## The Concept

![Audio classification ladder: k-NN on MFCCs to AST to BEATs](../assets/audio-classification.svg)

**k-NN trên MFCCs (baseline của thập niên 1990).** Flatten MFCCs của từng clip, tính cosine similarity với một ngân hàng dữ liệu đã gán nhãn, trả về majority vote của top K. Bất ngờ là nó khá mạnh trên các dataset sạch, nhỏ (Speech Commands, ESC-50). Chạy được mà không cần GPU.

**2D CNN trên log-mels (2015-2019).** Coi log-mel `(T, n_mels)` như một bức ảnh. Áp dụng ResNet-18 hoặc kiểu VGG. Global mean pool theo trục thời gian. Softmax trên các class. Vẫn là baseline trong đa số cuộc thi Kaggle năm 2026.

**Audio Spectrogram Transformer, AST (2021-2024).** Patchify log-mel (ví dụ patch 16×16), thêm position embedding, đưa vào ViT. State of the art trên AudioSet (mAP 0.485) cho supervised learning.

**BEATs và WavLM-base (2024-2026).** Pretraining self-supervised trên hàng triệu giờ audio. Fine-tune trên task của bạn chỉ với 1-10% lượng dữ liệu supervised mà bạn từng cần. Vào năm 2026 đây là điểm khởi đầu mặc định cho audio không phải speech. BEATs-iter3 vượt AST 1-2 mAP trên AudioSet trong khi chỉ dùng 1/4 compute.

**Whisper-encoder làm frozen backbone (2024).** Lấy encoder của Whisper, bỏ decoder, gắn thêm một linear classifier. Gần đạt SOTA trên language ID và các bài classification event đơn giản mà không cần audio augmentation nào. Đây là baseline kiểu "bữa trưa miễn phí".

### Class imbalance mới là thách thức thật sự

ESC-50: 50 class, mỗi class 40 clip, cân bằng, dễ. UrbanSound8K: 10 class, imbalance tỷ lệ 10:1. AudioSet: 632 class với long tail tỷ lệ 100.000:1. Các kỹ thuật hiệu quả:

- Balanced sampling trong lúc training (không áp dụng khi evaluation).
- Mixup: nội suy tuyến tính hai clip (và nhãn của chúng) làm augmentation.
- SpecAugment: che ngẫu nhiên các dải thời gian và tần số. Đơn giản, nhưng quan trọng.

### Evaluation

- Multiclass exclusive (Speech Commands): top-1 accuracy, top-5 accuracy.
- Multiclass multi-label (AudioSet, kiểu UrbanSound): mean average precision (mAP).
- Imbalance nặng: per-class recall + macro F1.

Các con số năm 2026 bạn nên biết:

| Benchmark | Baseline | SOTA 2026 | Source |
|-----------|----------|-----------|--------|
| ESC-50 | 82% (AST) | 97.0% (BEATs-iter3) | BEATs paper (2024) |
| AudioSet mAP | 0.485 (AST) | 0.548 (BEATs-iter3) | HEAR leaderboard 2026 |
| Speech Commands v2 | 98% (CNN) | 99.0% (Audio-MAE) | HEAR v2 results |

## Build It

### Step 1: featurize

```python
def featurize_mfcc(signal, sr, n_mfcc=13, n_mels=40, frame_len=400, hop=160):
    mag = stft_magnitude(signal, frame_len, hop)
    fb = mel_filterbank(n_mels, frame_len, sr)
    mels = apply_filterbank(mag, fb)
    log = log_transform(mels)
    return [dct_ii(frame, n_mfcc) for frame in log]
```

### Step 2: fixed-length summary

```python
def summarize(mfcc_frames):
    n = len(mfcc_frames[0])
    mean = [sum(f[i] for f in mfcc_frames) / len(mfcc_frames) for i in range(n)]
    var = [
        sum((f[i] - mean[i]) ** 2 for f in mfcc_frames) / len(mfcc_frames) for i in range(n)
    ]
    return mean + var
```

Đơn giản nhưng mạnh: mean + variance qua thời gian cho ra một embedding cố định 26 chiều từ MFCC 13 hệ số. Chạy gần như tức thì. Từng đánh bại các baseline NN state-of-the-art trên ESC-50 mãi đến tận năm 2017.

### Step 3: k-NN

```python
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-12
    nb = math.sqrt(sum(x * x for x in b)) or 1e-12
    return dot / (na * nb)

def knn_classify(q, bank, labels, k=5):
    sims = sorted(range(len(bank)), key=lambda i: -cosine(q, bank[i]))[:k]
    votes = Counter(labels[i] for i in sims)
    return votes.most_common(1)[0][0]
```

### Step 4: nâng cấp lên CNN trên log-mels

Trong PyTorch:

```python
import torch.nn as nn

class AudioCNN(nn.Module):
    def __init__(self, n_mels=80, n_classes=50):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(128, n_classes)

    def forward(self, x):  # x: (B, 1, T, n_mels)
        return self.head(self.body(x).flatten(1))
```

3 triệu tham số. Train khoảng 10 phút trên ESC-50 với một RTX 4090. Đạt trên 80% accuracy.

### Step 5: lựa chọn mặc định của 2026, fine-tune BEATs

```python
from transformers import ASTFeatureExtractor, ASTForAudioClassification

ext = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
model = ASTForAudioClassification.from_pretrained(
    "MIT/ast-finetuned-audioset-10-10-0.4593",
    num_labels=50,
    ignore_mismatched_sizes=True,
)

inputs = ext(audio, sampling_rate=16000, return_tensors="pt")
logits = model(**inputs).logits
```

Với BEATs, dùng `microsoft/BEATs-base` qua thư viện `beats`; API của transformers có cùng cấu trúc.

## Use It

Bộ công cụ năm 2026:

| Situation | Start with |
|-----------|-----------|
| Dataset rất nhỏ (<1000 clip) | k-NN trên MFCC mean (baseline của bạn) + audio augmentation |
| Dataset trung bình (1K-100K) | Fine-tune BEATs hoặc AST |
| Dataset lớn (>100K) | Train from scratch hoặc fine-tune Whisper-encoder |
| Real-time, edge | CNN 40-MFCC, quantize về int8 (kiểu KWS) |
| Multi-label (AudioSet) | BEATs-iter3 với BCE loss + mixup + SpecAugment |
| Language ID | MMS-LID, baseline SpeechBrain VoxLingua107 |

Quy tắc quyết định: **bắt đầu từ một frozen backbone, không phải một model mới toanh**. Fine-tune head của BEATs cho bạn 95% hiệu năng của SOTA chỉ trong vài giờ, không phải vài tuần.

## Ship It

Lưu thành `outputs/skill-classifier-designer.md`. Chọn kiến trúc, augmentation, chiến lược cân bằng class, và eval metric cho một audio classification task cụ thể.

## Exercises

1. **Easy.** Chạy `code/main.py`. Nó train baseline k-NN MFCC trên một dataset tổng hợp 4 class (các tone thuần ở các cao độ khác nhau). Báo cáo confusion matrix.
2. **Medium.** Thay `summarize` bằng [mean, var, skew, kurtosis]. 4-moment pooling có vượt qua mean+var trên cùng dataset tổng hợp đó không?
3. **Hard.** Dùng `torchaudio`, train một 2D CNN trên ESC-50 fold 1. Báo cáo accuracy 5-fold cross-validation. Thêm SpecAugment (time mask = 20, freq mask = 10) và báo cáo mức chênh lệch.

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| AudioSet | ImageNet của audio | Dataset 2 triệu clip, 632 class, weakly-labeled từ YouTube của Google. |
| ESC-50 | Benchmark classification nhỏ | 50 class × 40 clip âm thanh môi trường. |
| AST | Audio Spectrogram Transformer | ViT trên các patch log-mel; SOTA năm 2021. |
| BEATs | Audio self-supervised | Model của Microsoft, iter3 dẫn đầu AudioSet tính đến 2026. |
| Mixup | Augmentation theo cặp | `x = λ·x1 + (1-λ)·x2; y = λ·y1 + (1-λ)·y2`. |
| SpecAugment | Augmentation dựa trên mask | Che (zero-out) ngẫu nhiên các dải thời gian và tần số của spectrogram. |
| mAP | Metric multi-label chính | Mean average precision qua các class và threshold. |

## Further Reading

- [Gong, Chung, Glass (2021). AST: Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778), kiến trúc chuẩn từ 2021-2024.
- [Chen et al. (2022, rev. 2024). BEATs: Audio Pre-Training with Acoustic Tokenizers](https://arxiv.org/abs/2212.09058), lựa chọn mặc định từ 2024 trở đi.
- [Park et al. (2019). SpecAugment](https://arxiv.org/abs/1904.08779), phương pháp audio augmentation chiếm ưu thế.
- [Piczak (2015). ESC-50 dataset](https://github.com/karolpiczak/ESC-50), benchmark 50 class vẫn còn được dùng rộng rãi.
- [Gemmeke et al. (2017). AudioSet](https://research.google.com/audioset/), taxonomy 632 class từ YouTube; vẫn là chuẩn vàng.
