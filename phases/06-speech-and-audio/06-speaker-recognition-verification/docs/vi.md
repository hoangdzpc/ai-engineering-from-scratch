# Speaker Recognition & Verification

> ASR hỏi "họ nói gì?" Speaker recognition hỏi "ai nói câu đó?" Về mặt toán học thì trông giống nhau, embeddings cộng với cosine, nhưng mọi quyết định production đều xoay quanh một con số duy nhất: EER.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 6 · 02 (Spectrograms & Mel), Phase 5 · 22 (Embedding Models)
**Thời gian:** ~45 phút

## Vấn Đề

Một user nói một passphrase. Bạn muốn biết: đây có đúng là người mà họ tự nhận không (*verification*, 1:1), hay đây là người đầu tiên trong enrollment bank của bạn (*identification*, 1:N)? Hay không phải cả hai, đây là một speaker không xác định (*open-set*)?

Trước 2018: GMM-UBM + i-vectors. EER khá ổn nhưng dễ vỡ khi channel thay đổi (điện thoại vs laptop) và khi cảm xúc thay đổi. 2018-2022: x-vectors (TDNN backbone huấn luyện với angular margin). 2022+: ECAPA-TDNN và WavLM-large embeddings. Đến 2026, lĩnh vực này bị chi phối bởi ba model và một metric.

Metric đó là **EER**, Equal Error Rate (tỷ lệ lỗi cân bằng). Đặt decision threshold sao cho False Accept Rate = False Reject Rate. Điểm giao nhau đó chính là EER. Metric này xuất hiện trong mọi paper, mọi leaderboard, mọi cuộc gọi mua sắm (procurement).

## Khái Niệm

![Enrollment + verification pipeline with embedding + cosine + EER](../assets/speaker-verification.svg)

**Pipeline.** Enrollment: ghi âm 5-30 giây của target speaker; tính một embedding có kích thước cố định (192 chiều cho ECAPA-TDNN, 256 chiều cho WavLM-large). Verification: lấy embedding của utterance test; tính cosine similarity; so sánh với một threshold.

**ECAPA-TDNN (2020, vẫn thống trị năm 2026).** Emphasized Channel Attention, Propagation and Aggregation - Time-Delay Neural Network. Các khối 1D conv với squeeze-excitation, multi-head attention pooling, theo sau là một linear layer xuống 192 chiều. Được huấn luyện trên VoxCeleb 1+2 (2.700 speakers, 1,1 triệu utterances) với Additive Angular Margin loss (AAM-softmax).

**WavLM-SV (2022+).** Fine-tune một pretrained WavLM-large SSL backbone với AAM loss. Chất lượng cao hơn nhưng chậm hơn, 300+ MB so với 15 MB.

**x-vector (baseline).** TDNN + statistics pooling. Kinh điển, vẫn hữu ích trên CPU / edge.

**AAM-softmax.** Softmax thông thường với thêm margin `m` trong không gian góc: `cos(θ + m)` cho lớp đúng. Buộc các lớp phải tách biệt nhau về góc. Thường dùng `m=0.2`, scale `s=30`.

### Scoring

- **Cosine** giữa embedding enrollment và embedding test. Ra quyết định dựa trên threshold.
- **PLDA (Probabilistic LDA).** Chiếu embeddings vào một latent space nơi same-speaker vs different-speaker có một likelihood ratio dạng closed-form. Được thêm vào trên cosine để giảm 10-20% EER. Là chuẩn phổ biến trước 2020, nay chỉ dùng trong các thiết lập closed-set.
- **Score normalization.** `S-norm` hoặc `AS-norm`: chuẩn hóa mỗi score theo một cohort gồm mean và std của imposter. Thiết yếu cho eval cross-domain.

### Những con số cần biết (2026)

| Model | VoxCeleb1-O EER | Params | Throughput (A100) |
|-------|-----------------|--------|-------------------|
| x-vector (classic) | 3,10% | 5 M | 400× RT |
| ECAPA-TDNN | 0,87% | 15 M | 200× RT |
| WavLM-SV large | 0,42% | 316 M | 20× RT |
| Pyannote 3.1 segmentation + embedding | 0,65% | 6 M | 100× RT |
| ReDimNet (2024) | 0,39% | 24 M | 100× RT |

### Diarization

"Ai nói lúc nào" trong một clip có nhiều speaker. Pipeline: VAD → segment → embed từng segment → cluster (agglomerative hoặc spectral) → làm mượt boundary. Stack hiện đại: `pyannote.audio` 3.1, gói gọn speaker segmentation + embedding + clustering trong một lệnh gọi. SOTA DER năm 2026 trên AMI khoảng 15% (giảm từ 23% năm 2022).

## Thực Hành

### Bước 1: toy embedding từ MFCC statistics

```python
def embed_mfcc_stats(signal, sr):
    frames = featurize_mfcc(signal, sr, n_mfcc=13)
    mean = [sum(f[i] for f in frames) / len(frames) for i in range(13)]
    std = [
        math.sqrt(sum((f[i] - mean[i]) ** 2 for f in frames) / len(frames))
        for i in range(13)
    ]
    return mean + std  # 26-d
```

Không phải SOTA chút nào, chỉ để dạy học. `code/main.py` dùng cái này làm proof-of-concept trên dữ liệu speaker tổng hợp (synthetic).

### Bước 2: cosine similarity + threshold

```python
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0

def verify(enroll, test, threshold=0.75):
    return cosine(enroll, test) >= threshold
```

### Bước 3: EER từ các cặp similarity

```python
def eer(same_scores, diff_scores):
    thresholds = sorted(set(same_scores + diff_scores))
    best = (1.0, 1.0, 0.0)  # (fa, fr, threshold)
    for t in thresholds:
        fr = sum(1 for s in same_scores if s < t) / len(same_scores)
        fa = sum(1 for s in diff_scores if s >= t) / len(diff_scores)
        if abs(fa - fr) < abs(best[0] - best[1]):
            best = (fa, fr, t)
    return (best[0] + best[1]) / 2, best[2]
```

Trả về (eer, threshold_at_eer). Báo cáo cả hai giá trị.

### Bước 4: production với SpeechBrain

```python
from speechbrain.pretrained import EncoderClassifier

clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")

# enroll: average the embeddings of 3-5 clean samples
enroll = torch.stack([clf.encode_batch(load(x)) for x in enrollment_clips]).mean(0)
# verify
score = clf.similarity(enroll, clf.encode_batch(load("test.wav"))).item()
verdict = score > 0.25   # ECAPA typical threshold; tune on your data
```

### Bước 5: diarize với pyannote

```python
from pyannote.audio import Pipeline

pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
diarization = pipe("meeting.wav", num_speakers=None)
for turn, _, speaker in diarization.itertracks(yield_label=True):
    print(f"{turn.start:.1f}–{turn.end:.1f}  {speaker}")
```

## Ứng Dụng

Stack năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Closed-set 1:1 verification, edge | ECAPA-TDNN + cosine threshold |
| Open-set verification, cloud | WavLM-SV + AS-norm |
| Diarization (meetings, podcasts) | `pyannote/speaker-diarization-3.1` |
| Anti-spoofing (chống replay / deepfake) | AASIST hoặc RawNet2 |
| Tiny embedded (KWS + enrollment) | Titanet-Small (NeMo) |

## Cạm Bẫy

- **Channel mismatch.** Model huấn luyện trên VoxCeleb (video web) khác với audio cuộc gọi điện thoại. Luôn eval trên đúng channel mục tiêu.
- **Utterance quá ngắn.** EER giảm mạnh khi audio test dưới 3 giây.
- **Enrollment bị nhiễu.** Chỉ một sample enrollment nhiễu cũng làm hỏng anchor. Dùng ít nhất 3 sample sạch rồi lấy trung bình.
- **Threshold cố định qua các điều kiện khác nhau.** Luôn tune threshold trên một dev set held-out lấy từ đúng domain mục tiêu.
- **Cosine trên embeddings chưa normalize.** L2-normalize trước, nếu không magnitude sẽ lấn át.

## Sản Phẩm Bàn Giao

Lưu thành `outputs/skill-speaker-verifier.md`. Chọn model, enrollment protocol, kế hoạch tune threshold, và các biện pháp chống gian lận (fraud safeguards).

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Xây dựng các "speaker" tổng hợp (profile âm sắc khác nhau), enroll, tính EER trên một danh sách 100 cặp trial.
2. **Trung bình.** Dùng SpeechBrain ECAPA trên 30 utterance của VoxCeleb1 (5 speaker × 6 utterance mỗi người). Tính EER với cosine so với PLDA.
3. **Khó.** Xây dựng pipeline đầy đủ enroll → diarize → verify với `pyannote.audio`. Đánh giá DER trên tập dev AMI.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| EER | Metric chủ đạo | Threshold nơi False Accept = False Reject. |
| Verification | 1:1 | "Đây có phải Alice không?" |
| Identification | 1:N | "Ai đang nói?" |
| Open-set | Có thể có unknown | Test set có thể chứa các speaker chưa enroll. |
| Enrollment | Đăng ký | Tính embedding tham chiếu của một speaker. |
| AAM-softmax | Loss | Softmax kèm additive angular margin; buộc các cluster tách biệt. |
| PLDA | Scoring kinh điển | Probabilistic LDA; scoring theo likelihood-ratio trên embeddings. |
| DER | Metric diarization | Diarization Error Rate, tổng của miss + false alarm + confusion. |

## Đọc Thêm

- [Snyder et al. (2018). X-Vectors: Robust DNN Embeddings for Speaker Recognition](https://www.danielpovey.com/files/2018_icassp_xvectors.pdf) - paper kinh điển về deep-embedding.
- [Desplanques et al. (2020). ECAPA-TDNN](https://arxiv.org/abs/2005.07143) - kiến trúc thống trị 2020-2026.
- [Chen et al. (2022). WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing](https://arxiv.org/abs/2110.13900) - SSL backbone cho SV và diarization.
- [Bredin et al. (2023). pyannote.audio 3.1](https://github.com/pyannote/pyannote-audio) - stack diarization + embedding cho production.
- [VoxCeleb leaderboard (cập nhật 2026)](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/) - bảng xếp hạng EER hiện tại giữa các model.
