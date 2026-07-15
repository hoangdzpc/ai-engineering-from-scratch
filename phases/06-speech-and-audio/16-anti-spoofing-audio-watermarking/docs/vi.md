# Voice Anti-Spoofing & Audio Watermarking - ASVspoof 5, AudioSeal, WaveVerify

> Voice cloning phát triển nhanh hơn các biện pháp phòng thủ. Các hệ thống voice production năm 2026 cần hai thứ: một detector (AASIST, RawNet2) để phân loại giọng nói thật và giả, và một watermark (AudioSeal) có thể sống sót qua nén và chỉnh sửa. Trang bị cả hai hoặc đừng ship voice cloning.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 6 · 06 (Speaker Recognition), Phase 6 · 08 (Voice Cloning)
**Thời gian:** ~75 phút

## Vấn Đề

Ba biện pháp phòng thủ có liên quan với nhau:

1. **Anti-spoofing / phát hiện deepfake.** Cho một đoạn audio, nó là tổng hợp (synthetic) hay thật? Các benchmark ASVspoof (ASVspoof 2019 → 2021 → 5) là tiêu chuẩn vàng.
2. **Audio watermarking.** Nhúng một tín hiệu không thể nghe thấy vào audio được tạo ra, để một detector có thể trích xuất sau này. AudioSeal (Meta) và WavMark là các lựa chọn mã nguồn mở.
3. **Authenticated provenance (xác thực nguồn gốc).** Ký mật mã (cryptographic signing) file audio kèm metadata. C2PA / Content Authenticity Initiative.

Detection xử lý những đối tượng không hợp tác. Watermarking xử lý vấn đề tuân thủ (compliance), audio do AI tạo ra cần phải nhận dạng được là như vậy. Cả hai đều bắt buộc trong năm 2026.

## Khái Niệm

![Anti-spoofing vs watermarking vs provenance - ba lớp phòng thủ](../assets/spoofing-watermark.svg)

### ASVspoof 5, benchmark của 2024-2025

Thay đổi lớn nhất so với các phiên bản trước:

- **Dữ liệu crowdsourced** (không phải thu âm studio sạch), điều kiện thực tế hơn.
- **~2000 speakers** (so với ~100 trước đây).
- **32 attack algorithm.** TTS + voice conversion + adversarial perturbation.
- **Hai track.** Countermeasure (CM) là detection độc lập; Spoofing-robust ASV (SASV) cho hệ thống biometric.

State-of-the-art trên ASVspoof 5: ~7.23% EER. Trên ASVspoof 2019 LA cũ hơn: 0.42% EER. Triển khai thực tế: kỳ vọng 5-10% EER trên các clip "in-the-wild".

### AASIST và RawNet2, các họ model detection

**AASIST** (2021, cập nhật đến 2026). Graph-attention trên spectral feature. Hiện là SOTA trên nhiệm vụ countermeasure của ASVspoof 5.

**RawNet2.** Convolutional front-end trên raw waveform kết hợp TDNN backbone. Baseline đơn giản hơn; vẫn cạnh tranh được khi fine-tune.

**NeXt-TDNN + SSL features.** Biến thể năm 2025: kiểu ECAPA + WavLM features + focal loss. Đạt được mức 0.42% EER trên ASVspoof 2019 LA.

### AudioSeal, watermark mặc định của năm 2024

**AudioSeal** của Meta (tháng 1/2024, v0.2 tháng 12/2024). Thiết kế chính:

- **Localized (định vị được).** Phát hiện watermark theo từng frame ở độ phân giải mẫu 16 kHz (1/16000 giây).
- **Generator + detector được huấn luyện chung.** Generator học cách nhúng tín hiệu không nghe thấy được; detector học cách tìm ra nó xuyên qua các phép augmentation.
- **Robust (bền vững).** Sống sót qua nén MP3 / AAC, EQ, thay đổi tốc độ ±10%, trộn nhiễu +10 dB SNR.
- **Nhanh.** Detector chạy ở tốc độ 485× realtime; nhanh hơn WavMark 1000 lần.
- **Capacity (dung lượng).** Payload 16-bit (có thể mã hóa model ID, timestamp tạo, user ID) nhúng được trong mỗi utterance.

### WavMark

Baseline mã nguồn mở trước AudioSeal. Mạng neural khả nghịch (invertible), 32 bit/giây. Các vấn đề:

- Đồng bộ hóa (synchronization) theo kiểu brute-force chậm.
- Có thể bị loại bỏ bằng nhiễu Gaussian hoặc nén MP3.
- Không thân thiện với real-time.

### WaveVerify (tháng 7/2025)

Giải quyết các điểm yếu của AudioSeal, cụ thể là các thao tác thay đổi theo thời gian (temporal manipulation) như đảo chiều (reversal), thay đổi tốc độ. Dùng generator dựa trên FiLM kết hợp detector Mixture-of-Experts. Cạnh tranh với AudioSeal ở các đòn tấn công tiêu chuẩn; xử lý được các chỉnh sửa temporal.

### Lỗ hổng mà kẻ tấn công khai thác

Theo AudioMarkBench: "dưới pitch shift, tất cả các watermark đều cho Bit Recovery Accuracy dưới 0.6, cho thấy gần như bị loại bỏ hoàn toàn." **Pitch-shift là đòn tấn công phổ quát.** Không có watermark nào của năm 2026 hoàn toàn bền vững trước việc thay đổi pitch mạnh. Đây là lý do bạn cần detection (AASIST) song song với watermarking.

### C2PA / Content Authenticity Initiative

Không phải là kỹ thuật ML, mà là một định dạng manifest. File audio mang theo metadata được ký mật mã về công cụ tạo ra, tác giả, ngày tháng. Audobox / Seamless dùng nó. Tốt cho việc xác định nguồn gốc (provenance); nhưng vô dụng nếu kẻ xấu re-encode và xóa bỏ metadata.

## Thực Hành

### Bước 1: một detector đặc trưng phổ đơn giản (toy)

```python
def spectral_rolloff(spec, percentile=0.85):
    cum = 0
    total = sum(spec)
    if total == 0:
        return 0
    threshold = total * percentile
    for k, v in enumerate(spec):
        cum += v
        if cum >= threshold:
            return k
    return len(spec) - 1

def is_suspicious(audio):
    spec = magnitude_spectrum(audio)
    rolloff = spectral_rolloff(spec)
    return rolloff / len(spec) > 0.92
```

Giọng nói tổng hợp thường có năng lượng tần số cao bất thường phẳng. Các detector production dùng AASIST, không dùng cái này. Nhưng trực giác thì vẫn đúng.

### Bước 2: nhúng và phát hiện với AudioSeal

```python
from audioseal import AudioSeal
import torch

generator = AudioSeal.load_generator("audioseal_wm_16bits")
detector = AudioSeal.load_detector("audioseal_detector_16bits")

audio = load_wav("generated.wav", sr=16000)[None, None, :]
payload = torch.tensor([[1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0]])
watermark = generator.get_watermark(audio, sample_rate=16000, message=payload)
watermarked = audio + watermark

result, decoded_payload = detector.detect_watermark(watermarked, sample_rate=16000)
# result: số float trong [0, 1] - xác suất có mặt của watermark
# decoded_payload: 16 bit; đối chiếu với payload đã nhúng
```

### Bước 3: đánh giá, EER

```python
def eer(real_scores, fake_scores):
    thresholds = sorted(set(real_scores + fake_scores))
    best = (1.0, 0.0)
    for t in thresholds:
        far = sum(1 for s in fake_scores if s >= t) / len(fake_scores)
        frr = sum(1 for s in real_scores if s < t) / len(real_scores)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2)
    return best[1]
```

### Bước 4: tích hợp cho production

```python
def safe_tts(text, voice, clone_reference=None):
    if clone_reference is not None:
        verify_consent(user_id, clone_reference)
    audio = tts_model.synthesize(text, voice)
    audio_with_wm = audioseal_embed(audio, payload=build_payload(user_id, model_id))
    manifest = c2pa_sign(audio_with_wm, user_id, timestamp=now())
    return audio_with_wm, manifest
```

Mỗi lần generation phải mang theo: (1) watermark, (2) manifest đã ký, (3) audit log tuân thủ chính sách lưu trữ (retention policy).

## Ứng Dụng

| Trường hợp sử dụng | Biện pháp phòng thủ |
|----------|---------|
| Ship TTS / voice cloning | Nhúng AudioSeal trên mọi output (bắt buộc, không thương lượng) |
| Mở khóa bằng giọng nói (biometric voice unlock) | Ensemble AASIST + ECAPA; liveness challenge |
| Phát hiện gian lận tại call-center | AASIST trên mẫu 20% các cuộc gọi đến |
| Xác thực podcast | Ký C2PA khi upload, AudioSeal nếu do AI tạo ra |
| Nghiên cứu / huấn luyện detector | Bộ train/dev/eval của ASVspoof 5 |

## Cạm Bẫy

- **Watermark nhưng detector chưa từng chạy.** Vô nghĩa. Đưa detector vào CI của bạn.
- **Detection mà không calibrate.** AASIST được huấn luyện trên ASVspoof LA sẽ bị overfit; độ chính xác thực tế giảm. Hãy calibrate trên domain của bạn.
- **Lỗ hổng pitch-shift.** Thay đổi pitch mạnh loại bỏ hầu hết watermark. Cần có phương án dự phòng bằng detection.
- **Xóa metadata rồi re-host.** C2PA có thể bị vượt qua dễ dàng bằng cách re-encode. Luôn kết hợp cả biện pháp mật mã lẫn perceptual (watermark).
- **Liveness như là detection.** Yêu cầu user đọc một câu ngẫu nhiên. Ngăn được replay attack nhưng không ngăn được real-time cloning.

## Triển Khai

Lưu thành `outputs/skill-spoof-defender.md`. Chọn model detection, watermark, manifest provenance, và playbook vận hành cho một hệ thống triển khai voice-gen.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Toy detector + toy watermark embed/detect trên audio tổng hợp.
2. **Trung bình.** Cài `audioseal`, nhúng một payload 16-bit vào output TTS, giải mã lại. Làm hỏng audio bằng nhiễu và đo Bit Recovery Accuracy.
3. **Khó.** Fine-tune một RawNet2 hoặc AASIST trên ASVspoof 2019 LA. Đo EER. Kiểm thử trên một tập held-out gồm các clip do F5-TTS tạo ra, xem OOD detection suy giảm như thế nào.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| ASVspoof | Benchmark | Challenge diễn ra 2 năm 1 lần; 2024 = ASVspoof 5. |
| CM (countermeasure) | Detector | Classifier: giọng nói thật vs tổng hợp / chuyển đổi. |
| SASV | Speaker verif + CM | Tích hợp biometric và spoof detection. |
| AudioSeal | Watermark của Meta | Localized, payload 16-bit, nhanh hơn WavMark 485 lần. |
| Bit Recovery Accuracy | Khả năng sống sót của watermark | Tỷ lệ bit payload phục hồi được sau tấn công. |
| C2PA | Manifest provenance | Metadata mật mã về việc tạo ra / tác giả. |
| AASIST | Họ detector | SOTA anti-spoofing dựa trên graph-attention. |

## Đọc Thêm

- [Todisco et al. (2024). ASVspoof 5](https://dl.acm.org/doi/10.1016/j.csl.2025.101825) - benchmark hiện tại.
- [Defossez et al. (2024). AudioSeal](https://arxiv.org/abs/2401.17264) - watermark mặc định.
- [Chen et al. (2025). WaveVerify](https://arxiv.org/abs/2507.21150) - detector MoE cho các tấn công temporal.
- [Jung et al. (2022). AASIST](https://arxiv.org/abs/2110.01200) - backbone detection SOTA.
- [AudioMarkBench (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/5d9b7775296a641a1913ab6b4425d5e8-Paper-Datasets_and_Benchmarks_Track.pdf) - đánh giá độ bền vững.
- [C2PA specification](https://c2pa.org/specifications/specifications/) - định dạng manifest provenance.
