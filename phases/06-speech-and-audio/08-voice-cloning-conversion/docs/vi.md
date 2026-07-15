# Voice Cloning & Voice Conversion

> Voice cloning đọc văn bản của bạn bằng giọng của người khác. Voice conversion chuyển đổi giọng nói của bạn thành giọng của người khác trong khi vẫn giữ nguyên nội dung bạn đã nói. Cả hai đều dựa trên cùng một cách phân rã: tách speaker identity (danh tính người nói) khỏi content (nội dung).

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 6 · 06 (Speaker Recognition), Phase 6 · 07 (TTS)
**Thời gian:** ~75 phút

## Vấn Đề

Vào năm 2026, một đoạn audio 5 giây là đủ để tạo ra một bản clone chất lượng cao cho giọng nói của bất kỳ ai, chỉ với một GPU tiêu dùng phổ thông. ElevenLabs, F5-TTS, OpenVoice v2, VoiceBox đều đã hỗ trợ zero-shot hoặc few-shot cloning. Công nghệ này vừa là một điều tốt đẹp (TTS hỗ trợ tiếp cận, lồng tiếng, giọng nói hỗ trợ người khuyết tật) vừa là một vũ khí (cuộc gọi lừa đảo, deepfake chính trị, đánh cắp sở hữu trí tuệ).

Có hai tác vụ liên quan chặt chẽ với nhau:

- **Voice cloning (phía TTS):** text + giọng tham chiếu 5 giây → audio bằng giọng đó.
- **Voice conversion (phía speech):** audio nguồn (người A nói X) + giọng tham chiếu của người B → audio của B nói X.

Cả hai đều phân rã một waveform thành (content, speaker, prosody) rồi kết hợp lại content từ một nguồn với speaker từ nguồn khác.

Ràng buộc quan trọng mà bạn phải tuân thủ khi triển khai vào năm 2026: **watermarking (đánh dấu ẩn) và consent gates (cơ chế xác nhận đồng ý) là bắt buộc theo luật ở EU (AI Act, có hiệu lực thi hành từ tháng 8/2026) và ở California (AB 2905, có hiệu lực từ 2025)**. Pipeline của bạn phải phát ra một watermark không nghe thấy được và từ chối các bản clone không có sự đồng ý.

## Khái Niệm

![Voice cloning vs conversion: factorize, swap speaker, recombine](../assets/voice-cloning.svg)

**Zero-shot cloning.** Đưa một đoạn clip 5 giây vào một model đã được huấn luyện trên hàng nghìn người nói. Speaker encoder ánh xạ đoạn clip đó thành một speaker embedding; TTS decoder điều kiện hóa trên embedding đó cộng với text.

Được dùng bởi: F5-TTS (2024), YourTTS (2022), XTTS v2 (2024), OpenVoice v2 (2024).

**Few-shot fine-tuning.** Ghi âm 5-30 phút giọng nói mục tiêu. LoRA-fine-tune một base model trong khoảng một giờ. Chất lượng nhảy vọt từ "tạm ổn" lên "không thể phân biệt được". Coqui và ElevenLabs đều hỗ trợ pattern này; cộng đồng cũng dùng nó với F5-TTS.

**Voice conversion (VC).** Có hai nhánh:

- **Recognition-synthesis.** Chạy một model kiểu ASR để trích xuất content representation (ví dụ: soft phoneme posteriors, PPGs), rồi tổng hợp lại (resynthesize) với speaker embedding mục tiêu. Bền vững với ngôn ngữ và giọng vùng miền (accent). Được dùng bởi KNN-VC (2023), Diff-HierVC (2023).
- **Disentanglement.** Huấn luyện một autoencoder tách content, speaker và prosody riêng biệt trong latent space tại bottleneck. Hoán đổi speaker embedding tại thời điểm inference. Chất lượng thấp hơn nhưng nhanh hơn. Được dùng bởi AutoVC (2019), các biến thể VITS-VC.

**Neural codec-based cloning (2024+).** VALL-E, VALL-E 2, NaturalSpeech 3, VoiceBox, đều xử lý audio như các discrete token từ SoundStream / EnCodec, huấn luyện một model autoregressive lớn hoặc flow-matching trên các codec token. Chất lượng tương đương ElevenLabs trên các prompt ngắn.

### Vấn đề đạo đức, không phải một phần bổ sung tùy ý

**Watermarking.** PerTh (Perth) và SilentCipher (2024) nhúng một ID khoảng 16-32 bit vào audio một cách không thể nghe thấy được. Vẫn tồn tại sau khi re-encode, streaming, và các chỉnh sửa thông thường. Đã sẵn sàng cho production, mã nguồn mở.

**Consent gates.** Mỗi output được clone phải đi kèm với một bản ghi consent (đồng ý) có thể kiểm chứng được. "Tôi, Rohit, vào ngày 2026-04-22, cho phép sử dụng giọng nói này cho mục đích X." Lưu trữ trong một log chống giả mạo (tamper-evident).

**Detection (phát hiện).** AASIST, RawNet2, và Wav2Vec2-AASIST là các detector đã có sẵn. Cuộc thi ASVspoof 2025 đã công bố EER (tỷ lệ lỗi tương đương) từ 0.8-2.3% cho các detector hiện đại nhất khi đối đầu với output từ ElevenLabs, VALL-E 2, và Bark.

### Số liệu (2026)

| Model | Zero-shot? | SECS (độ tương đồng với target) | WER (độ dễ hiểu) | Tham số |
|-------|-----------|--------------------|--------------|--------|
| F5-TTS | Có | 0.72 | 2.1% | 335M |
| XTTS v2 | Có | 0.65 | 3.5% | 470M |
| OpenVoice v2 | Có | 0.70 | 2.8% | 220M |
| VALL-E 2 | Có | 0.77 | 2.4% | 370M |
| VoiceBox | Có | 0.78 | 2.1% | 330M |

SECS > 0.70 nhìn chung là không thể phân biệt được với giọng gốc đối với hầu hết người nghe.

## Thực Hành

### Bước 1: phân rã bằng recognition-synthesis (demo chỉ có code trong main.py)

```python
def clone_pipeline(ref_audio, text, target_embedder, tts_model):
    speaker_emb = target_embedder.encode(ref_audio)
    mel = tts_model(text, speaker=speaker_emb)
    return vocoder(mel)
```

Về mặt khái niệm thì đơn giản; phần khối lượng công việc triển khai nằm ở `tts_model` và speaker encoder.

### Bước 2: zero-shot clone với F5-TTS

```python
from f5_tts.api import F5TTS
tts = F5TTS()
wav = tts.infer(
    ref_file="rohit_5s.wav",
    ref_text="The quick brown fox jumps over the lazy dog.",
    gen_text="Please add milk and bread to my list.",
)
```

Transcript tham chiếu phải khớp chính xác với audio; nếu không khớp sẽ làm hỏng phần alignment (căn chỉnh).

### Bước 3: voice conversion với KNN-VC

```python
import torch
from knnvc import KNNVC  # 2023 model, https://github.com/bshall/knn-vc
vc = KNNVC.load("wavlm-base-plus")
out_wav = vc.convert(source="my_voice.wav", target_pool=["alice_1.wav", "alice_2.wav"])
```

KNN-VC chạy WavLM để trích xuất embedding cho từng frame của cả nguồn và target pool, sau đó thay thế mỗi frame nguồn bằng frame gần nhất (nearest neighbor) trong pool. Đây là phương pháp non-parametric (không tham số), hoạt động tốt chỉ với một phút giọng nói mục tiêu.

### Bước 4: nhúng watermark

```python
from silentcipher import SilentCipher
sc = SilentCipher(model="2024-06-01")
payload = b"consent_id:abc123;ts:1745353200"
watermarked = sc.embed(wav, sr=24000, message=payload)
detected = sc.detect(watermarked, sr=24000)   # trả về payload dạng bytes
```

Khoảng 32 bit payload, vẫn có thể phát hiện được sau khi re-encode MP3 và có nhiễu nhẹ.

### Bước 5: consent gate

```python
def cloned_inference(text, ref_audio, consent_record):
    assert verify_signature(consent_record), "Signed consent required"
    assert consent_record["speaker_id"] == hash_speaker(ref_audio)
    wav = tts.infer(ref_file=ref_audio, gen_text=text)
    wav = watermark(wav, payload=consent_record["id"])
    return wav
```

## Áp Dụng

Stack công nghệ năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Zero-shot clone 5 giây, mã nguồn mở | F5-TTS hoặc OpenVoice v2 |
| Cloning thương mại cho production | ElevenLabs Instant Voice Clone v2.5 |
| Voice conversion (chuyển đổi giọng) | KNN-VC hoặc Diff-HierVC |
| Fine-tune nhiều người nói | StyleTTS 2 + speaker adapter |
| Cloning đa ngôn ngữ | XTTS v2 hoặc VALL-E X |
| Phát hiện deepfake | Wav2Vec2-AASIST |

## Cạm Bẫy

- **Transcript tham chiếu không khớp.** F5-TTS và các model tương tự yêu cầu văn bản tham chiếu phải khớp chính xác với audio tham chiếu, kể cả dấu câu.
- **Audio tham chiếu bị vọng âm (reverberant).** Tiếng vọng làm hỏng bản clone. Hãy ghi âm khô (dry), micro đặt gần.
- **Cảm xúc không khớp.** Nếu tham chiếu huấn luyện là "vui vẻ", bản clone sẽ luôn nghe vui vẻ với mọi nội dung. Hãy khớp cảm xúc của bản tham chiếu với mục đích sử dụng thực tế.
- **Rò rỉ ngôn ngữ (language leakage).** Clone một người nói tiếng Anh rồi yêu cầu model nói tiếng Pháp thường vẫn mang theo accent tiếng Anh; hãy dùng các model cross-lingual (XTTS, VALL-E X).
- **Không có watermark.** Không thể triển khai hợp pháp ở EU kể từ tháng 8/2026.

## Hoàn Thiện

Lưu lại thành `outputs/skill-voice-cloner.md`. Thiết kế một pipeline cloning hoặc conversion có kèm consent gate + watermark + mục tiêu chất lượng.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Minh họa việc hoán đổi speaker embedding bằng cách tính cosine giữa hai "speaker" trước và sau khi hoán đổi.
2. **Trung bình.** Dùng OpenVoice v2 để clone giọng nói của chính bạn. Đo SECS giữa bản tham chiếu và bản clone. Đo CER thông qua Whisper.
3. **Khó.** Áp dụng watermark SilentCipher cho 20 bản clone, cho chạy qua encode+decode MP3 128 kbps, rồi phát hiện payload. Báo cáo độ chính xác bit (bit-accuracy).

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Zero-shot clone | 5 giây là đủ | Model đã pretrain + speaker embedding; không cần huấn luyện thêm. |
| PPG | Phonetic posteriorgram | Posterior của ASR theo từng frame, dùng làm content representation không phụ thuộc ngôn ngữ. |
| KNN-VC | Chuyển đổi bằng nearest-neighbor | Thay thế mỗi frame nguồn bằng frame gần nhất trong target pool. |
| Neural codec TTS | Kiểu VALL-E | Model AR trên các token EnCodec/SoundStream. |
| Watermark | Chữ ký không nghe thấy được | Các bit được nhúng vào audio, vẫn tồn tại sau khi re-encode. |
| SECS | Độ trung thực của cloning | Cosine giữa speaker embedding của target và của bản clone. |
| AASIST | Detector deepfake | Model anti-spoof; phát hiện giọng nói được tổng hợp. |

## Đọc Thêm

- [Chen et al. (2024). F5-TTS](https://arxiv.org/abs/2410.06885), zero-shot cloning mã nguồn mở SOTA.
- [Baevski et al. / Microsoft (2023). VALL-E](https://arxiv.org/abs/2301.02111) và [VALL-E 2 (2024)](https://arxiv.org/abs/2406.05370), neural-codec TTS.
- [Qian et al. (2019). AutoVC](https://arxiv.org/abs/1905.05879), voice conversion dựa trên disentanglement.
- [Baas, Waubert de Puiseau, Kamper (2023). KNN-VC](https://arxiv.org/abs/2305.18975), VC dựa trên retrieval.
- [SilentCipher (2024), Audio Watermarking](https://github.com/sony/silentcipher), watermark audio 32-bit sẵn sàng cho production.
- [Kết quả ASVspoof 2025](https://www.asvspoof.org/), cuộc đua vũ trang giữa detector và synthesizer, cập nhật năm 2026.
