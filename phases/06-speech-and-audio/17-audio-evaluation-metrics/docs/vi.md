# Đánh giá Audio, WER, MOS, UTMOS, MMAU, FAD, và các Leaderboard mở

> Bạn không thể ship thứ mà bạn không thể đo lường. Bài học này liệt kê các metric của năm 2026 cho từng tác vụ audio: ASR (WER, CER, RTFx), TTS (MOS, UTMOS, SECS, WER-on-ASR-round-trip), audio-language (MMAU, LongAudioBench), music (FAD, CLAP), và speaker (EER). Cùng với các leaderboard để bạn so sánh.

**Loại:** Learn
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 6 · 04, 06, 07, 09, 10; Phase 2 · 09 (Model Evaluation)
**Thời gian:** ~60 phút

## Vấn đề

Mỗi tác vụ audio có nhiều metric, mỗi metric đo một khía cạnh khác nhau. Dùng sai metric là cách nhanh nhất để ship một model trông rất đẹp trên dashboard nhưng lại tệ hại khi vào production. Danh sách chuẩn năm 2026:

| Tác vụ | Chính | Phụ |
|------|---------|-----------|
| ASR | WER | CER · RTFx · first-token latency |
| TTS | MOS / UTMOS | SECS · WER-on-ASR-round-trip · CER · TTFA |
| Voice cloning | SECS (ECAPA cosine) | MOS · CER |
| Speaker verification | EER | minDCF · FAR / FRR tại operating point |
| Diarization | DER | JER · speaker confusion |
| Audio classification | top-1 · mAP | macro F1 · per-class recall |
| Music generation | FAD | CLAP · listening panel MOS |
| Audio language model | MMAU-Pro | LongAudioBench · AudioCaps FENSE |
| Streaming S2S | latency P50/P95 | WER · MOS |

## Khái niệm

![Audio evaluation matrix — metrics vs tasks vs 2026 leaderboards](../assets/eval-landscape.svg)

### Metric cho ASR

**WER (Word Error Rate).** `(S + D + I) / N`. Chuyển về chữ thường, loại bỏ dấu câu, chuẩn hóa số trước khi tính điểm. Dùng `jiwer` hoặc `whisper_normalizer` của OpenAI. &lt; 5% tương đương với read speech ở mức human-parity.

**CER (Character Error Rate).** Cùng công thức nhưng ở cấp độ ký tự. Dùng cho các ngôn ngữ có thanh điệu (tiếng Quan Thoại, tiếng Quảng Đông) nơi việc phân đoạn từ (word segmentation) khó xác định rõ ràng.

**RTFx (inverse real-time factor).** Số giây audio xử lý được trên mỗi giây thời gian thực (wall-clock). Càng cao càng tốt. Parakeet-TDT đạt 3380×. Whisper-large-v3 ở mức ~30×.

**First-token latency.** Thời gian thực từ lúc nhận audio đầu vào đến token transcript đầu tiên. Yếu tố quan trọng cho streaming. Deepgram Nova-3: ~150 ms.

### Metric cho TTS

**MOS (Mean Opinion Score).** Điểm đánh giá của con người từ 1 đến 5. Là chuẩn vàng nhưng chậm. Cần thu thập từ 20+ người nghe cho mỗi mẫu, 100+ mẫu cho mỗi model.

**UTMOS (2022-2026).** Bộ dự đoán MOS học máy (learned MOS predictor). Tương quan ~0.9 với MOS của con người trên các benchmark chuẩn. F5-TTS: UTMOS 3.95; ground truth: 4.08.

**SECS (Speaker Encoder Cosine Similarity).** Dùng cho voice cloning. Độ tương đồng cosine giữa embedding ECAPA của reference và output được clone. &gt; 0.75 = bản clone có thể nhận diện được.

**WER-on-ASR-round-trip.** Chạy Whisper trên output của TTS, tính WER so với văn bản đầu vào. Phát hiện được các regression về độ dễ hiểu (intelligibility). SOTA năm 2026: &lt; 2% CER.

**TTFA (time-to-first-audio).** Độ trễ thời gian thực. Kokoro-82M: ~100 ms; F5-TTS: ~1 s.

### Riêng cho Voice-cloning

Bộ ba **SECS + MOS + CER**. Bản clone có SECS cao nhưng MOS thấp nghĩa là timbre đúng nhưng nghe không tự nhiên; ngược lại nghĩa là giọng tự nhiên nhưng sai người nói.

### Speaker verification

**EER (Equal Error Rate).** Ngưỡng (threshold) mà tại đó False Accept Rate bằng False Reject Rate. ECAPA trên VoxCeleb1-O: 0.87%.

**minDCF (min Detection Cost).** Chi phí có trọng số tại một operating point được chọn (thường là FAR=0.01). Sát với thực tế production hơn EER.

### Diarization

**DER (Diarization Error Rate).** `(FA + Miss + Confusion) / total_speaker_time`. Là tổng của phần trăm speech bị bỏ sót, speech báo động giả (false-alarm), và nhầm lẫn người nói. Trên bộ AMI meetings: DER ~10-20% là mức thực tế. pyannote 3.1 + bản thương mại Precision-2: &lt;10% DER trên audio thu âm tốt.

**JER (Jaccard Error Rate).** Phương án thay thế cho DER, ít bị lệch bởi các đoạn (segment) ngắn.

### Audio classification

Multi-label: **mAP (mean Average Precision)** trên tất cả các lớp (class). AudioSet: 0.548 mAP cho BEATs-iter3.

Multi-class loại trừ lẫn nhau: **top-1, top-5 accuracy**. Speech Commands v2: 99.0% top-1 (Audio-MAE).

Mất cân bằng dữ liệu: **macro F1** + **per-class recall**. Nên báo cáo theo từng lớp, vì accuracy tổng hợp sẽ che giấu việc lớp nào đang thất bại.

### Music generation

**FAD (Fréchet Audio Distance).** Khoảng cách giữa phân phối embedding VGGish của audio thật và audio sinh ra. MusicGen-small trên MusicCaps: 4.5. MusicLM: 4.0. Càng thấp càng tốt.

**CLAP Score.** Điểm căn chỉnh (alignment) giữa text và audio, dùng embedding CLAP. &gt; 0.3 = mức căn chỉnh hợp lý.

**Listening panel MOS.** Vẫn là tiếng nói cuối cùng cho nhạc chất lượng consumer. Suno v5 đạt ELO 1293 trên TTS Arena (từ các so sánh cặp do con người đánh giá).

### Benchmark cho Audio-language

**MMAU (Massive Multi-Audio Understanding).** 10 nghìn cặp audio-QA.

**MMAU-Pro.** 1800 mục khó, chia thành bốn nhóm: speech / sound / music / multi-audio. Xác suất ngẫu nhiên là 25% với lựa chọn 4 phương án. Gemini 2.5 Pro tổng thể đạt ~60%; multi-audio chỉ ~22% trên tất cả các model.

**LongAudioBench.** Các đoạn clip dài nhiều phút với câu hỏi về ngữ nghĩa. Audio Flamingo Next vượt qua Gemini 2.5 Pro.

**AudioCaps / Clotho.** Các benchmark về captioning. Metric SPICE, CIDEr, FENSE.

### Streaming speech-to-speech

**Latency P50 / P95 / P99.** Thời gian thực từ lúc người dùng nói xong đến phản hồi âm thanh đầu tiên nghe được. Moshi: 200 ms; GPT-4o Realtime: 300 ms.

**WER / MOS** trên output.

**Độ nhạy khi ngắt lời (Barge-in responsiveness).** Thời gian từ lúc người dùng ngắt lời đến khi assistant tắt tiếng (mute). Mục tiêu &lt; 150 ms.

### Các leaderboard năm 2026

| Leaderboard | Các hạng mục | URL |
|------------|--------|-----|
| Open ASR Leaderboard (HF) | Tiếng Anh + đa ngôn ngữ + long-form | `huggingface.co/spaces/hf-audio/open_asr_leaderboard` |
| TTS Arena (HF) | TTS tiếng Anh | `huggingface.co/spaces/TTS-AGI/TTS-Arena` |
| Artificial Analysis Speech | TTS + STT, ELO từ vote theo cặp | `artificialanalysis.ai/speech` |
| MMAU-Pro | LALM reasoning | `mmaubenchmark.github.io` |
| SpeakerBench / VoxSRC | Speaker recognition | `voxsrc.github.io` |
| MMAU music subset | Music LALM | (bên trong MMAU) |
| HEAR benchmark | Audio tự giám sát (self-supervised) | `hearbenchmark.com` |

## Xây dựng

### Bước 1: WER với chuẩn hóa

```python
from jiwer import wer, Compose, ToLowerCase, RemovePunctuation, Strip

transform = Compose([ToLowerCase(), RemovePunctuation(), Strip()])
score = wer(
    truth="Please turn on the lights.",
    hypothesis="please turn on the light",
    truth_transform=transform,
    hypothesis_transform=transform,
)
# ~0.17
```

### Bước 2: WER round-trip cho TTS

```python
def ttr_wer(tts_model, asr_model, texts):
    errors = []
    for txt in texts:
        audio = tts_model.synthesize(txt)
        recog = asr_model.transcribe(audio)
        errors.append(wer(truth=txt, hypothesis=recog))
    return sum(errors) / len(errors)
```

### Bước 3: SECS cho voice cloning

```python
from speechbrain.inference.speaker import EncoderClassifier
sv = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb")

emb_ref = sv.encode_batch(load_wav("reference.wav"))
emb_clone = sv.encode_batch(load_wav("cloned.wav"))
secs = torch.nn.functional.cosine_similarity(emb_ref, emb_clone, dim=-1).item()
```

### Bước 4: FAD cho music generation

```python
from frechet_audio_distance import FrechetAudioDistance
fad = FrechetAudioDistance()
score = fad.get_fad_score("generated_folder/", "reference_folder/")
```

### Bước 5: EER cho speaker verification (cùng code với Lesson 6)

```python
def eer(same_scores, diff_scores):
    thresholds = sorted(set(same_scores + diff_scores))
    best = (1.0, 0.0)
    for t in thresholds:
        far = sum(1 for s in diff_scores if s >= t) / len(diff_scores)
        frr = sum(1 for s in same_scores if s < t) / len(same_scores)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2)
    return best[1]
```

## Áp dụng

Gắn mỗi lần deploy với một bộ đánh giá (eval harness) cố định, chạy trên mọi bản cập nhật model. Ba quy tắc cốt lõi:

1. **Chuẩn hóa trước khi tính điểm.** Chữ thường, loại dấu câu, khai triển số. Ghi rõ quy tắc chuẩn hóa đã dùng.
2. **Báo cáo phân phối, không chỉ giá trị trung bình.** P50/P95/P99 cho latency. Per-class recall cho classification. Per-category cho MMAU.
3. **Chạy ít nhất một benchmark công khai chuẩn.** Kể cả khi dữ liệu production của bạn khác biệt, việc báo cáo trên Open ASR / TTS Arena / MMAU giúp người review so sánh táo với táo (apples-to-apples).

## Cạm bẫy

- **Ngoại suy quá mức của UTMOS.** Được huấn luyện trên speech sạch kiểu VCTK, nên đánh giá kém với audio nhiễu / bị clone / có cảm xúc.
- **Thiên lệch của MOS panel.** 20 worker trên Amazon Mechanical Turk không tương đương 20 người dùng mục tiêu. Nếu rủi ro cao, hãy trả tiền cho một panel chuyên biệt (domain panel).
- **FAD phụ thuộc vào tập tham chiếu (reference set).** Cần so sánh với cùng một phân phối tham chiếu giữa các model.
- **WER tổng hợp (aggregate).** WER tổng thể 5% có thể che giấu WER 30% ở giọng có accent. Cần báo cáo theo từng nhóm nhân khẩu học.
- **Bão hòa benchmark công khai.** Hầu hết các model tiên phong (frontier) đã gần chạm trần trên các benchmark chuẩn. Hãy xây dựng một tập held-out nội bộ phản ánh đúng traffic thực tế của bạn.

## Triển khai

Lưu thành `outputs/skill-audio-evaluator.md`. Chọn metric, benchmark, và định dạng báo cáo cho bất kỳ lần release audio model nào.

## Bài tập

1. **Dễ.** Chạy `code/main.py`. Tính WER / CER / EER / SECS / FAD-ish / MMAU-ish trên các input mẫu (toy inputs).
2. **Trung bình.** Xây dựng một eval harness cho WER round-trip của TTS. Chạy output từ Kokoro hoặc F5-TTS của bạn qua Whisper. Tính WER trên 50 prompt. Đánh dấu các prompt có WER &gt; 10%.
3. **Khó.** Chấm điểm lựa chọn LALM ở Lesson 10 của bạn trên các tập con MMAU-Pro speech + multi-audio (mỗi tập 50 mục). Báo cáo accuracy theo từng category và so sánh với con số đã công bố.

## Thuật ngữ chính

| Thuật ngữ | Cách người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| WER | Điểm ASR | `(S+D+I)/N` ở cấp độ từ sau khi chuẩn hóa. |
| CER | WER theo ký tự | Dùng cho ngôn ngữ có thanh điệu hoặc hệ thống cấp ký tự. |
| MOS | Đánh giá của con người | Điểm 1-5; 20+ người nghe × 100 mẫu. |
| UTMOS | Bộ dự đoán MOS bằng ML | Model đã học; tương quan ~0.9 với MOS của con người. |
| SECS | Độ tương đồng voice-clone | Cosine ECAPA giữa reference và bản clone. |
| EER | Điểm speaker verification | Ngưỡng mà tại đó FAR = FRR. |
| DER | Điểm diarization | (FA + Miss + Confusion) / total. |
| FAD | Chất lượng music-gen | Khoảng cách Fréchet trên embedding VGGish. |
| RTFx | Throughput | Số giây audio xử lý trên mỗi giây thời gian thực. |

## Đọc thêm

- [jiwer](https://github.com/jitsi/jiwer), thư viện WER/CER kèm công cụ chuẩn hóa.
- [UTMOS (Saeki et al. 2022)](https://arxiv.org/abs/2204.02152), bộ dự đoán MOS đã học.
- [Fréchet Audio Distance (Kilgour et al. 2019)](https://arxiv.org/abs/1812.08466), chuẩn cho music-gen.
- [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard), bảng xếp hạng trực tiếp năm 2026.
- [TTS Arena](https://huggingface.co/spaces/TTS-AGI/TTS-Arena), leaderboard TTS dựa trên vote của con người.
- [MMAU-Pro benchmark](https://mmaubenchmark.github.io/), leaderboard reasoning cho LALM.
- [HEAR benchmark](https://hearbenchmark.com/), các benchmark audio SSL.
