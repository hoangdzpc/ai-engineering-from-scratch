# Speech Recognition (ASR) - CTC, RNN-T, Attention

> Speech recognition thực chất là audio classification tại từng timestep, được ghép lại bởi một sequence model "biết" tiếng Anh và biết im lặng. CTC, RNN-T, và attention là ba cách để làm điều đó. Hãy chọn một cách và hiểu rõ vì sao.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần trước:** Phase 6 · 02 (Spectrograms & Mel), Phase 5 · 08 (CNNs & RNNs for Text), Phase 5 · 10 (Attention)
**Thời gian:** ~45 phút

## Vấn đề

Bạn có một đoạn clip 10 giây, 16 kHz. Bạn muốn có một chuỗi ký tự: "turn on the kitchen lights". Thách thức nằm ở cấu trúc: các audio frame không khớp một-một với các ký tự. Từ "okay" có thể kéo dài 200 ms hoặc 1200 ms. Khoảng lặng (silence) chen giữa câu nói. Một số phoneme dài hơn những phoneme khác. Số lượng output token không được biết trước.

Có ba cách tiếp cận để giải quyết vấn đề này:

1. **CTC (Connectionist Temporal Classification).** Xuất ra xác suất token cho từng frame, bao gồm cả một token đặc biệt gọi là *blank*. Ở bước decode, gộp (collapse) các ký tự lặp và loại bỏ blank. Không autoregressive, tốc độ nhanh. Được dùng bởi wav2vec 2.0, MMS.
2. **RNN-T (Recurrent Neural Network Transducer).** Một joint network dự đoán token tiếp theo dựa trên frame encoder và các token trước đó. Có thể streaming. Được dùng bởi ASR on-device của Google, NVIDIA Parakeet.
3. **Attention encoder-decoder.** Encoder nén audio thành các hidden state, decoder cross-attend vào đó để sinh token theo kiểu autoregressive. Được dùng bởi Whisper, SeamlessM4T.

Vào năm 2026, SOTA WER trên LibriSpeech test-clean là 1.4% (Parakeet-TDT-1.1B, NVIDIA) và 1.58% (Whisper-Large-v3-turbo). Khác biệt về con số thì rất nhỏ, nhưng khác biệt khi triển khai thực tế (deployment) lại rất lớn.

## Khái niệm

![Ba cách hình thức hóa ASR: CTC, RNN-T, attention-encoder-decoder](../assets/asr-formulations.svg)

**Trực giác về CTC.** Cho encoder xuất ra `T` phân phối xác suất ở mức frame trên `V+1` token (V ký tự cộng với blank). Với một chuỗi target `y` có độ dài `U < T`, bất kỳ cách alignment (căn chỉnh) frame nào mà khi gộp lại cho ra `y` đều được tính. CTC loss là tổng trên tất cả các alignment như vậy. Khi inference: lấy argmax ở từng frame, gộp các ký tự lặp, loại bỏ blank.

Ưu điểm: không autoregressive, có thể streaming, không cần lookahead. Nhược điểm: *giả định độc lập có điều kiện (conditional independence assumption)*, tức mỗi dự đoán ở một frame độc lập với các frame khác, nên không có internal language model. Có thể khắc phục bằng cách dùng thêm một external LM thông qua beam search hoặc shallow fusion.

**Trực giác về RNN-T.** Thêm vào một mạng *predictor* để embed lịch sử token, và một *joiner* để kết hợp trạng thái của predictor với frame của encoder thành một phân phối chung trên `V+1` (số `+1` là null / không phát ra token nào). Mô hình này minh thị hóa (explicitly model) sự phụ thuộc có điều kiện mà CTC đã bỏ qua. Có thể streaming vì mỗi bước chỉ điều kiện hóa dựa trên các frame và token đã qua.

Ưu điểm: vừa streaming được vừa có internal LM. Nhược điểm: việc training phức tạp hơn và tốn nhiều bộ nhớ hơn (do loss lattice 3 chiều); các RNN-T loss kernel đã trở thành cả một hạng mục thư viện riêng.

**Attention encoder-decoder.** Encoder (6 đến 32 tầng transformer) xử lý các frame log-mel. Decoder (6 đến 32 tầng transformer) cross-attend vào output của encoder để sinh token theo kiểu autoregressive. Không bị ràng buộc bởi alignment, attention có thể "nhìn" vào bất kỳ đâu trong audio. Không streaming được, trừ khi giới hạn phạm vi attention (như chunked Whisper-Streaming, 2024).

Ưu điểm: chất lượng cao nhất cho ASR offline, dễ train với các công cụ seq2seq tiêu chuẩn. Nhược điểm: độ trễ khi autoregressive tỷ lệ thuận với độ dài output, không thể streaming nếu không có thêm kỹ thuật (engineering) đặc biệt.

### WER: con số quan trọng nhất

**Word Error Rate** = `(S + D + I) / N`, trong đó S là số lần thay thế (substitutions), D là số lần xóa (deletions), I là số lần chèn thêm (insertions), N là số từ trong câu tham chiếu (reference). Con số này tương ứng với Levenshtein edit distance tính ở mức từ. Càng thấp càng tốt. WER trên 20% nhìn chung là không dùng được; dưới 5% được xem là ngang tầm con người (human-parity) đối với speech đọc sẵn (read speech). Các con số năm 2026 trên các benchmark tiêu chuẩn:

| Model | LibriSpeech test-clean | LibriSpeech test-other | Kích thước |
|-------|------------------------|------------------------|------|
| Parakeet-TDT-1.1B | 1.40% | 2.78% | 1.1B params |
| Whisper-Large-v3-turbo | 1.58% | 3.03% | 809M |
| Canary-1B Flash | 1.48% | 2.87% | 1B |
| Seamless M4T v2 | 1.7% | 3.5% | 2.3B |

Tất cả các model trên đều dựa trên encoder-decoder hoặc RNN-T. Các hệ thống CTC thuần túy (wav2vec 2.0) đứng ở khoảng 1.8 đến 2.1% trên test-clean.

## Xây dựng

### Bước 1: greedy CTC decode

```python
def ctc_greedy(frame_logits, blank=0, vocab=None):
    # frame_logits: list of per-frame probability vectors
    preds = [max(range(len(p)), key=lambda i: p[i]) for p in frame_logits]
    out = []
    prev = -1
    for p in preds:
        if p != prev and p != blank:
            out.append(p)
        prev = p
    return "".join(vocab[i] for i in out) if vocab else out
```

Có hai quy tắc: gộp các ký tự lặp liên tiếp, loại bỏ blank. Ví dụ: `a a _ _ a b b _ c` cho ra `a a b c`.

### Bước 2: beam-search CTC

```python
def ctc_beam(frame_logits, beam=8, blank=0):
    import math
    beams = [([], 0.0)]  # (tokens, log_prob)
    for p in frame_logits:
        log_p = [math.log(max(pi, 1e-10)) for pi in p]
        candidates = []
        for seq, lp in beams:
            for t, lpt in enumerate(log_p):
                new = seq[:] if t == blank else (seq + [t] if not seq or seq[-1] != t else seq)
                candidates.append((new, lp + lpt))
        candidates.sort(key=lambda x: -x[1])
        beams = candidates[:beam]
    return beams[0][0]
```

Trong thực tế, người ta dùng prefix tree beam search kết hợp LM fusion; đoạn code trên chỉ là bộ khung khái niệm (conceptual skeleton).

### Bước 3: WER

```python
def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[len(r)][len(h)] / max(1, len(r))
```

### Bước 4: inference với Whisper

```python
import whisper
model = whisper.load_model("large-v3-turbo")
result = model.transcribe("clip.wav")
print(result["text"])
```

Chỉ với một dòng lệnh, ta có mô hình ASR đa dụng (general ASR) mạnh nhất năm 2026. Chạy trên GPU 24 GB với tốc độ khoảng 20 lần so với thời gian thực (realtime).

### Bước 5: streaming với Parakeet hoặc wav2vec 2.0

```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="nvidia/parakeet-tdt-1.1b")
for chunk in streaming_audio():
    print(asr(chunk, return_timestamps=True))
```

Streaming ASR cần chunked encoder attention và trạng thái carryover (carryover state); hãy dùng một thư viện hỗ trợ điều này (NeMo cho Parakeet, `transformers` pipeline với `chunk_length_s`).

## Ứng dụng thực tế

Bộ công cụ (stack) năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Tiếng Anh, offline, chất lượng tối đa | Whisper-large-v3-turbo |
| Đa ngôn ngữ, ổn định | SeamlessM4T v2 |
| Streaming, độ trễ thấp | Parakeet-TDT-1.1B hoặc Riva |
| Edge, mobile, độ trễ dưới 500 ms | Whisper-Tiny quantized hoặc Moonshine (2024) |
| Nội dung dài (long-form) | Whisper kết hợp chunking dựa trên VAD (WhisperX) |
| Chuyên biệt theo domain (y tế, pháp lý) | Fine-tune wav2vec 2.0 kết hợp domain LM fusion |

## Những cạm bẫy vẫn còn tồn tại năm 2026

- **Không có VAD.** Chạy Whisper trên đoạn im lặng sẽ sinh ra hallucination (nội dung bịa đặt, ví dụ "Thanks for watching!"). Luôn dùng VAD để gate (chặn lọc) trước.
- **WER ở mức ký tự, từ, hay subword.** Hãy báo cáo WER ở mức từ (word-level) *sau khi* đã chuẩn hóa (normalization: viết thường, bỏ dấu câu).
- **Trôi language ID.** Cơ chế tự động nhận diện ngôn ngữ (LID) của Whisper đôi khi định tuyến sai các clip nhiễu sang tiếng Nhật hoặc tiếng Wales; hãy ép `language="en"` khi bạn đã biết trước ngôn ngữ.
- **Clip dài mà không chunking.** Whisper có cửa sổ (window) giới hạn 30 giây. Hãy dùng `chunk_length_s=30, stride=5` cho các clip dài hơn.

## Đưa vào sử dụng

Lưu lại thành `outputs/skill-asr-picker.md`. Chọn model, chiến lược decoding, cách chunking, và LM fusion phù hợp cho một mục tiêu triển khai (deployment target) cụ thể.

## Bài tập

1. **Dễ.** Chạy `code/main.py`. Nó sẽ decode greedy một output CTC được dựng sẵn và tính WER so với một câu tham chiếu.
2. **Trung bình.** Hiện thực đúng prefix-tree beam search ở Bước 2 (phải xử lý đúng quy tắc gộp blank). So sánh với greedy trên một bộ dữ liệu tổng hợp gồm 10 ví dụ.
3. **Khó.** Dùng `whisper-large-v3-turbo` trên [LibriSpeech test-clean](https://www.openslr.org/12). Tính WER trên 100 câu đầu tiên. So sánh với các con số đã công bố.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| CTC | Loss dựa trên blank-token | Tổng biên (marginal) trên tất cả các alignment frame-to-token có thể; không autoregressive. |
| RNN-T | Loss cho streaming | CTC cộng thêm predictor dự đoán token tiếp theo; xử lý được thứ tự từ (word-order). |
| Attention enc-dec | Kiểu Whisper | Encoder kết hợp decoder cross-attend; chất lượng offline tốt nhất. |
| WER | Con số bạn báo cáo | `(S+D+I)/N` tính ở mức từ. |
| Blank | Sự trống rỗng | Token đặc biệt trong CTC báo hiệu "frame này không phát ra gì". |
| LM fusion | External language model | Cộng thêm log-prob có trọng số từ LM trong quá trình beam search. |
| VAD | Cổng chặn im lặng | Voice activity detector; cắt bỏ phần không phải speech. |

## Đọc thêm

- [Graves et al. (2006). Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf) - bài báo gốc về CTC.
- [Graves (2012). Sequence Transduction with RNNs](https://arxiv.org/abs/1211.3711) - bài báo gốc về RNN-T.
- [Radford et al. / OpenAI (2022). Whisper: Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) - bài báo gốc năm 2022; phần mở rộng v3-turbo ra mắt năm 2024.
- [NVIDIA NeMo - Parakeet-TDT card](https://huggingface.co/nvidia/parakeet-tdt-1.1b) - model dẫn đầu 2026 Open ASR Leaderboard.
- [Hugging Face - Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) - benchmark trực tiếp trên hơn 25 model.
