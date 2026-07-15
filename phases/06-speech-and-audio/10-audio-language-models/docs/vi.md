# Audio-Language Models — Qwen2.5-Omni, Audio Flamingo, GPT-4o Audio

> Các audio-language model năm 2026 có khả năng suy luận trên cả speech lẫn âm thanh môi trường và âm nhạc. Qwen2.5-Omni-7B đạt ngang GPT-4o Audio trên MMAU-Pro. Audio Flamingo Next vượt qua Gemini 2.5 Pro trên LongAudioBench. Khoảng cách giữa mô hình open và closed gần như đã được thu hẹp, ngoại trừ ở các tác vụ multi-audio, nơi mọi mô hình đều gần mức đoán ngẫu nhiên.

**Loại:** Học
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 6 · 04 (ASR), Phase 12 · 03 (Vision-Language Models), Phase 7 · 10 (Audio Transformers)
**Thời gian:** ~45 phút

## Vấn Đề

Bạn có 5 giây audio: tiếng chó sủa, ai đó hét "dừng lại!", rồi im lặng. Các câu hỏi hữu ích trải trên nhiều trục khác nhau:

- **Transcription (phiên âm).** "Người ta đã nói gì?" — thuộc phạm vi ASR.
- **Suy luận ngữ nghĩa (semantic reasoning).** "Người này có đang gặp nguy hiểm không?" — đòi hỏi hiểu đồng thời cả tiếng sủa, tiếng hét, và sự im lặng.
- **Suy luận âm nhạc.** "Nhạc cụ nào chơi giai điệu chính?"
- **Truy xuất audio dài (long-audio retrieval).** "Đoạn nào trong bài giảng 90 phút này giảng viên giải thích về gradient descent?"

Một mô hình duy nhất có thể trả lời tất cả những câu hỏi này bằng một prompt duy nhất được gọi là **audio-language model** (LALM / ALM). Đây là khái niệm tách biệt với ASR thuần túy: LALM đưa ra câu trả lời bằng ngôn ngữ tự nhiên dạng tự do, chứ không chỉ là bản transcript.

## Khái Niệm

![Audio-language model: audio encoder + projector + LLM decoder](../assets/alm-architecture.svg)

### Khuôn mẫu ba thành phần

Mọi LALM năm 2026 đều có chung một bộ khung:

1. **Audio encoder.** Whisper encoder, BEATs, CLAP, WavLM, hoặc một encoder tùy chỉnh riêng cho từng mô hình.
2. **Projector.** Lớp Linear hoặc MLP nối các đặc trưng (feature) từ audio encoder vào không gian embedding token của LLM.
3. **LLM.** Decoder dựa trên Llama / Qwen / Gemma. Nhận vào chuỗi token text và audio xen kẽ nhau; sinh ra text.

Huấn luyện:

- **Stage 1.** Đóng băng (freeze) encoder và LLM; chỉ huấn luyện projector trên dữ liệu ASR / captioning.
- **Stage 2.** Fine-tune toàn bộ hoặc LoRA trên các tác vụ audio theo hướng dẫn (instruction-following): QA, suy luận, hiểu âm nhạc.
- **Stage 3 (tùy chọn).** Thêm speech decoder để có khả năng voice-in / voice-out. Qwen2.5-Omni và AF3-Chat làm theo hướng này.

### Bản đồ các mô hình năm 2026

| Model | Backbone | Audio encoder | Output modality | Access |
|-------|----------|---------------|-----------------|--------|
| Qwen2.5-Omni-7B | Qwen2.5-7B | Custom + Whisper | text + speech | Apache-2.0 |
| Qwen3-Omni | Qwen3 | Custom | text + speech | Apache-2.0 |
| Audio Flamingo 3 | Qwen2 | AF-CLAP | text | NVIDIA non-commercial |
| Audio Flamingo Next | Qwen2 | AF-CLAP v2 | text | NVIDIA non-commercial |
| SALMONN | Vicuna | Whisper + BEATs | text | Apache-2.0 |
| LTU / LTU-AS | Llama | CAV-MAE | text | Apache-2.0 |
| GAMA | Llama | AST + Q-Former | text | Apache-2.0 |
| Gemini 2.5 Flash/Pro (closed) | Gemini | proprietary | text + speech | API |
| GPT-4o Audio (closed) | GPT-4o | proprietary | text + speech | API |

### Đối chiếu thực tế qua benchmark (2026)

**MMAU-Pro.** 1800 cặp QA bao phủ speech / sound / music / mixed. Có kèm tập con multi-audio.

| Model | Overall | Speech | Sound | Music | Multi-audio |
|-------|---------|--------|-------|-------|-------------|
| Gemini 2.5 Pro | ~60% | 73.4% | 51.9% | 64.9% | ~22% |
| Gemini 2.5 Flash | ~57% | 73.4% | 50.5% | 64.9% | 21.2% |
| GPT-4o Audio | 52.5% | — | — | — | 26.5% |
| Qwen2.5-Omni-7B | 52.2% | 57.4% | 47.6% | 61.5% | ~20% |
| Audio Flamingo 3 | ~54% | — | — | — | — |
| Audio Flamingo Next | SOTA on LongAudioBench | — | — | — | — |

Cột **multi-audio là một kết quả đáng báo động cho tất cả các mô hình.** Xác suất đoán ngẫu nhiên trên câu hỏi trắc nghiệm 4 lựa chọn là 25%; hầu hết các mô hình đều dao động quanh mức đó. Các LALM vẫn gặp khó khăn khi phải so sánh hai đoạn clip.

### LALM hữu ích ở đâu trong năm 2026

- **Kiểm tra tuân thủ (compliance audit) các bản ghi call-center.** "Nhân viên có nhắc đến điều khoản công bố bắt buộc không?"
- **Hỗ trợ tiếp cận (accessibility).** Mô tả các sự kiện âm thanh cho người khiếm thính (không chỉ là phiên âm).
- **Kiểm duyệt nội dung.** Phát hiện ngôn ngữ bạo lực, giọng điệu đe dọa, và ngữ cảnh nền.
- **Chia chương podcast / cuộc họp.** Tóm tắt theo ngữ nghĩa, không chỉ là phân lượt người nói.
- **Phân tích kho nhạc.** "Tìm tất cả các bài hát có chuyển giọng (key change) ở đoạn B."

### LALM chưa (hoặc chưa còn) hữu ích ở đâu

- Lý thuyết âm nhạc chi tiết (dưới cấp độ hợp âm).
- Suy luận theo người nói (speaker-attributed reasoning) trên các cuộc hội thoại dài (giảm chất lượng sau 10 phút).
- So sánh multi-audio (22-26% chỉ nhỉnh hơn mức ngẫu nhiên đôi chút).
- Suy luận streaming thời gian thực (hầu hết các mô hình chỉ chạy inference theo batch, offline).

## Thực Hành

### Bước 1: truy vấn Qwen2.5-Omni

```python
from transformers import AutoModelForCausalLM, AutoProcessor

processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-Omni-7B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Omni-7B", torch_dtype="auto")

audio, sr = load_wav("clip.wav", sr=16000)
messages = [{
    "role": "user",
    "content": [
        {"type": "audio", "audio": audio},
        {"type": "text", "text": "What sounds do you hear, and what's happening?"},
    ],
}]
inputs = processor.apply_chat_template(messages, tokenize=True, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=200)
print(processor.decode(output[0], skip_special_tokens=True))
```

### Bước 2: mẫu thiết kế projector

```python
import torch.nn as nn

class AudioProjector(nn.Module):
    def __init__(self, audio_dim=1280, llm_dim=4096):
        super().__init__()
        self.down = nn.Linear(audio_dim, llm_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(llm_dim, llm_dim)

    def forward(self, audio_features):
        return self.up(self.act(self.down(audio_features)))
```

Chỉ đơn giản vậy thôi. Projector thường chỉ gồm 1-3 lớp linear. Việc huấn luyện nó trên các cặp ASR (audio → transcript) chính là pretext task của Stage 1.

### Bước 3: đánh giá trên MMAU / LongAudioBench

```python
from datasets import load_dataset
mmau = load_dataset("MMAU/MMAU-Pro")

correct = 0
for item in mmau["test"]:
    answer = call_model(item["audio"], item["question"], item["choices"])
    if answer == item["correct_choice"]:
        correct += 1
print(f"Accuracy: {correct / len(mmau['test']):.3f}")
```

Hãy báo cáo kết quả theo từng nhóm (speech / sound / music / multi-audio) một cách riêng biệt. Con số tổng hợp sẽ che giấu mất chỗ mô hình đang thất bại.

## Ứng Dụng

| Task | 2026 pick |
|------|-----------|
| Free-form audio QA (open) | Qwen2.5-Omni-7B |
| Best open on long audio | Audio Flamingo Next |
| Best closed | Gemini 2.5 Pro |
| Voice-in / voice-out agent | Qwen2.5-Omni or GPT-4o Audio |
| Music reasoning | Audio Flamingo 3 or 2 (music-specialized AF-CLAP) |
| Call-center audit | Gemini 2.5 Pro via API, with RAG over your policy docs |

## Cạm Bẫy

- **Quá tin tưởng vào khả năng multi-audio.** Nếu tác vụ của bạn cần so sánh "clip nào chứa X," hiệu năng ở mức ngang ngẫu nhiên là điều có thật, không phải chuyện lý thuyết.
- **Suy giảm chất lượng với audio dài.** Sau 10 phút, khả năng gán người nói (speaker attribution) của hầu hết các mô hình đều hỏng. Hãy diarize trước (xem Lesson 6), rồi mới tóm tắt.
- **Ảo giác (hallucination) trên khoảng lặng.** Vấn đề kiểu Whisper này cũng bị các LALM dùng Whisper encoder kế thừa. Hãy dùng VAD-gate để lọc trước.
- **Chọn lọc benchmark có lợi (cherry-picking).** Các bài blog của nhà cung cấp thường chỉ nêu bật những nhóm mà mô hình làm tốt nhất. Hãy tự chạy tập con multi-audio của MMAU-Pro để kiểm chứng.

## Triển Khai

Lưu vào `outputs/skill-alm-picker.md`. Chọn LALM + tập con benchmark + output-modality (text hay speech) phù hợp cho một tác vụ audio-understanding cụ thể.

## Bài Tập

1. **Dễ.** Chạy `code/main.py` để xem một mẫu projector đơn giản (toy) cùng cơ chế định tuyến LALM giả lập (fake LALM routing) từ (audio-embedding, text-tokens) sang output tokens.
2. **Trung bình.** Chấm điểm Qwen2.5-Omni-7B trên 100 mục speech của MMAU-Pro. So sánh với con số được báo cáo trong paper.
3. **Khó.** Xây dựng một baseline audio-captioning tối giản: BEATs encoder + projector 2 lớp + Llama-3.2-1B đóng băng. Chỉ fine-tune projector trên AudioCaps. So sánh với SALMONN trên Clotho-AQA.

## Thuật Ngữ Chính

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| LALM | Audio ChatGPT | Audio encoder + projector + LLM decoder. |
| Projector | Adapter | MLP nhỏ ánh xạ đặc trưng audio vào không gian embedding của LLM. |
| MMAU | The benchmark | 10 nghìn cặp audio-QA trải rộng trên speech, sound, music. |
| MMAU-Pro | Harder MMAU | 1800 câu hỏi thiên về multi-audio / suy luận nặng. |
| LongAudioBench | Long-form eval | Các clip dài nhiều phút với truy vấn theo ngữ nghĩa. |
| Voice-in / voice-out | Speech-native | Mô hình nhận vào speech và phát ra speech mà không cần chuyển qua text. |

## Đọc Thêm

- [Chu et al. (2024). Qwen2-Audio](https://arxiv.org/abs/2407.10759) — kiến trúc tham chiếu.
- [Alibaba (2025). Qwen2.5-Omni](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) — speech-in-speech-out.
- [NVIDIA (2025). Audio Flamingo 3](https://arxiv.org/abs/2507.08128) — mô hình open dẫn đầu về audio dài.
- [NVIDIA (2026). Audio Flamingo Next](https://arxiv.org/abs/2604.10905) — SOTA trên LongAudioBench.
- [Tang et al. (2023). SALMONN](https://arxiv.org/abs/2310.13289) — người tiên phong dual-encoder.
- [MMAU-Pro leaderboard](https://mmaubenchmark.github.io/) — bảng xếp hạng trực tiếp năm 2026.
