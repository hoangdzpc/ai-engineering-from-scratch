# T5, BART - Mô hình Encoder-Decoder

> Encoder để hiểu. Decoder để sinh. Ghép hai thứ lại với nhau, ta có một mô hình được thiết kế cho các tác vụ input → output: dịch thuật, tóm tắt, viết lại, phiên âm.

**Loại:** Học
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 7 · 05 (Full Transformer), Phase 7 · 06 (BERT), Phase 7 · 07 (GPT)
**Thời gian:** ~45 phút

## Vấn đề

Decoder-only GPT và encoder-only BERT, mỗi mô hình đều lược bỏ bớt kiến trúc gốc năm 2017 để phục vụ một mục tiêu riêng. Nhưng rất nhiều tác vụ vốn có bản chất input-output:

- Dịch thuật: tiếng Anh → tiếng Pháp.
- Tóm tắt: bài báo 5.000 token → bản tóm tắt 200 token.
- Nhận dạng giọng nói: audio token → text token.
- Trích xuất có cấu trúc: văn xuôi → JSON.

Với những tác vụ này, encoder-decoder là kiến trúc phù hợp nhất. Encoder tạo ra một biểu diễn dày đặc (dense representation) của chuỗi nguồn. Decoder sinh ra output, cross-attend đến biểu diễn đó ở mỗi bước. Việc training được thực hiện theo kiểu shift-by-one ở phía output, cùng loss như GPT, chỉ khác là được điều kiện hóa (conditioned) theo output của encoder.

Hai bài báo đã định hình lối chơi hiện đại:

1. **T5** (Raffel et al. 2019). "Text-to-Text Transfer Transformer." Mọi tác vụ NLP đều được đóng khung lại thành text-in, text-out. Một kiến trúc duy nhất, một bộ vocabulary duy nhất, một loss duy nhất. Được pretrain trên nhiệm vụ dự đoán các span bị che (masked span prediction): làm hỏng (corrupt) các span trong input, rồi decode lại chúng ở output.
2. **BART** (Lewis et al. 2019). "Bidirectional and Auto-Regressive Transformer." Một denoising autoencoder: làm hỏng input theo nhiều cách khác nhau (xáo trộn, che, xóa, xoay), rồi yêu cầu decoder tái tạo lại bản gốc.

Đến năm 2026, kiến trúc encoder-decoder vẫn tồn tại ở những nơi cấu trúc input thực sự quan trọng:

- Whisper (giọng nói → văn bản).
- Stack dịch thuật của Google.
- Một số mô hình hoàn thiện/sửa code (code-completion / repair) có cấu trúc context-và-edit tách biệt rõ ràng.
- Flan-T5 và các biến thể cho các tác vụ suy luận có cấu trúc.

Decoder-only tuy giành được sự chú ý, nhưng encoder-decoder chưa bao giờ biến mất.

## Khái niệm

![Encoder-decoder with cross-attention](../assets/encoder-decoder.svg)

### Vòng lặp forward

```
source tokens ─▶ encoder ─▶ (N_src, d_model)  ──┐
                                                 │
target tokens ─▶ decoder block                   │
                 ├─▶ masked self-attention       │
                 ├─▶ cross-attention ◀───────────┘
                 └─▶ FFN
                ↓
              next-token logits
```

Điều quan trọng là encoder chỉ chạy một lần cho mỗi input. Decoder chạy theo kiểu autoregressive nhưng cross-attend đến *cùng một* output của encoder ở mọi bước. Việc cache lại output của encoder giúp tăng tốc miễn phí cho các input dài.

### Pretraining của T5, span corruption

Chọn ngẫu nhiên các span trong input (độ dài trung bình 3 token, tổng cộng 15%). Thay mỗi span bằng một sentinel duy nhất: `<extra_id_0>`, `<extra_id_1>`, v.v. Decoder chỉ cần output các span đã bị corrupt kèm theo tiền tố sentinel của chúng:

```
source: The quick <extra_id_0> fox jumps <extra_id_1> dog
target: <extra_id_0> brown <extra_id_1> over the lazy
```

Đây là tín hiệu học rẻ hơn so với việc dự đoán toàn bộ chuỗi. Trong phần ablation của bài báo T5, cách này cho kết quả cạnh tranh ngang ngửa với MLM (BERT) và prefix-LM (UniLM).

### Pretraining của BART, denoising đa nhiễu (multi-noise)

BART thử nghiệm năm hàm gây nhiễu (noising function):

1. Token masking.
2. Token deletion.
3. Text infilling (che một span, decoder phải chèn lại đúng độ dài).
4. Sentence permutation.
5. Document rotation.

Kết hợp text infilling với sentence permutation cho ra kết quả downstream tốt nhất. Decoder luôn phải tái tạo lại bản gốc. Output của BART là toàn bộ chuỗi, chứ không chỉ các span bị corrupt, nên chi phí tính toán cho pretraining của BART cao hơn T5.

### Inference

Cùng cơ chế sinh autoregressive như GPT. Các phương pháp Greedy / beam / top-p sampling đều áp dụng được. Beam search (width 4-5) là lựa chọn tiêu chuẩn cho dịch thuật và tóm tắt vì phân phối output ở đây hẹp hơn so với chat.

### Khi nào nên chọn biến thể nào trong năm 2026

| Tác vụ | Encoder-decoder? | Vì sao |
|------|------------------|-----|
| Dịch thuật | Có, thường vậy | Chuỗi nguồn rõ ràng; phân phối output cố định; beam search hoạt động tốt |
| Speech-to-text | Có (Whisper) | Input khác modality so với output; encoder định hình các đặc trưng audio |
| Chat / suy luận | Không, decoder-only | Không có "input" cố định, cuộc hội thoại chính là chuỗi |
| Hoàn thiện code (code completion) | Thường là không | Decoder-only với context dài chiếm ưu thế; các mô hình code như Qwen 2.5 Coder đều là decoder-only |
| Tóm tắt | Cách nào cũng được | BART, PEGASUS từng vượt qua các baseline decoder-only trước đây; các LLM decoder-only hiện đại đã bắt kịp |
| Trích xuất có cấu trúc | Cách nào cũng được | T5 gọn gàng vì "text → text" có thể chứa được bất kỳ định dạng output nào |

Xu hướng kể từ khoảng năm 2022: decoder-only dần chiếm lĩnh các tác vụ mà trước đây thuộc về encoder-decoder, vì (a) các LLM decoder-only được instruction-tuned có thể tổng quát hóa cho mọi tác vụ thông qua prompting, (b) một kiến trúc duy nhất dễ scale hơn hai, (c) RLHF được thiết kế mặc định cho decoder. Encoder-decoder chỉ còn giữ chỗ đứng ở những nơi modality của input khác biệt (giọng nói, hình ảnh) hoặc nơi chất lượng beam search thực sự quan trọng.

## Thực hành

Xem `code/main.py`. Chúng ta sẽ triển khai span corruption kiểu T5 trên một tập corpus nhỏ để minh họa, đây là phần hữu ích nhất của bài học vì nó xuất hiện trong mọi công thức pretraining encoder-decoder kể từ đó tới nay.

### Bước 1: span corruption

```python
def corrupt_spans(tokens, mask_rate=0.15, mean_span=3.0, rng=None):
    """Pick spans summing to ~mask_rate of tokens. Return (corrupted_input, target)."""
    n = len(tokens)
    n_mask = max(1, int(n * mask_rate))
    n_spans = max(1, int(round(n_mask / mean_span)))
    ...
```

Định dạng target theo đúng quy ước của T5: `<sent0> span0 <sent1> span1 ...`. Input đã bị corrupt xen kẽ các token không đổi với các sentinel token tại vị trí các span.

### Bước 2: kiểm tra round-trip

Từ input đã bị corrupt và target, tái tạo lại câu gốc. Nếu quá trình corrupt của bạn có thể đảo ngược được, thì forward pass đã được định nghĩa đúng đắn. Đây là một bước kiểm tra tính hợp lý (sanity check), quá trình training thực tế không bao giờ làm việc này, nhưng phép thử này rẻ và bắt được các lỗi off-by-one trong việc quản lý (bookkeeping) span.

### Bước 3: gây nhiễu kiểu BART

Năm hàm: `token_mask`, `token_delete`, `text_infill`, `sentence_permute`, `document_rotate`. Kết hợp hai trong số đó và cho xem kết quả.

## Ứng dụng

Tham khảo HuggingFace:

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer
tok = T5Tokenizer.from_pretrained("google/flan-t5-base")
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")

inputs = tok("translate English to French: Attention is all you need.", return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=32)
print(tok.decode(out[0], skip_special_tokens=True))
```

Chiêu thức của T5: tên tác vụ được đưa thẳng vào trong text input. Cùng một mô hình xử lý được hàng chục tác vụ khác nhau vì mỗi tác vụ đều là text-in, text-out. Đến năm 2026, mô hình này đã được tổng quát hóa bởi các mô hình decoder-only được instruction-tuned, nhưng chính T5 là bên đầu tiên mã hóa (codify) mẫu hình này.

## Triển khai

Xem `outputs/skill-seq2seq-picker.md`. Skill này sẽ lựa chọn giữa encoder-decoder và decoder-only cho một tác vụ mới, dựa trên cấu trúc input-output, độ trễ (latency) và mục tiêu chất lượng.

## Bài tập

1. **Dễ.** Chạy `code/main.py`, áp dụng span corruption lên một câu 30 token, kiểm tra rằng việc ghép các token nguồn không phải sentinel với các span target đã decode sẽ tái tạo lại đúng bản gốc.
2. **Trung bình.** Triển khai hàm gây nhiễu `text_infill` của BART: thay các span ngẫu nhiên bằng một token `<mask>` duy nhất, và decoder phải suy ra được đúng độ dài span cũng như nội dung của nó. Cho xem một ví dụ minh họa.
3. **Khó.** Fine-tune `flan-t5-small` trên một corpus tiếng Anh → pig-Latin nhỏ (200 cặp). Đo BLEU trên một tập held-out gồm 50 cặp. So sánh với việc fine-tune `Llama-3.2-1B` trên cùng dữ liệu, với cùng lượng compute.

## Thuật ngữ chính

| Thuật ngữ | Cách người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Encoder-decoder | "Seq2seq transformer" | Hai stack: encoder hai chiều (bidirectional) cho input, decoder nhân quả (causal) có cross-attention cho output. |
| Cross-attention | "Nơi source nói chuyện với target" | Q của decoder nhân với K/V của encoder. Đây là nơi duy nhất thông tin của encoder đi vào decoder. |
| Span corruption | "Chiêu pretraining của T5" | Thay các span ngẫu nhiên bằng sentinel token; decoder output ra các span đó. |
| Denoising objective | "Trò chơi của BART" | Áp dụng một hàm gây nhiễu lên input, huấn luyện decoder tái tạo lại chuỗi sạch (clean sequence). |
| Sentinel token | "Placeholder `<extra_id_N>`" | Các token đặc biệt đánh dấu các span bị corrupt ở source rồi đánh dấu lại chúng ở target. |
| Flan | "T5 đã được instruction-tuned" | T5 được fine-tune trên hơn 1.800 tác vụ; giúp encoder-decoder trở nên cạnh tranh trong khả năng instruction-following. |
| Beam search | "Chiến lược decoding" | Giữ lại top-k chuỗi bộ phận (partial sequence) ở mỗi bước; là chuẩn mực cho dịch thuật/tóm tắt. |
| Teacher forcing | "Input tại thời điểm training" | Trong quá trình training, đưa token output đúng (thực tế) trước đó vào decoder, thay vì token đã được sample ra. |

## Đọc thêm

- [Raffel et al. (2019). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) - T5.
- [Lewis et al. (2019). BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension](https://arxiv.org/abs/1910.13461) - BART.
- [Chung et al. (2022). Scaling Instruction-Finetuned Language Models](https://arxiv.org/abs/2210.11416) - Flan-T5.
- [Radford et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) - Whisper, mô hình encoder-decoder điển hình của năm 2026.
- [HuggingFace `modeling_t5.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_t5.py) - triển khai tham khảo.
