# BERT - Masked Language Modeling

> GPT dự đoán từ tiếp theo. BERT dự đoán một từ bị thiếu. Chỉ khác nhau một câu, nhưng tạo ra nửa thập kỷ thay đổi trong mọi thứ liên quan đến embedding.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 7 · 05 (Full Transformer), Phase 5 · 02 (Text Representation)
**Time:** ~45 minutes

## The Problem

Vào năm 2018, mọi task NLP, từ sentiment, NER, QA, cho đến entailment, đều phải train một model riêng từ đầu trên dữ liệu gán nhãn của chính nó. Chưa có checkpoint "hiểu tiếng Anh" nào được pre-train sẵn để bạn fine-tune. ELMo (2018) cho thấy có thể pre-train contextual embeddings bằng bidirectional LSTM; nó có giúp ích nhưng không tổng quát hóa tốt.

BERT (Devlin et al. 2018) đặt câu hỏi: điều gì sẽ xảy ra nếu ta lấy một transformer encoder, train nó trên mọi câu văn trên internet, và bắt nó dự đoán các từ bị thiếu dựa vào ngữ cảnh ở cả hai phía? Sau đó bạn chỉ cần fine-tune một head cho downstream task của mình. Hiệu quả về tham số (parameter efficiency) khi đó là một điều gây kinh ngạc.

Kết quả: chỉ trong 18 tháng, BERT và các biến thể của nó (RoBERTa, ALBERT, ELECTRA) đã thống trị mọi bảng xếp hạng NLP tồn tại. Đến năm 2020, mọi công cụ tìm kiếm, hệ thống kiểm duyệt nội dung, và hệ thống semantic search trên thế giới đều có một BERT bên trong.

Đến năm 2026, các model encoder-only vẫn là công cụ phù hợp nhất cho classification, retrieval, và structured extraction, chúng chạy nhanh hơn 5 đến 10 lần trên mỗi token so với decoder, và embedding của chúng là nền tảng của mọi retrieval stack hiện đại. ModernBERT (tháng 12/2024) đã đẩy kiến trúc này lên context 8K với Flash Attention + RoPE + GeGLU.

## The Concept

![Masked language modeling: pick tokens, mask them, predict originals](../assets/bert-mlm.svg)

### Tín hiệu huấn luyện (training signal)

Lấy một câu: `the quick brown fox jumps over the lazy dog`.

Che (mask) ngẫu nhiên 15% số token:

```
input:  the [MASK] brown fox jumps [MASK] the lazy dog
target: the  quick brown fox jumps  over  the lazy dog
```

Train model để dự đoán các token gốc tại các vị trí bị mask. Vì encoder là bidirectional, việc dự đoán `[MASK]` ở vị trí 1 có thể dùng `brown fox jumps` ở các vị trí 2 trở đi. Đó chính là điều mà GPT không thể làm được.

### Quy tắc mask của BERT

Trong số 15% token được chọn để dự đoán:

- 80% được thay bằng `[MASK]`.
- 10% được thay bằng một token ngẫu nhiên.
- 10% được giữ nguyên.

Tại sao không luôn luôn dùng `[MASK]`? Vì `[MASK]` không bao giờ xuất hiện lúc inference. Nếu train model để nó luôn kỳ vọng `[MASK]` tại 100% vị trí bị mask thì sẽ tạo ra một sự lệch phân phối (distribution shift) giữa pretraining và fine-tuning. Việc dùng 10% ngẫu nhiên + 10% giữ nguyên giúp model "trung thực" hơn.

### Next Sentence Prediction (NSP) và lý do nó bị loại bỏ

BERT gốc còn train thêm task NSP: cho hai câu A và B, dự đoán xem B có phải câu tiếp theo của A hay không. RoBERTa (2019) đã làm ablation study và cho thấy NSP gây hại chứ không giúp ích. Các encoder hiện đại bỏ hẳn task này.

### Điều gì thay đổi vào năm 2026: ModernBERT

Bài báo ModernBERT năm 2024 đã xây dựng lại block với các thành phần primitives của năm 2026:

| Component | Original BERT (2018) | ModernBERT (2024) |
|-----------|----------------------|-------------------|
| Positional | Learned absolute | RoPE |
| Activation | GELU | GeGLU |
| Normalization | LayerNorm | Pre-norm RMSNorm |
| Attention | Full dense | Alternating local (128) + global |
| Context length | 512 | 8192 |
| Tokenizer | WordPiece | BPE |

Và khác với stack năm 2018, nó native với Flash Attention. Inference nhanh hơn 2 đến 3 lần ở sequence length 8K so với DeBERTa-v3, đồng thời có điểm GLUE tốt hơn.

### Các use case vẫn chọn encoder vào năm 2026

| Task | Vì sao encoder thắng decoder |
|------|---------------------------|
| Retrieval / semantic search embeddings | Ngữ cảnh bidirectional cho chất lượng embedding tốt hơn trên mỗi token |
| Classification (sentiment, intent, toxicity) | Chỉ cần một forward pass; không có overhead sinh (generation) |
| NER / token labeling | Output theo từng vị trí, bidirectional một cách tự nhiên |
| Zero-shot entailment (NLI) | Classifier head đặt trên encoder |
| Reranker cho RAG | Cross-encoder scoring, nhanh hơn 10 lần so với LLM rerankers |

```figure
transformer-residual
```

## Build It

### Step 1: logic masking

Xem `code/main.py`. Hàm `create_mlm_batch` nhận vào một danh sách token ID, một vocab size, và một xác suất mask. Trả về input ID (đã áp dụng mask) và labels (chỉ có giá trị tại các vị trí bị mask, còn lại là -100, theo quy ước ignore index của PyTorch).

```python
def create_mlm_batch(tokens, vocab_size, mask_prob=0.15, rng=None):
    input_ids = list(tokens)
    labels = [-100] * len(tokens)
    for i, t in enumerate(tokens):
        if rng.random() < mask_prob:
            labels[i] = t
            r = rng.random()
            if r < 0.8:
                input_ids[i] = MASK_ID
            elif r < 0.9:
                input_ids[i] = rng.randrange(vocab_size)
            # else: keep original
    return input_ids, labels
```

### Step 2: chạy dự đoán MLM trên một corpus nhỏ

Train một encoder 2 lớp cùng MLM head trên một vocabulary 20 từ, 200 câu. Không có gradient, đây chỉ là các phép kiểm tra hợp lý (sanity check) bằng forward-pass. Muốn train đầy đủ cần dùng PyTorch.

### Step 3: so sánh các loại mask

Cho thấy quy tắc ba nhánh (three-way rule) giúp model vẫn dùng được ngay cả khi không có `[MASK]`. Dự đoán trên một câu không bị mask và một câu bị mask. Cả hai trường hợp đều nên cho ra phân phối token hợp lý, vì model đã thấy cả hai kiểu pattern này trong lúc train.

### Step 4: fine-tune head

Thay MLM head bằng một classification head trên một bộ dữ liệu sentiment nhỏ (toy dataset). Chỉ head được train; encoder bị đóng băng (frozen). Đây là pattern mà mọi ứng dụng BERT đều tuân theo.

## Use It

```python
from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
model = AutoModel.from_pretrained("answerdotai/ModernBERT-base")

text = "Attention is all you need."
inputs = tok(text, return_tensors="pt")
out = model(**inputs).last_hidden_state   # (1, N, 768)
```

**Các embedding model chính là BERT đã được fine-tune.** Các model `sentence-transformers` như `all-MiniLM-L6-v2` là các BERT được train bằng contrastive loss. Encoder vẫn như cũ. Chỉ có loss là thay đổi.

**Cross-encoder rerankers cũng là BERT đã được fine-tune.** Đây là bài toán phân loại theo cặp (pair-classification) trên `[CLS] query [SEP] doc [SEP]`. Chính bidirectional attention giữa query và doc mới là thứ mang lại ưu thế về chất lượng cho cross-encoder so với biencoder.

**Khi nào không nên chọn BERT vào năm 2026.** Bất cứ khi nào cần sinh nội dung (generative). Encoder không có cách nào hợp lý để sinh token theo kiểu autoregressive. Ngoài ra: với những trường hợp dưới 1B tham số, một decoder nhỏ có thể đạt chất lượng tương đương mà lại linh hoạt hơn (Phi-3-Mini, Qwen2-1.5B).

## Ship It

Xem `outputs/skill-bert-finetuner.md`. Skill này định phạm vi (scope) cho một lần fine-tune BERT (lựa chọn backbone, đặc tả head, dữ liệu, đánh giá, điều kiện dừng) cho một task classification hoặc extraction mới.

## Exercises

1. **Easy.** Chạy `code/main.py` và in ra phân phối mask trên 10.000 token. Xác nhận rằng khoảng 15% token được chọn, và trong số đó khoảng 80% trở thành `[MASK]`.
2. **Medium.** Cài đặt whole-word masking: nếu một từ được tokenize thành nhiều subword, thì mask toàn bộ các subword đó cùng lúc hoặc không mask gì cả. Đo xem cách này có cải thiện độ chính xác MLM trên một corpus 500 câu hay không.
3. **Hard.** Train một BERT nhỏ (2 lớp, d=64) trên 10.000 câu từ một public dataset. Fine-tune token `[CLS]` cho sentiment SST-2. So sánh với một baseline decoder-only có cùng số tham số, xem bên nào thắng?

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| MLM | "Masked language modeling" | Tín hiệu huấn luyện: thay ngẫu nhiên 15% token bằng `[MASK]`, rồi dự đoán token gốc. |
| Bidirectional | "Looks both ways" | Attention của encoder không có causal mask, mọi vị trí đều thấy được mọi vị trí khác. |
| `[CLS]` | "The pooler token" | Một token đặc biệt được thêm vào đầu mỗi sequence; embedding cuối cùng của nó được dùng làm biểu diễn (representation) ở cấp độ câu. |
| `[SEP]` | "Segment separator" | Ngăn cách các sequence được ghép cặp (ví dụ: query/doc, câu A/câu B). |
| NSP | "Next sentence prediction" | Task pretraining thứ hai của BERT; được RoBERTa chứng minh là vô dụng, bị loại bỏ sau năm 2019. |
| Fine-tuning | "Adapt to a task" | Giữ encoder gần như đóng băng (frozen); chỉ train một head nhỏ ở trên cho downstream task. |
| Cross-encoder | "A reranker" | Một BERT nhận cả query và doc làm input, rồi xuất ra một điểm số relevance. |
| ModernBERT | "2024 refresh" | Encoder được xây dựng lại với RoPE, RMSNorm, GeGLU, attention xen kẽ local/global, context 8K. |

## Further Reading

- [Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) - bài báo gốc.
- [Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692) - cách train BERT đúng cách; loại bỏ NSP.
- [Clark et al. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://arxiv.org/abs/2003.10555) - replaced-token detection vượt trội hơn MLM khi cùng compute.
- [Warner et al. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder](https://arxiv.org/abs/2412.13663) - bài báo ModernBERT.
- [HuggingFace `modeling_bert.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/bert/modeling_bert.py) - tài liệu tham chiếu encoder chuẩn (canonical).
