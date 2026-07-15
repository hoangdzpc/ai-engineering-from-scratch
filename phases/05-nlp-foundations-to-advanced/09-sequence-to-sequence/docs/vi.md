# Sequence-to-Sequence Models

> Hai RNN giả vờ làm phiên dịch viên. Cái nút thắt cổ chai mà chúng gặp phải chính là lý do attention ra đời.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 5 · 08 (CNNs + RNNs for Text), Phase 3 · 11 (PyTorch Intro)
**Time:** ~75 minutes

## The Problem

Classification ánh xạ một sequence có độ dài biến đổi thành một nhãn duy nhất. Translation thì ánh xạ một sequence có độ dài biến đổi thành một sequence khác cũng có độ dài biến đổi. Input và output sống trong các vocabulary khác nhau, có thể là các ngôn ngữ khác nhau, và không có gì đảm bảo độ dài của chúng bằng nhau.

Kiến trúc seq2seq (Sutskever, Vinyals, Le, 2014) đã giải quyết bài toán này bằng một công thức cố tình đơn giản. Hai RNN. Một cái đọc câu nguồn (source sentence) và tạo ra một context vector có kích thước cố định. Cái còn lại đọc vector đó và sinh ra câu đích (target sentence) từng token một. Vẫn là đoạn code bạn viết ở bài 08, chỉ là được ghép lại theo cách khác.

Chủ đề này đáng để học kỹ vì hai lý do. Thứ nhất, nút thắt context-vector là thất bại có giá trị sư phạm nhất trong NLP. Nó chính là động lực cho mọi thứ mà attention và transformer làm tốt. Thứ hai, công thức huấn luyện (teacher forcing, scheduled sampling, beam search khi inference) vẫn áp dụng cho mọi hệ thống generation hiện đại, kể cả LLM.

## The Concept

**Encoder.** Một RNN đọc câu nguồn. Hidden state cuối cùng của nó là **context vector**, một bản tóm tắt có kích thước cố định của toàn bộ input. Về lý thuyết thì không mất gì ngoài việc nén nguồn lại.

**Decoder.** Một RNN khác được khởi tạo từ context vector. Ở mỗi bước, nó nhận token đã được sinh ra trước đó làm input và tạo ra một phân phối xác suất trên toàn bộ target vocabulary. Sample hoặc lấy argmax để chọn token tiếp theo. Đưa token đó trở lại làm input. Lặp lại cho đến khi sinh ra token `<EOS>` hoặc đạt độ dài tối đa.

**Training:** Cross-entropy loss ở mỗi bước decoder, cộng dồn qua toàn bộ sequence. Backprop through time chuẩn, chạy qua cả hai mạng.

**Teacher forcing.** Trong khi huấn luyện, input của decoder ở bước `t` là token *ground-truth* ở vị trí `t-1`, chứ không phải dự đoán trước đó của chính decoder. Cách này giúp việc huấn luyện ổn định hơn; nếu không có nó, những sai lầm ban đầu sẽ dồn lại và mô hình không bao giờ học được. Khi inference, bạn buộc phải dùng dự đoán của chính mô hình, nên luôn tồn tại một khoảng cách phân phối giữa train và inference. Khoảng cách đó gọi là **exposure bias**.

**Nút thắt cổ chai (the bottleneck).** Mọi thứ mà encoder học được về nguồn đều phải bị nén lại vào đúng một context vector đó. Câu dài sẽ mất chi tiết. Từ hiếm sẽ bị nhòe đi. Việc đảo trật tự (chat noir so với black cat) phải được ghi nhớ, chứ không phải tính toán được.

Attention (bài 10) khắc phục điều này bằng cách cho phép decoder nhìn vào *toàn bộ* hidden state của encoder, chứ không chỉ cái cuối cùng. Đó chính là toàn bộ ý tưởng cốt lõi.

```figure
lstm-gates
```

## Build It

### Step 1: an encoder

```python
import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, src_vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(src_vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        e = self.embed(src)
        outputs, hidden = self.gru(e)
        return outputs, hidden
```

`outputs` có shape `[batch, seq_len, hidden_dim]`, tức một hidden state cho mỗi vị trí input. `hidden` có shape `[1, batch, hidden_dim]`, tức bước cuối cùng. Bài 08 nói "pool qua outputs để classification." Ở đây, ta giữ lại hidden state cuối cùng làm context vector, và bỏ qua các outputs theo từng bước.

### Step 2: a decoder

```python
class Decoder(nn.Module):
    def __init__(self, tgt_vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(tgt_vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, tgt_vocab_size)

    def forward(self, token, hidden):
        e = self.embed(token)
        out, hidden = self.gru(e, hidden)
        logits = self.fc(out)
        return logits, hidden
```

Decoder được gọi từng bước một. Input: một batch gồm các token đơn lẻ và hidden state hiện tại. Output: logits trên vocabulary cho token tiếp theo, cùng hidden state đã cập nhật.

### Step 3: training loop with teacher forcing

```python
def train_batch(encoder, decoder, src, tgt, bos_id, optimizer, teacher_forcing_ratio=0.9):
    optimizer.zero_grad()
    _, hidden = encoder(src)
    batch_size, tgt_len = tgt.shape
    input_token = torch.full((batch_size, 1), bos_id, dtype=torch.long)
    loss = 0.0
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    for t in range(tgt_len):
        logits, hidden = decoder(input_token, hidden)
        step_loss = loss_fn(logits.squeeze(1), tgt[:, t])
        loss += step_loss
        use_teacher = torch.rand(1).item() < teacher_forcing_ratio
        if use_teacher:
            input_token = tgt[:, t].unsqueeze(1)
        else:
            input_token = logits.argmax(dim=-1)

    loss.backward()
    optimizer.step()
    return loss.item() / tgt_len
```

Có hai "núm điều chỉnh" đáng để gọi tên. `ignore_index=0` bỏ qua loss trên các padding token. `teacher_forcing_ratio` là xác suất dùng token thật thay vì dự đoán của mô hình ở mỗi bước. Bắt đầu ở mức 1.0 (teacher forcing hoàn toàn) rồi giảm dần xuống khoảng 0.5 trong quá trình huấn luyện để thu hẹp khoảng cách exposure bias.

### Step 4: inference loop (greedy)

```python
@torch.no_grad()
def greedy_decode(encoder, decoder, src, bos_id, eos_id, max_len=50):
    _, hidden = encoder(src)
    batch_size = src.shape[0]
    input_token = torch.full((batch_size, 1), bos_id, dtype=torch.long)
    output_ids = []
    for _ in range(max_len):
        logits, hidden = decoder(input_token, hidden)
        next_token = logits.argmax(dim=-1)
        output_ids.append(next_token)
        input_token = next_token
        if (next_token == eos_id).all():
            break
    return torch.cat(output_ids, dim=1)
```

Greedy decoding chọn token có xác suất cao nhất ở mỗi bước. Nó có thể đi lạc hướng: một khi đã chọn một token, bạn không thể rút lại. **Beam search** giữ lại top-`k` các sequence chưa hoàn chỉnh, rồi chọn ra sequence hoàn chỉnh có điểm cao nhất ở cuối cùng. Beam width 3-5 là phổ biến.

### Step 5: the bottleneck, demonstrated

Huấn luyện mô hình trên một toy copy task: nguồn `[a, b, c, d, e]`, đích `[a, b, c, d, e]`. Tăng dần độ dài sequence. Quan sát độ chính xác.

```
seq_len=5   copy accuracy: 98%
seq_len=10  copy accuracy: 91%
seq_len=20  copy accuracy: 62%
seq_len=40  copy accuracy: 23%
```

Một hidden state GRU duy nhất không thể ghi nhớ không mất mát một input 40 token. Thông tin vẫn ở đó tại mỗi bước encoder, nhưng decoder chỉ nhìn thấy state cuối cùng. Attention khắc phục trực tiếp vấn đề này.

## Use It

PyTorch có `nn.Transformer` và các template seq2seq dựa trên `nn.LSTM`. Thư viện `transformers` của Hugging Face cung cấp các mô hình encoder-decoder đầy đủ (BART, T5, mBART, NLLB) đã được huấn luyện trên hàng tỷ token.

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tok = AutoTokenizer.from_pretrained("facebook/bart-base")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-base")

src = tok("Translate this to French: Hello, how are you?", return_tensors="pt")
out = model.generate(**src, max_new_tokens=50, num_beams=4)
print(tok.decode(out[0], skip_special_tokens=True))
```

Các encoder-decoder hiện đại đã bỏ RNN để chuyển sang transformer. Hình dạng tổng thể (encoder, decoder, sinh token lần lượt) giống hệt paper seq2seq năm 2014. Cơ chế bên trong mỗi khối thì khác.

### When to still reach for RNN-based seq2seq

Gần như không bao giờ, đối với các dự án mới. Một số ngoại lệ cụ thể:

- Streaming translation, nơi bạn tiêu thụ input từng token một với bộ nhớ giới hạn.
- On-device text generation, nơi chi phí bộ nhớ của transformer là quá lớn.
- Mục đích sư phạm. Hiểu rõ nút thắt cổ chai của encoder-decoder là con đường nhanh nhất để hiểu tại sao transformer chiến thắng.

### Exposure bias and its mitigations

- **Scheduled sampling.** Giảm dần tỷ lệ teacher forcing trong quá trình huấn luyện để mô hình học cách tự phục hồi từ chính sai lầm của nó.
- **Minimum risk training.** Huấn luyện trên điểm BLEU cấp câu thay vì cross-entropy cấp token. Gần hơn với thứ bạn thực sự muốn tối ưu.
- **Reinforcement learning fine-tuning.** Thưởng cho sequence generator dựa trên một metric. Được dùng trong RLHF của các LLM hiện đại.

Cả ba kỹ thuật này vẫn áp dụng được cho generation dựa trên transformer.

## Ship It

Lưu thành `outputs/prompt-seq2seq-design.md`:

```markdown
---
name: seq2seq-design
description: Design a sequence-to-sequence pipeline for a given task.
phase: 5
lesson: 09
---

Given a task (translation, summarization, paraphrase, question rewrite), output:

1. Architecture. Pretrained transformer encoder-decoder (BART, T5, mBART, NLLB) is the default. RNN-based seq2seq only for specific constraints.
2. Starting checkpoint. Name it (`facebook/bart-base`, `google/flan-t5-base`, `facebook/nllb-200-distilled-600M`). Match the checkpoint to task and language coverage.
3. Decoding strategy. Greedy for deterministic output, beam search (width 4-5) for quality, sampling with temperature for diversity. One sentence justification.
4. One failure mode to verify before shipping. Exposure bias manifests as generation drift on longer outputs; sample 20 outputs at the 90th-percentile length and eyeball.

Refuse to recommend training a seq2seq from scratch for under a million parallel examples. Flag any pipeline that uses greedy decoding for user-facing content as fragile (greedy repeats and loops).
```

## Exercises

1. **Easy.** Cài đặt toy copy task. Huấn luyện một GRU seq2seq trên các cặp input-output mà target bằng đúng source. Đo độ chính xác ở các độ dài 5, 10, 20. Tái hiện lại nút thắt cổ chai.
2. **Medium.** Thêm beam search decoding với beam width 3. Đo BLEU trên một tập corpus song song nhỏ, so sánh với greedy. Ghi lại nơi beam search thắng (thường ở các token cuối) và nơi nó không tạo ra khác biệt.
3. **Hard.** Fine-tune `facebook/bart-base` trên một tập dữ liệu paraphrase gồm 10 nghìn cặp câu. So sánh output beam-4 của mô hình đã fine-tune với mô hình gốc trên các input held-out. Báo cáo BLEU và chọn ra 10 ví dụ định tính (qualitative examples).

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|-----------------------|
| Encoder | Input RNN | Đọc nguồn. Tạo ra các hidden state theo từng bước và một context vector cuối cùng. |
| Decoder | Output RNN | Được khởi tạo từ context vector. Sinh ra các token đích từng cái một. |
| Context vector | The summary | Hidden state cuối cùng của encoder. Kích thước cố định. Chính là nút thắt mà attention giải quyết. |
| Teacher forcing | Use true tokens | Đưa vào token thật ở bước trước, tại thời điểm huấn luyện. Giúp việc học ổn định hơn. |
| Exposure bias | Train/test gap | Mô hình được huấn luyện trên token thật nên chưa từng luyện tập việc tự phục hồi từ sai lầm của chính nó. |
| Beam search | Better decoding | Giữ lại top-k các sequence chưa hoàn chỉnh ở mỗi bước, thay vì chọn theo kiểu greedy. |

## Further Reading

- [Sutskever, Vinyals, Le (2014). Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215), paper seq2seq gốc. Bốn trang.
- [Cho et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078), giới thiệu GRU và cách đặt vấn đề encoder-decoder.
- [Bahdanau, Cho, Bengio (2014). Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473), paper về attention. Nên đọc ngay sau bài học này.
- [PyTorch NLP from Scratch tutorial](https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html), code seq2seq + attention có thể tự xây dựng được.
