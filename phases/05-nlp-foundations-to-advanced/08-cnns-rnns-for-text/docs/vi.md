# CNNs và RNNs cho Text

> Convolution học n-gram. Recurrence ghi nhớ. Cả hai đều bị attention vượt qua. Cả hai vẫn còn giá trị trên phần cứng bị giới hạn.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 3 · 11 (PyTorch Intro), Phase 5 · 03 (Word Embeddings), Phase 4 · 02 (Convolutions from Scratch)
**Thời gian:** ~75 phút

## Vấn Đề

TF-IDF và Word2Vec tạo ra các vector phẳng bỏ qua thứ tự từ. Một classifier xây dựng trên đó không thể phân biệt `dog bites man` với `man bites dog`. Thứ tự từ đôi khi mang thông tin quan trọng.

Hai họ kiến trúc đã lấp đầy khoảng trống đó trước khi transformer xuất hiện.

**Convolutional net cho text (TextCNN).** Áp dụng convolution 1D lên chuỗi các word embedding. Một filter có độ rộng 3 chính là một bộ phát hiện trigram có thể học được: nó bao phủ ba từ và xuất ra một điểm số. Xếp chồng nhiều độ rộng khác nhau (2, 3, 4, 5) để phát hiện các pattern ở nhiều quy mô. Max-pool để thu về một biểu diễn có kích thước cố định. Phẳng, song song, nhanh.

**Recurrent net (RNN, LSTM, GRU).** Xử lý từng token một, duy trì một hidden state mang thông tin đi tiếp. Tuần tự, có khả năng ghi nhớ, linh hoạt về độ dài đầu vào. Thống trị việc mô hình hóa chuỗi từ 2014 đến 2017, sau đó attention xuất hiện.

Bài học này xây dựng cả hai, rồi chỉ ra điểm thất bại đã thúc đẩy sự ra đời của attention.

## Khái Niệm

**TextCNN** (Kim, 2014). Các token được embed. Một convolution 1D độ rộng `k` trượt một filter qua các `k`-gram liên tiếp của embedding, tạo ra một feature map. Global max-pooling trên feature map đó chọn ra giá trị kích hoạt mạnh nhất. Nối (concatenate) các đầu ra max-pooled từ nhiều độ rộng filter khác nhau. Đưa vào một classifier head.

Tại sao nó hoạt động. Một filter chính là một n-gram có thể học được. Max-pooling bất biến với vị trí, nên cụm "not good" kích hoạt cùng một feature dù nó xuất hiện ở đầu hay giữa một review. Ba độ rộng filter với 100 filter mỗi loại cho bạn 300 bộ phát hiện n-gram đã học. Việc huấn luyện diễn ra song song; không có phụ thuộc tuần tự.

**RNN.** Tại mỗi bước thời gian `t`, hidden state `h_t = f(W * x_t + U * h_{t-1} + b)`. Chia sẻ `W`, `U`, `b` xuyên suốt thời gian. Hidden state tại thời điểm `T` là một bản tóm tắt của toàn bộ tiền tố (prefix). Với bài toán phân loại, pool qua `h_1 ... h_T` (max, mean, hoặc last).

RNN thuần gặp vấn đề vanishing gradient. **LSTM** thêm vào các gate quyết định cái gì cần quên, cái gì cần lưu trữ, và cái gì cần xuất ra, giúp ổn định gradient qua các chuỗi dài. **GRU** đơn giản hóa LSTM xuống còn hai gate; hiệu năng tương đương với ít tham số hơn.

**Bidirectional RNN** chạy một RNN theo chiều xuôi và một RNN theo chiều ngược, rồi nối các hidden state lại với nhau. Biểu diễn của mỗi token nhìn thấy cả ngữ cảnh bên trái lẫn bên phải. Cần thiết cho các tác vụ tagging.

```figure
rnn-unroll
```

## Xây Dựng

### Bước 1: TextCNN trong PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, n_classes, filter_widths=(2, 3, 4), n_filters=64, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, n_filters, kernel_size=k)
            for k in filter_widths
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(filter_widths), n_classes)

    def forward(self, token_ids):
        x = self.embed(token_ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(x))
            p = F.max_pool1d(c, c.size(2)).squeeze(2)
            pooled.append(p)
        h = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(h))
```

`transpose(1, 2)` định hình lại `[batch, seq_len, embed_dim]` thành `[batch, embed_dim, seq_len]` vì `nn.Conv1d` xem trục ở giữa là channel. Đầu ra sau pooling có kích thước cố định bất kể độ dài đầu vào.

### Bước 2: LSTM classifier

```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_classes, bidirectional=True, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        factor = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * factor, n_classes)

    def forward(self, token_ids):
        x = self.embed(token_ids)
        out, _ = self.lstm(x)
        pooled = out.max(dim=1).values
        return self.fc(self.dropout(pooled))
```

Max-pool qua toàn bộ chuỗi, không phải pool trên last-state. Đối với bài toán phân loại, max-pooling thường tốt hơn việc lấy hidden state cuối cùng, vì thông tin ở cuối một chuỗi dài có xu hướng lấn át last state.

### Bước 3: minh họa vanishing gradient (trực giác)

Một RNN thuần không có gating không thể học được các phụ thuộc tầm xa (long-range dependency). Xét một bài toán mẫu: dự đoán xem token `A` có xuất hiện ở bất kỳ đâu trong chuỗi hay không. Nếu `A` ở vị trí 1 và chuỗi dài 100 token, gradient từ loss phải chảy ngược qua 99 phép nhân của recurrent weight. Nếu weight nhỏ hơn 1, gradient sẽ tiêu biến (vanish). Nếu lớn hơn 1, nó sẽ bùng nổ (explode).

```python
def vanishing_gradient_sim(seq_len, recurrent_weight=0.9):
    import math
    return math.pow(recurrent_weight, seq_len)


# At weight=0.9 over 100 steps:
#   0.9 ^ 100 ≈ 2.7e-5
# The gradient from step 100 to step 1 is effectively zero.
```

LSTM khắc phục điều này bằng một **cell state** chạy xuyên suốt mạng với chỉ các tương tác cộng (forget gate scale nó theo kiểu nhân, nhưng gradient vẫn chảy dọc theo "highway"). GRU làm điều tương tự với ít tham số hơn. Cả hai đều cho phép huấn luyện ổn định qua các chuỗi 100+ bước.

### Bước 4: tại sao vẫn chưa đủ

Ba vấn đề vẫn tồn tại ngay cả với LSTM.

1. **Nút thắt tuần tự (sequential bottleneck).** Huấn luyện một RNN trên chuỗi dài 1000 đòi hỏi 1000 bước forward/backward tuần tự. Không thể song song hóa theo trục thời gian.
2. **Vector ngữ cảnh kích thước cố định trong setup encoder-decoder.** Decoder chỉ nhìn thấy hidden state cuối cùng của encoder, vốn đã được nén lại từ toàn bộ đầu vào. Đầu vào dài sẽ mất chi tiết. Bài học 09 sẽ đề cập trực tiếp đến vấn đề này.
3. **Trần độ chính xác với phụ thuộc xa (distant-dependency accuracy ceiling).** LSTM vượt trội hơn RNN thuần nhưng vẫn gặp khó khăn trong việc truyền tải thông tin cụ thể qua 200+ bước.

Attention giải quyết được cả ba vấn đề. Transformer loại bỏ hoàn toàn recurrence. Bài học 10 là bước ngoặt.

## Ứng Dụng

`nn.LSTM`, `nn.GRU`, và `nn.Conv1d` của PyTorch đã sẵn sàng cho production. Code huấn luyện là chuẩn thông thường.

Hugging Face cung cấp các embedding đã pretrain mà bạn có thể gắn vào làm input layer:

```python
from transformers import AutoModel

encoder = AutoModel.from_pretrained("bert-base-uncased")
for param in encoder.parameters():
    param.requires_grad = False


class BertCNN(nn.Module):
    def __init__(self, n_classes, filter_widths=(2, 3, 4), n_filters=64):
        super().__init__()
        self.encoder = encoder
        self.convs = nn.ModuleList([nn.Conv1d(768, n_filters, kernel_size=k) for k in filter_widths])
        self.fc = nn.Linear(n_filters * len(filter_widths), n_classes)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = out.transpose(1, 2)
        pooled = [F.max_pool1d(F.relu(conv(x)), kernel_size=conv(x).size(2)).squeeze(2) for conv in self.convs]
        return self.fc(torch.cat(pooled, dim=1))
```

Danh sách kiểm tra khi-nào-nên-dùng (use-when-it-fits-the-constraint).

- **Suy luận trên edge / on-device.** TextCNN với GloVe embedding nhỏ hơn 10-100 lần so với một transformer. Nếu mục tiêu triển khai của bạn là điện thoại, đây là lựa chọn.
- **Phân loại streaming / online.** RNN xử lý từng token một; transformer cần toàn bộ chuỗi. Với văn bản đến theo thời gian thực, LSTM vẫn thắng thế.
- **Mô hình nhỏ cho baseline.** Lặp nhanh trên một tác vụ mới. Huấn luyện một TextCNN trong 5 phút trên CPU.
- **Gán nhãn chuỗi (sequence labeling) với dữ liệu hạn chế.** BiLSTM-CRF (bài học 06) vẫn là một kiến trúc NER cấp production cho 1k-10k câu đã gán nhãn.

Mọi trường hợp khác nên chuyển sang transformer.

## Triển Khai

Lưu thành `outputs/prompt-text-encoder-picker.md`:

```markdown
---
name: text-encoder-picker
description: Pick a text encoder architecture for a given constraint set.
phase: 5
lesson: 08
---

Given constraints (task, data volume, latency budget, deploy target, compute budget), output:

1. Encoder architecture: TextCNN, BiLSTM, BiLSTM-CRF, transformer fine-tune, or "use a pretrained transformer as a frozen encoder + small head".
2. Embedding input: random init, GloVe / fastText frozen, or contextualized transformer embeddings.
3. Training recipe in 5 lines: optimizer, learning rate, batch size, epochs, regularization.
4. One monitoring signal. For RNN/CNN models: attention mechanism absence means they miss long-range deps; check per-length accuracy. For transformers: fine-tuning collapse if LR too high; check train loss.

Refuse to recommend fine-tuning a transformer when data is under ~500 labeled examples without showing that a TextCNN / BiLSTM baseline has plateaued. Flag edge deployment as needing architecture-before-everything.
```

## Bài Tập

1. **Dễ.** Huấn luyện một TextCNN trên một bộ dữ liệu mẫu 3 lớp (bạn tự tạo dữ liệu). Kiểm chứng rằng các độ rộng filter (2, 3, 4) cho F1 trung bình tốt hơn so với một độ rộng đơn (3).
2. **Trung bình.** Cài đặt max-pool, mean-pool, và last-state pooling cho LSTM classifier. So sánh trên một bộ dữ liệu nhỏ; ghi lại loại pooling nào thắng và đưa ra giả thuyết vì sao.
3. **Khó.** Xây dựng một bộ gán nhãn NER dạng BiLSTM-CRF (kết hợp bài học 06 với bài này). Huấn luyện trên CoNLL-2003. So sánh với baseline chỉ dùng CRF từ bài học 06 và với một BERT fine-tune. Báo cáo thời gian huấn luyện, bộ nhớ, và F1.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| TextCNN | CNN cho text | Chồng các convolution 1D lên word embedding kèm global max-pool. Kim (2014). |
| RNN | Recurrent net | Hidden state được cập nhật tại mỗi bước thời gian: `h_t = f(W x_t + U h_{t-1})`. |
| LSTM | RNN có gating | Thêm các gate input / forget / output cùng một cell state. Huấn luyện ổn định qua các chuỗi dài. |
| GRU | LSTM đơn giản hơn | Hai gate thay vì ba. Độ chính xác tương đương, ít tham số hơn. |
| Bidirectional | Cả hai chiều | RNN xuôi + ngược được nối lại. Mỗi token nhìn thấy cả hai phía của ngữ cảnh của nó. |
| Vanishing gradient | Tín hiệu huấn luyện biến mất | Việc nhân lặp đi lặp lại với các weight <1 trong RNN thuần khiến gradient ở các bước đầu gần như bằng không. |

## Đọc Thêm

- [Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification](https://arxiv.org/abs/1408.5882) , bài báo gốc về TextCNN. Tám trang. Dễ đọc.
- [Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf) , bài báo gốc về LSTM. Bất ngờ là rất sáng rõ.
- [Olah, C. (2015). Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) , những sơ đồ đã giúp LSTM trở nên dễ tiếp cận với tất cả mọi người.
