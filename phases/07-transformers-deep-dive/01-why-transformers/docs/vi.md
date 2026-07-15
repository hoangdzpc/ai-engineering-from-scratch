# Tại Sao Cần Transformers - Những Vấn Đề Của RNNs

> RNNs xử lý từng token một. Transformers xử lý tất cả token cùng lúc. Chỉ riêng canh bạc kiến trúc đó đã thay đổi mọi đường cong scaling trong deep learning kể từ sau 2017.

**Loại:** Learn
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 3 (Deep Learning Core), Phase 5 · 09 (Sequence-to-Sequence), Phase 5 · 10 (Attention Mechanism)
**Thời gian:** ~45 phút

## Vấn Đề

Trước năm 2017, mọi mô hình sequence state-of-the-art trên thế giới, từ ngôn ngữ, dịch thuật, đến speech, đều là recurrent neural network. LSTMs và GRUs thống trị các benchmark dịch thuật tương đương ImageNet suốt nửa thập kỷ. Đó là công cụ duy nhất mà ai cũng có trong tay.

Chúng có ba điểm yếu chí mạng. Tính toán tuần tự (sequential computation) có nghĩa là bạn không thể song song hóa dọc theo trục thời gian: token `t+1` cần hidden state từ token `t`. Một sequence 1.024 token đồng nghĩa với 1.024 bước tuần tự trên một GPU có khả năng thực hiện 1.000.000 phép tính dấu phẩy động mỗi chu kỳ. Thời gian huấn luyện thực tế (wall-clock time) tăng tuyến tính theo độ dài sequence, trên phần cứng vốn được thiết kế cho song song hóa.

Vanishing gradients có nghĩa là thông tin từ 50 token trước đó đã bị nén qua 50 phép non-linearity. Gated recurrent units (LSTM, GRU) làm dịu bớt sự nén ép này nhưng chưa bao giờ loại bỏ hoàn toàn. Các phụ thuộc tầm xa (long-range dependencies), kiểu như "cuốn sách tôi đọc mùa hè năm ngoái trên chuyến bay đến Kyoto là...", thường xuyên thất bại.

Fixed-width hidden state có nghĩa là encoder phải nén toàn bộ source sequence vào một vector duy nhất trước khi decoder kịp nhìn thấy bất cứ điều gì. Không quan trọng source dài 5 token hay 500 token, nút thắt cổ chai (bottleneck) vẫn có cùng một hình dạng.

Bài báo năm 2017 "Attention Is All You Need" đề xuất một ý tưởng táo bạo: loại bỏ hoàn toàn recurrence. Để mỗi vị trí có thể attend đến mọi vị trí khác cùng lúc. Huấn luyện bằng một phép nhân ma trận lớn duy nhất thay vì 1.024 phép tính tuần tự.

Kết quả là đến năm 2026, kiến trúc này thống trị mọi modality. Ngôn ngữ (GPT-5, Claude 4, Llama 4), thị giác (ViT, DINOv2, SAM 3), âm thanh (Whisper), sinh học (AlphaFold 3), robotics (RT-2). Cùng một block, chỉ khác đầu vào.

## Khái Niệm

![RNN sequential compute vs Transformer parallel attention](../assets/rnn-vs-transformer.svg)

**Recurrence như một bottleneck.** Một RNN tính toán `h_t = f(h_{t-1}, x_t)`. Mỗi bước phụ thuộc vào bước trước đó. Bạn không thể tính `h_5` trước khi có `h_4`. Trên các GPU hiện đại với hơn 10.000 lõi song song, điều này lãng phí đến 99% năng lực silicon khi xử lý một sequence dài.

**Attention như một phép broadcast.** Self-attention tính `output_i = sum_j(a_ij * v_j)` cho mọi cặp `(i, j)` cùng một lúc. Toàn bộ ma trận attention N×N được điền đầy trong một phép matmul theo batch duy nhất. Không bước nào phụ thuộc vào bước khác. GPU rất thích điều này.

**Mức tăng tốc không phải là một hằng số.** Đó là sự khác biệt giữa serial depth `O(N)` và serial depth `O(1)`. Trong thực tế, transformers huấn luyện nhanh hơn 5 đến 10 lần mỗi epoch trên cùng một phần cứng ở N=512, và khoảng cách này càng nới rộng khi độ dài sequence tăng, cho đến khi bạn chạm phải bức tường bộ nhớ `O(N²)` của attention (vấn đề mà Flash Attention sau này đã giải quyết, xem Lesson 12).

**Cái giá của transformers.** Bộ nhớ attention scale theo `O(N²)`. Với context 2K thì ổn. Nhưng với context 128K, bạn cần đến sliding windows, RoPE extrapolation, Flash Attention tiling, hoặc các biến thể linear attention. Recurrence có độ phức tạp `O(N)` cả về thời gian lẫn bộ nhớ; transformers đánh đổi thời gian lấy bộ nhớ, rồi lấy lại thời gian nhờ tính song song hóa.

**Sự thay đổi về inductive bias.** RNNs giả định tính cục bộ (locality) và tính gần đây (recency). Transformers không giả định gì cả, mọi cặp đều là ứng viên cho attention. Đó là lý do tại sao transformers cần nhiều dữ liệu hơn để huấn luyện tốt, nhưng lại scale xa hơn khi đã có đủ dữ liệu. Chinchilla (2022) đã chính thức hóa điều này: với đủ số lượng token, một transformer luôn thắng một RNN có cùng số lượng tham số.

## Xây Dựng

Không có neural network nào ở đây, chúng ta sẽ mô phỏng bằng số học cái bottleneck cốt lõi để bạn cảm nhận được khoảng cách ngay trên laptop của mình.

### Bước 1: đo serial depth

Xem `code/main.py`. Chúng ta xây dựng hai hàm. Một hàm mã hóa sequence như một chuỗi các phép cộng (tuần tự, giống RNN). Một hàm mã hóa nó như một phép reduction song song (broadcast, giống attention). Cùng một phép toán, nhưng đồ thị phụ thuộc (dependency graph) khác nhau.

```python
def rnn_style(xs):
    h = 0.0
    for x in xs:
        h = 0.9 * h + x   # can't parallelize: h depends on previous h
    return h

def attention_style(xs):
    return sum(xs) / len(xs)  # every x is independent
```

Chúng ta đo thời gian của cả hai trên các sequence dài đến 100.000 phần tử. Phiên bản RNN có độ phức tạp O(N) và chạy trên một pipeline CPU đơn lẻ. Ngay cả trong Python thuần, phép reduction kiểu attention vẫn vượt trội hơn khi độ dài ≥ 1.000, bởi vì `sum()` của Python được implement bằng C và lặp mà không chịu overhead của interpreter ở mỗi bước.

### Bước 2: đếm số phép tính lý thuyết

Cả hai thuật toán đều thực hiện N phép cộng. Sự khác biệt nằm ở *dependency depth*: có bao nhiêu phép tính phải xảy ra tuần tự trước khi phép tiếp theo có thể bắt đầu. RNN depth = N. Attention depth = log(N) với tree reduction, hoặc bằng 1 với parallel scan. Depth, chứ không phải số lượng phép tính, mới là yếu tố quyết định thời gian GPU.

### Bước 3: đo scaling thực nghiệm trên các sequence dài

Chúng ta in ra một bảng thời gian giúp thấy rõ khoảng cách O(N). Trên một laptop Mac đời 2026, các sequence dưới 1.000 phần tử quá nhanh để đo được. Các sequence 100.000 phần tử cho thấy một đường quét tuyến tính rõ ràng. Scale điều đó lên một transformer 16.384 token so với một LSTM tương đương 12 lớp, và bạn sẽ hiểu tại sao thời gian huấn luyện thực tế từng là rào cản vào năm 2016.

## Sử Dụng

Khi nào vẫn nên chọn RNN vào năm 2026:

| Tình huống | Lựa chọn |
|-----------|------|
| Streaming inference, xử lý từng token một, bộ nhớ hằng số | RNN hoặc state-space model (Mamba, RWKV) |
| Sequence rất dài (>1M token) nơi bộ nhớ attention bùng nổ | Linear attention, Mamba 2, Hyena |
| Thiết bị edge không có bộ tăng tốc matmul | Depthwise-separable RNN vẫn thắng về FLOPs/watt |
| Bất cứ trường hợp nào khác (huấn luyện, batched inference, context lên đến 128K) | Transformer |

State-space model (SSM) như Mamba về cơ bản là RNN với tham số hóa có cấu trúc, mang lại điều tốt nhất của cả hai thế giới: bộ nhớ scan `O(N)`, huấn luyện song song thông qua selective scan. Chúng đạt được 90% chất lượng của transformer nhưng scale tốt hơn với long-context. Vào năm 2026, hầu hết các phòng lab hàng đầu đều huấn luyện các mô hình lai SSM+transformer (ví dụ Jamba, Samba), recurrence chưa hề chết, nó chỉ trở thành một thành phần.

## Triển Khai

Xem `outputs/skill-architecture-picker.md`. Skill này chọn kiến trúc cho một bài toán sequence mới, dựa trên độ dài, throughput, và ràng buộc ngân sách huấn luyện. Nó phải luôn từ chối đề xuất một RNN thuần túy cho các lượt huấn luyện trên 1 tỷ token mà không nêu rõ sự đánh đổi.

## Bài Tập

1. **Dễ.** Lấy `rnn_style` từ `code/main.py` và thay scalar hidden state bằng một vector hidden state độ dài 64. Đo lại. Overhead tuần tự tăng bao nhiêu theo số chiều của hidden state?
2. **Trung bình.** Cài đặt một parallel prefix-sum (Hillis-Steele scan) bằng Python thuần. Kiểm chứng rằng nó cho ra cùng kết quả số học như một serial scan trên độ dài 1024. Đếm depth.
3. **Khó.** Port phép reduction kiểu attention sang PyTorch chạy trên GPU. Đo thời gian của cả hai khi bạn quét độ dài sequence từ 64 đến 65.536. Vẽ biểu đồ và giải thích hình dạng của đường cong.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Recurrence | "RNNs xử lý tuần tự" | Phép tính mà bước `t` phụ thuộc vào bước `t-1`, buộc phải thực thi tuần tự dọc theo trục thời gian. |
| Serial depth | "Đồ thị sâu đến mức nào" | Chuỗi phép tính phụ thuộc dài nhất; giới hạn wall-clock time ngay cả trên phần cứng vô hạn. |
| Attention | "Để các token nhìn nhau" | Tổng có trọng số `sum_j a_ij v_j`, trong đó `a_ij` đến từ điểm số tương đồng (similarity score) giữa vị trí i và j. |
| Context window | "Mô hình nhìn thấy được bao nhiêu" | Số lượng vị trí mà một attention layer có thể nhận làm đầu vào; chi phí bộ nhớ bậc hai (quadratic) scale theo đây. |
| Inductive bias | "Những giả định được đúc kết sẵn vào kiến trúc" | Giả định tiên nghiệm về hình dạng của dữ liệu; CNNs giả định tính bất biến theo phép tịnh tiến (translation invariance), RNNs giả định tính gần đây (recency). |
| State-space model | "RNN có nền tảng đại số phía sau" | Recurrence được tham số hóa để huấn luyện song song thông qua các ma trận state-space có cấu trúc. |
| Quadratic bottleneck | "Tại sao context lại tốn kém đến vậy" | Bộ nhớ attention = `O(N²)` theo độ dài sequence; Flash Attention che giấu các hằng số, chứ không che giấu bản chất scaling. |

## Đọc Thêm

- [Vaswani et al. (2017). Attention Is All You Need](https://arxiv.org/abs/1706.03762) - bài báo đã khai tử recurrence trong NLP chủ đạo.
- [Bahdanau, Cho, Bengio (2014). Neural MT by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) - nơi attention ra đời, gắn thêm vào một RNN.
- [Hochreiter, Schmidhuber (1997). Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf) - bài báo LSTM nguyên gốc, để ghi nhận công lao.
- [Gu, Dao (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) - câu trả lời recurrent hiện đại đối với transformers.
