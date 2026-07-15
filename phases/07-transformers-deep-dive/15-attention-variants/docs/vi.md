# Attention Variants, Sliding Window, Sparse, Differential

> Full attention giống như một hình tròn. Mỗi token nhìn thấy mọi token khác, và bộ nhớ phải trả giá cho điều đó. Bốn biến thể sau đây bẻ cong hình dạng của hình tròn này để lấy lại khoảng một nửa chi phí.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 7 · 02 (Self-Attention), Phase 7 · 03 (Multi-Head), Phase 7 · 12 (KV Cache / Flash Attention)
**Thời gian:** ~60 phút

## Vấn Đề

Full attention tốn `O(N²)` bộ nhớ và `O(N²)` compute theo độ dài chuỗi. Với một Llama 3 70B có context 128K, con số này là 16 tỷ phần tử attention mỗi layer, nhân với 80 layer. Flash Attention (Bài 12) giấu đi phần bộ nhớ activation `O(N²)`, nhưng không thay đổi chi phí tính toán, mỗi token vẫn phải attend tới mọi token khác.

Ba nhóm biến thể thay đổi hẳn topology (cấu trúc hình học) của ma trận attention:

1. **Sliding window attention (SWA).** Mỗi token chỉ attend tới một cửa sổ (window) cố định gồm các token lân cận, thay vì toàn bộ phần prefix. Bộ nhớ và compute giảm xuống còn `O(N · W)`, với `W` là kích thước window. Gemma 2/3, các layer đầu của Mistral 7B, Phi-3-Long đều dùng cách này.
2. **Sparse / block attention.** Chỉ một số cặp `(i, j)` được chọn để tính điểm; phần còn lại bị ép về trọng số 0. Longformer, BigBird, OpenAI sparse transformer.
3. **Differential attention.** Tính hai bản đồ attention với các phép chiếu Q/K riêng biệt, rồi lấy bản đồ này trừ bản đồ kia. Cách này triệt tiêu hiện tượng "attention sink" (điểm hút attention), vốn khiến trọng số bị rò rỉ dồn vào vài token đầu tiên. Đây là ý tưởng của DIFF Transformer (Microsoft, 2024).

Các kỹ thuật này hoàn toàn có thể kết hợp với nhau. Một mô hình frontier năm 2026 thường trộn cả ba: phần lớn layer dùng SWA-1024, cứ mỗi 5 layer thì có 1 layer full attention toàn cục, và một số ít layer là differential head để "dọn dẹp" khả năng retrieval. Tỷ lệ 5:1 giữa SWA và global của Gemma 3 hiện là chuẩn mặc định trong sách giáo khoa.

## Khái Niệm

### Sliding Window Attention (SWA)

Mỗi query ở vị trí `i` chỉ attend tới các vị trí trong khoảng `[i - W, i]` (đối với causal SWA) hoặc `[i - W/2, i + W/2]` (đối với bidirectional). Các token nằm ngoài window sẽ nhận giá trị `-inf` trong ma trận điểm số (score matrix).

```
full causal:           sliding window (W=4):
positions 0-7          positions 0-7, W=4
    0 1 2 3 4 5 6 7        0 1 2 3 4 5 6 7
0 | x                0 |  x
1 | x x              1 |  x x
2 | x x x            2 |  x x x
3 | x x x x          3 |  x x x x
4 | x x x x x        4 |    x x x x
5 | x x x x x x      5 |      x x x x
6 | x x x x x x x    6 |        x x x x
7 | x x x x x x x x  7 |          x x x x
```

Với `N = 8192` và `W = 1024`, ma trận điểm số kỳ vọng chỉ có 1024 × 8192 hàng khác 0, tức giảm 8 lần.

**KV cache co lại nhờ SWA.** Chỉ cần giữ lại `W` token cuối cùng của K và V ở mỗi layer. Với một cấu hình kiểu Gemma-3 (window 1024, context 128K), KV cache giảm 128 lần.

**Cái giá phải trả về chất lượng.** Các transformer chỉ dùng SWA gặp khó khăn trong việc retrieval tầm xa (long-range retrieval). Cách khắc phục: xen kẽ các layer SWA với các layer full attention. Gemma 3 dùng tỷ lệ 5:1 giữa SWA và global. Mistral 7B từng dùng một stack causal-SWA, trong đó thông tin "chảy về phía trước" qua các window chồng lấn lên nhau, mỗi layer mở rộng thêm trường tiếp nhận hiệu dụng (effective receptive field) thêm `W`, và sau `L` layer thì mô hình có thể attend ngược lại `L × W` token.

### Sparse / Block Attention

Chọn trước một pattern độ thưa (sparsity pattern) `N × N`. Có ba dạng kinh điển:

- **Local + strided (OpenAI sparse transformer).** Attend tới `W` token gần nhất, cộng thêm mỗi token thứ `stride` trước đó. Vừa nắm bắt được thông tin cục bộ vừa nắm bắt được thông tin tầm xa, với chi phí compute `O(N · sqrt(N))`.
- **Longformer / BigBird.** Local window kết hợp với một tập nhỏ các global token (ví dụ `[CLS]`), những token này attend tới mọi người và được mọi người attend tới, cộng thêm các liên kết sparse ngẫu nhiên. Thực nghiệm cho thấy context tăng gấp đôi mà chất lượng vẫn tương đương.
- **Native Sparse Attention (DeepSeek, 2025).** Học xem block nào của `(Q, K)` là quan trọng; bỏ qua các block bằng 0 ngay ở cấp độ kernel. Tương thích với FlashAttention.

Sparse attention về bản chất là câu chuyện về kỹ thuật kernel. Phần toán học rất đơn giản (chỉ là mask ma trận điểm số); cái lợi thực sự đến từ việc không bao giờ phải load các phần tử bằng 0 vào SRAM. FlashAttention-3 và API FlexAttention năm 2026 đưa các pattern sparse tùy biến trở thành công dân hạng nhất (first-class) trong PyTorch.

### Differential Attention (DIFF Transformer, 2024)

Attention thông thường có vấn đề "attention sink": softmax ép mỗi hàng phải có tổng bằng 1, nên những token không thực sự muốn attend tới bất kỳ đâu cụ thể sẽ dồn trọng số vào token đầu tiên (hoặc vài token đầu). Điều này lấy đi capacity đáng lẽ phải dành cho nội dung thực sự.

Differential attention giải quyết vấn đề này bằng cách tính **hai** bản đồ attention rồi trừ nhau:

```
A1 = softmax(Q1 K1^T / √d)
A2 = softmax(Q2 K2^T / √d)
DiffAttn = (A1 - λ · A2) V
```

trong đó `λ` là một scalar được học (thường trong khoảng 0.5 đến 0.8). A1 nắm bắt trọng số của nội dung thực sự; A2 nắm bắt phần "sink". Phép trừ triệt tiêu phần sink, đồng thời phân bổ lại trọng số cho các token liên quan.

Kết quả được công bố (Microsoft, 2024): perplexity giảm 5 đến 10%, context hiệu dụng dài gấp 1.5 đến 2 lần ở cùng độ dài huấn luyện, và khả năng retrieval kiểu needle-in-haystack sắc bén hơn.

### So Sánh Các Biến Thể

| Biến thể | Compute | KV cache | Chất lượng so với full | Ứng dụng thực tế |
|---------|---------|----------|-----------------|----------------|
| Full attention | O(N²) | O(N) mỗi layer | mốc chuẩn | layer mặc định của mọi mô hình |
| SWA (window 1024) | O(N·W) | O(W) mỗi layer | -0.1 ppl, tốt khi kết hợp với global layer | Gemma 2/3, Phi-3-Long |
| Local + strided sparse | O(N·√N) | hỗn hợp | tương đương SWA | OpenAI sparse transformer, Longformer |
| BigBird (local + global + random) | xấp xỉ O(N) | hỗn hợp | tương đương full ở context gấp 2 lần | các mô hình BERT long-context đời đầu |
| Native Sparse (DeepSeek-V3.2) | O(N · phần active) | O(N) | chênh lệch trong khoảng 0.05 ppl | DeepSeek-V3.2, 2025 |
| Differential | O(2·N²) | O(2N) | -5 đến -10% ppl | DIFF Transformer, các mô hình đầu 2026 |

```figure
gqa-kv-sharing
```

## Thực Hành

Xem `code/main.py`. Chúng ta sẽ hiện thực một bộ so sánh causal mask, cho thấy full, SWA, local+strided và differential attention cạnh nhau trên một chuỗi ví dụ nhỏ.

### Bước 1: Full causal mask (mốc chuẩn)

```python
def causal_mask(n):
    return [[0.0 if j <= i else float("-inf") for j in range(n)] for i in range(n)]
```

Mốc chuẩn từ Bài 07. Ma trận tam giác dưới; trọng số bằng 0 ở phần trên đường chéo.

### Bước 2: Sliding window causal mask

```python
def swa_mask(n, window):
    M = [[float("-inf")] * n for _ in range(n)]
    for i in range(n):
        lo = max(0, i - window + 1)
        for j in range(lo, i + 1):
            M[i][j] = 0.0
    return M
```

Chỉ có một tham số, `window`. Khi `window >= n`, ta lấy lại đúng full causal attention. Khi `window = 1`, mỗi token chỉ attend tới chính nó.

### Bước 3: Local + strided sparse mask

```python
def strided_mask(n, window, stride):
    M = [[float("-inf")] * n for _ in range(n)]
    for i in range(n):
        lo = max(0, i - window + 1)
        for j in range(lo, i + 1):
            M[i][j] = 0.0
        for j in range(0, i + 1, stride):
            M[i][j] = 0.0
    return M
```

Window cục bộ dày đặc, cộng thêm mỗi token thứ `stride` tính ngược về đầu chuỗi. Trường tiếp nhận (receptive field) tăng theo bước log khi thêm layer.

### Bước 4: Differential attention

```python
def diff_attention(Q1, K1, Q2, K2, V, lam):
    A1 = softmax_causal(Q1 @ K1.T / sqrt_d)
    A2 = softmax_causal(Q2 @ K2.T / sqrt_d)
    return (A1 - lam * A2) @ V
```

Hai lượt tính attention, sau đó trừ nhau với một hệ số trộn được học. Trong code, chúng ta so sánh heatmap attention-sink giữa single attention và differential attention, và quan sát phần sink co lại.

### Bước 5: Kích thước KV cache

In ra kích thước cache trên mỗi layer tại `N = 131072` cho từng biến thể. SWA và các biến thể sparse giảm 10 đến 100 lần. Differential thì tăng gấp đôi. Hãy tính toán "hóa đơn" bộ nhớ của bạn một cách có ý thức.

## Ứng Dụng Thực Tế

Các pattern sản xuất năm 2026:

```python
from transformers import AutoModelForCausalLM
# Gemma 3 trộn SWA (window=1024) và global layer theo tỷ lệ 5:1.
model = AutoModelForCausalLM.from_pretrained("google/gemma-3-27b-it")
# print(model.config.sliding_window, model.config.layer_types)
```

FlexAttention trong PyTorch 2.5+ nhận vào một hàm mask:

```python
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

def swa_pattern(b, h, q_idx, kv_idx):
    return (q_idx - kv_idx < 1024) & (q_idx >= kv_idx)

mask = create_block_mask(swa_pattern, B=batch, H=heads, Q_LEN=n, KV_LEN=n)
out = flex_attention(q, k, v, block_mask=mask)
```

Đoạn code này được biên dịch thành một kernel Triton tùy biến. Tốc độ chỉ chậm hơn FlashAttention-3 khoảng 10% với các pattern thông dụng, và hàm mask chỉ đơn giản là một callable Python.

**Khi nào nên chọn biến thể nào:**

- **Full attention thuần túy**, mọi layer với context lên tới khoảng 16K, hoặc khi chất lượng retrieval là ưu tiên hàng đầu.
- **Kết hợp SWA + global**, context dài (>32K), khi bộ nhớ là điểm nghẽn cả lúc training lẫn inference. Đây là mặc định của năm 2026 với context trên 32K.
- **Sparse block attention**, kernel tùy biến, pattern tùy biến. Dành cho các workload chuyên biệt (retrieval, audio).
- **Differential attention**, cho bất kỳ workload nào mà việc nhiễm attention-sink gây hại (RAG với context dài, needle-in-haystack).

## Triển Khai

Xem `outputs/skill-attention-variant-picker.md`. Skill này chọn ra một topology attention cho một mô hình mới, dựa trên độ dài context mục tiêu, yêu cầu retrieval, và profile compute của training/inference.

## Bài Tập

1. **Dễ.** Chạy `code/main.py`. Kiểm tra rằng SWA với `window=4` ép mọi giá trị ngoài 4 token cuối của mỗi hàng về 0. Kiểm tra rằng `window=n` tái tạo lại full causal attention giống hệt bit-by-bit.
2. **Trung bình.** Hiện thực causal SWA với `window=1024` trên nền capstone của Bài 07. Huấn luyện 1.000 bước trên tinyshakespeare. Val loss giảm chất lượng bao nhiêu so với full attention? Peak memory giảm bao nhiêu?
3. **Khó.** Hiện thực một layer mix kiểu Gemma-3 với tỷ lệ 5:1 (5 SWA, 1 global) trong mô hình capstone. So sánh loss, bộ nhớ, và chất lượng sinh văn bản so với baseline thuần SWA và thuần global ở cùng số tham số.
4. **Khó.** Hiện thực differential attention với `λ` được học riêng cho mỗi head. Huấn luyện trên một tác vụ retrieval tổng hợp (một "needle", 2.000 "distractor"). Đo độ chính xác retrieval so với baseline single-attention ở cùng số tham số.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Sliding window attention (SWA) | "Local attention" | Mỗi query chỉ attend tới `W` token gần nhất; KV cache co lại còn `O(W)`. |
| Effective receptive field | "Mô hình nhìn xa được bao nhiêu" | Trong một stack SWA `L` layer với window `W`, tối đa `L × W` token. |
| Longformer / BigBird | "Local + global + random" | Các pattern sparse với một vài global token luôn attend tới mọi nơi; là hướng tiếp cận long-context sớm. |
| Native Sparse Attention | "Chiêu kernel của DeepSeek" | Học độ sparse ở cấp block; bỏ qua các block bằng 0 ở cấp kernel mà vẫn giữ chất lượng. |
| Differential attention | "Hai bản đồ, trừ nhau" | DIFF Transformer: trừ một bản đồ attention thứ hai (nhân với `λ` được học) khỏi bản đồ đầu tiên để triệt tiêu attention sink. |
| Attention sink | "Trọng số rò rỉ về token 0" | Chuẩn hóa softmax ép mỗi hàng phải có tổng bằng 1; các query không mang nhiều thông tin sẽ dồn trọng số vào vị trí 0. |
| FlexAttention | "Mask dưới dạng Python" | API của PyTorch 2.5+ biên dịch các hàm mask tùy ý thành kernel dạng FlashAttention. |
| Layer type mix | "Tỷ lệ 5:1 giữa SWA và global" | Xen kẽ các layer sparse và full attention trong một stack để giữ chất lượng với bộ nhớ thấp hơn. |

## Đọc Thêm

- [Beltagy, Peters, Cohan (2020). Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150), bài báo kinh điển về sliding-window kết hợp global-token.
- [Zaheer et al. (2020). Big Bird: Transformers for Longer Sequences](https://arxiv.org/abs/2007.14062), local + global + random.
- [Child et al. (2019). Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509), pattern local+strided của OpenAI.
- [Gemma Team (2024). Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118), tỷ lệ SWA:global 1:1.
- [Gemma Team (2025). Gemma 3 technical report](https://arxiv.org/abs/2503.19786), tỷ lệ 5:1 với window=1024, nay là chuẩn mặc định trong sách giáo khoa.
- [Ye et al. (2024). Differential Transformer](https://arxiv.org/abs/2410.05258), bài báo về DIFF Transformer.
- [Yuan et al. (2025). Native Sparse Attention](https://arxiv.org/abs/2502.11089), attention với độ sparse được học của DeepSeek-V3.2.
- [PyTorch — FlexAttention blog and docs](https://pytorch.org/blog/flexattention/), tài liệu tham khảo API cho pattern mask-as-callable trong phần Ứng Dụng Thực Tế.
