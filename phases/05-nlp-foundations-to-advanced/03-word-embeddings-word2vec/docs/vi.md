# Word Embeddings — Word2Vec from Scratch

> Một từ được định nghĩa bởi những từ đi cùng nó. Huấn luyện một mạng nông dựa trên ý tưởng đó, và hình học sẽ tự lộ ra.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 5 · 02 (BoW + TF-IDF), Phase 3 · 03 (Backpropagation from Scratch)
**Thời gian:** ~75 phút

## Vấn Đề

TF-IDF biết `dog` và `puppy` là hai từ khác nhau. Nhưng nó không biết chúng gần như cùng một nghĩa. Một classifier huấn luyện trên `dog` không thể generalize sang một review nói về `puppy`. Bạn có thể vá lỗi này bằng cách liệt kê danh sách từ đồng nghĩa, nhưng cách đó thất bại với các từ hiếm, thuật ngữ chuyên ngành, và mọi ngôn ngữ mà bạn chưa lường trước.

Bạn muốn một representation trong đó `dog` và `puppy` nằm gần nhau trong không gian. Trong đó `king - man + woman` cho ra kết quả gần `queen`. Trong đó một model huấn luyện trên `dog` truyền được một phần tín hiệu sang `puppy` mà không tốn thêm công sức.

Word2Vec đã tạo ra không gian đó. Một mạng neural hai layer, huấn luyện trên hàng nghìn tỷ token, công bố năm 2013. Kiến trúc đơn giản đến mức gần như đáng xấu hổ. Kết quả đã định hình lại NLP suốt cả một thập kỷ.

## Khái Niệm

**Distributional hypothesis** (Firth, 1957): "Bạn sẽ biết một từ qua những từ đi cùng nó" ("You shall know a word by the company it keeps"). Nếu hai từ xuất hiện trong những ngữ cảnh tương tự nhau, chúng có khả năng mang nghĩa tương tự nhau.

Word2Vec có hai biến thể, cả hai đều khai thác ý tưởng đó.

- **Skip-gram.** Cho một center word, dự đoán các từ xung quanh. `cat -> (the, sat, on)` với window size 2.
- **CBOW (continuous bag of words).** Cho các từ xung quanh, dự đoán từ trung tâm. `(the, sat, on) -> cat`.

Skip-gram huấn luyện chậm hơn nhưng xử lý các từ hiếm tốt hơn. Nó trở thành lựa chọn mặc định.

Mạng này có một hidden layer, không có nonlinearity. Input là một one-hot vector trên toàn bộ vocabulary. Output là một softmax trên toàn bộ vocabulary. Sau khi huấn luyện xong, bạn bỏ đi output layer. Trọng số của hidden layer chính là các embeddings.

```
one-hot(center) ── W ──▶ hidden (d-dim) ── W' ──▶ softmax(vocab)
                          ^
                          this is the embedding
```

Điểm mấu chốt: tính softmax trên 100 nghìn từ tốn kém đến mức bất khả thi. Word2Vec dùng **negative sampling** để biến bài toán này thành một binary classification task. Dự đoán "từ context này có xuất hiện gần center word này hay không". Lấy mẫu một vài negative (những từ không đồng xuất hiện) cho mỗi cặp huấn luyện, thay vì tính softmax trên toàn bộ vocabulary.

```figure
word-vector-arithmetic
```

## Xây Dựng

### Bước 1: tạo các training pairs từ một corpus

```python
def skipgram_pairs(docs, window=2):
    pairs = []
    for doc in docs:
        for i, center in enumerate(doc):
            for j in range(max(0, i - window), min(len(doc), i + window + 1)):
                if i == j:
                    continue
                pairs.append((center, doc[j]))
    return pairs
```

```python
>>> skipgram_pairs([["the", "cat", "sat", "on", "mat"]], window=2)
[('the', 'cat'), ('the', 'sat'),
 ('cat', 'the'), ('cat', 'sat'), ('cat', 'on'),
 ('sat', 'the'), ('sat', 'cat'), ('sat', 'on'), ('sat', 'mat'),
 ...]
```

Mỗi cặp (center, context) nằm trong một window đều là một positive training example.

### Bước 2: các bảng embedding

Hai ma trận. `W` là bảng embedding của center-word (bảng bạn sẽ giữ lại). `W'` là bảng của context-word (thường bị bỏ đi, đôi khi được average cùng `W`).

```python
import numpy as np


def init_embeddings(vocab_size, dim, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.1, size=(vocab_size, dim))
    W_prime = rng.normal(0, 0.1, size=(vocab_size, dim))
    return W, W_prime
```

Khởi tạo ngẫu nhiên nhỏ. Vocab size 10k và dim 100 là con số thực tế; còn để giảng dạy, 50 vocab x 16 dim là đủ để thấy được hình học.

### Bước 3: mục tiêu negative sampling

Với mỗi positive pair `(center, context)`, lấy mẫu `k` từ ngẫu nhiên trong vocabulary làm negative. Huấn luyện model sao cho dot product `W[center] · W'[context]` cao đối với positive và thấp đối với negative.

```python
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def train_pair(W, W_prime, center_idx, context_idx, negative_indices, lr):
    v_c = W[center_idx]
    u_pos = W_prime[context_idx]
    u_negs = W_prime[negative_indices]

    pos_score = sigmoid(v_c @ u_pos)
    neg_scores = sigmoid(u_negs @ v_c)

    grad_center = (pos_score - 1) * u_pos
    for i, u in enumerate(u_negs):
        grad_center += neg_scores[i] * u

    W[context_idx] = W[context_idx]
    W_prime[context_idx] -= lr * (pos_score - 1) * v_c
    for i, neg_idx in enumerate(negative_indices):
        W_prime[neg_idx] -= lr * neg_scores[i] * v_c
    W[center_idx] -= lr * grad_center
```

Công thức then chốt: logistic loss trên positive pair (muốn sigmoid gần 1) cộng với logistic loss trên các negative pair (muốn sigmoid gần 0). Gradient chảy đến cả hai bảng. Bản chứng minh đầy đủ nằm trong bài báo gốc; hãy tự tay tính lại một lần với giấy bút nếu bạn muốn nó thực sự "ngấm".

### Bước 4: huấn luyện trên một corpus đồ chơi

```python
def train(docs, dim=16, window=2, k_neg=5, epochs=100, lr=0.05, seed=0):
    vocab = build_vocab(docs)
    vocab_size = len(vocab)
    rng = np.random.default_rng(seed)
    W, W_prime = init_embeddings(vocab_size, dim, seed=seed)
    pairs = skipgram_pairs(docs, window=window)

    for epoch in range(epochs):
        rng.shuffle(pairs)
        for center, context in pairs:
            c_idx = vocab[center]
            ctx_idx = vocab[context]
            negs = rng.integers(0, vocab_size, size=k_neg)
            negs = [n for n in negs if n != ctx_idx and n != c_idx]
            train_pair(W, W_prime, c_idx, ctx_idx, negs, lr)
    return vocab, W
```

Sau đủ số epoch trên một corpus lớn, những từ chia sẻ ngữ cảnh sẽ có center embedding tương tự nhau. Trên một corpus đồ chơi, bạn thấy hiệu ứng này mờ nhạt. Trên hàng tỷ token, bạn thấy nó rõ rệt.

### Bước 5: mánh khóe analogy

```python
def nearest(vocab, W, target_vec, topk=5, exclude=None):
    exclude = exclude or set()
    inv_vocab = {i: w for w, i in vocab.items()}
    norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-9
    W_norm = W / norms
    target = target_vec / (np.linalg.norm(target_vec) + 1e-9)
    sims = W_norm @ target
    order = np.argsort(-sims)
    out = []
    for i in order:
        if i in exclude:
            continue
        out.append((inv_vocab[i], float(sims[i])))
        if len(out) == topk:
            break
    return out


def analogy(vocab, W, a, b, c, topk=5):
    v = W[vocab[b]] - W[vocab[a]] + W[vocab[c]]
    return nearest(vocab, W, v, topk=topk, exclude={vocab[a], vocab[b], vocab[c]})
```

Trên vector Google News pre-trained 300 chiều:

```python
>>> analogy(vocab, W, "man", "king", "woman")
[('queen', 0.71), ('monarch', 0.62), ('princess', 0.59), ...]
```

`king - man + woman = queen`. Không phải vì model biết hoàng gia là gì. Mà vì vector `(king - man)` nắm bắt được một điều gì đó giống như "hoàng gia" (royal), và cộng nó vào `woman` sẽ rơi vào gần vùng "hoàng gia + nữ giới".

## Sử Dụng

Viết Word2Vec from scratch là để học. NLP trong production dùng `gensim`.

```python
from gensim.models import Word2Vec

sentences = [
    ["the", "cat", "sat", "on", "the", "mat"],
    ["the", "dog", "ran", "across", "the", "room"],
]

model = Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=1,
    sg=1,
    negative=5,
    workers=4,
    epochs=30,
)

print(model.wv["cat"])
print(model.wv.most_similar("cat", topn=3))
```

Trong công việc thực tế, bạn hầu như không bao giờ tự huấn luyện Word2Vec. Bạn tải về các vector pre-trained.

- **GloVe** — cách tiếp cận factorization ma trận co-occurrence của Stanford. Có các checkpoint 50d, 100d, 200d, 300d. Độ phủ tổng quát tốt. Lesson 04 sẽ nói riêng về GloVe.
- **fastText** — phần mở rộng Word2Vec của Facebook, embed cả character n-gram. Xử lý được các từ out-of-vocabulary bằng cách ghép từ subword. Lesson 04.
- **Pretrained Word2Vec trên Google News** — 300d, vocabulary 3 triệu từ, công bố năm 2013. Vẫn được tải về mỗi ngày.

### Khi nào Word2Vec vẫn thắng vào năm 2026

- Retrieval nhẹ, đặc thù theo domain. Huấn luyện trên các bài tóm tắt y khoa trong một giờ trên laptop, có được vector chuyên biệt mà không model tổng quát nào nắm bắt được.
- Feature engineering kiểu analogy. `gender_vector = mean(man - woman pairs)`. Trừ nó khỏi các từ khác để có một trục trung tính về giới. Vẫn được dùng trong nghiên cứu về fairness.
- Interpretability. 100 chiều đủ nhỏ để vẽ bằng PCA hay t-SNE và thực sự thấy các cluster hình thành.
- Bất cứ nơi nào inference phải chạy on-device, không có GPU. Tra cứu Word2Vec chỉ là lấy một hàng trong bảng.

### Word2Vec thất bại ở đâu

Bức tường polysemy. `bank` chỉ có một vector. `river bank` (bờ sông) và `financial bank` (ngân hàng) dùng chung nó. `table` (bảng tính vs. cái bàn) cũng dùng chung nó. Một classifier ở downstream không thể phân biệt các nghĩa khác nhau từ vector đó.

Contextual embeddings (ELMo, BERT, mọi transformer sau này) giải quyết vấn đề này bằng cách tạo ra một vector khác nhau cho mỗi lần xuất hiện của từ, dựa trên ngữ cảnh xung quanh. Đó chính là bước nhảy từ Word2Vec sang BERT: từ static sang contextual. Phase 7 sẽ nói về nửa còn lại, phần transformer.

Vấn đề out-of-vocabulary là thất bại còn lại. Word2Vec chưa từng thấy `Zoomer-approved` nếu nó không có trong dữ liệu huấn luyện. Không có fallback. fastText khắc phục điều này bằng cách ghép subword (lesson 04).

## Triển Khai

Lưu thành `outputs/skill-embedding-probe.md`:

```markdown
---
name: embedding-probe
description: Inspect a word2vec model. Run analogies, find neighbors, diagnose quality.
version: 1.0.0
phase: 5
lesson: 03
tags: [nlp, embeddings, debugging]
---

You probe trained word embeddings to verify they are working. Given a `gensim.models.KeyedVectors` object and a vocabulary, you run:

1. Three canonical analogy tests. `king : man :: queen : woman`. `paris : france :: tokyo : japan`. `walking : walked :: swimming : ?`. Report the top-1 result and its cosine.
2. Five nearest-neighbor tests on domain-specific words the user supplies. Print top-5 neighbors with cosines.
3. One symmetry check. `similarity(a, b) == similarity(b, a)` to within float precision.
4. One degenerate check. If any embedding has a norm below 0.01 or above 100, the model has a training bug. Flag it.

Refuse to declare a model good on analogy accuracy alone. Analogy benchmarks are gameable and do not transfer to downstream tasks. Recommend intrinsic + downstream evaluation together.
```

## Bài Tập

1. **Dễ.** Chạy training loop trên một corpus nhỏ (20 câu về mèo và chó). Sau 200 epoch, kiểm tra `nearest(vocab, W, W[vocab["cat"]])` có trả về `dog` trong top 3 hay không. Nếu không, tăng số epoch hoặc vocabulary.
2. **Trung bình.** Thêm subsampling cho các từ xuất hiện thường xuyên. Các từ có tần suất trên `10^-5` sẽ bị loại khỏi các training pair với xác suất tỷ lệ thuận với tần suất của chúng. Đo tác động lên độ tương đồng của các từ hiếm.
3. **Khó.** Huấn luyện một model trên corpus 20 Newsgroups. Tính hai trục bias: `he - she` và `doctor - nurse`. Chiếu các từ chỉ nghề nghiệp lên cả hai trục. Báo cáo nghề nghiệp nào có khoảng cách bias lớn nhất. Đây là kiểu probe mà các nhà nghiên cứu về fairness sử dụng.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Word embedding | Từ dưới dạng vector | Một representation dày đặc (dense), số chiều thấp (thường 100-300), được học từ ngữ cảnh. |
| Skip-gram | Mánh khóe của Word2Vec | Dự đoán các context word từ center word. Chậm hơn CBOW, tốt hơn với từ hiếm. |
| Negative sampling | Đường tắt huấn luyện | Thay softmax trên toàn bộ vocab bằng binary classification với `k` từ ngẫu nhiên. |
| Static embedding | Mỗi từ một vector | Cùng một vector bất kể ngữ cảnh. Thất bại với polysemy. |
| Contextual embedding | Vector nhạy với ngữ cảnh | Vector khác nhau cho mỗi lần xuất hiện, dựa trên các từ xung quanh. Đây là thứ transformer tạo ra. |
| OOV | Ngoài vocabulary (out of vocabulary) | Từ chưa từng thấy khi huấn luyện. Word2Vec không thể tạo vector cho những từ này. |

## Đọc Thêm

- [Mikolov et al. (2013). Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) — bài báo về negative sampling. Ngắn gọn và dễ đọc.
- [Rong, X. (2014). word2vec Parameter Learning Explained](https://arxiv.org/abs/1411.2738) — cách trình bày gradient rõ ràng nhất, nếu phần toán trong bài báo gốc cảm thấy quá dày đặc.
- [gensim Word2Vec tutorial](https://radimrehurek.com/gensim/models/word2vec.html) — các cấu hình huấn luyện thực tế trong production, thực sự hiệu quả.
