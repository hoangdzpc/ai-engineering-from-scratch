# Bag of Words, TF-IDF, and Text Representation

> Đếm trước, suy nghĩ sau. Năm 2026, TF-IDF vẫn đánh bại embedding trên các tác vụ được định nghĩa rõ ràng.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 5 · 01 (Text Processing), Phase 2 · 02 (Linear Regression from Scratch)
**Thời lượng:** ~75 phút

## Vấn Đề

Model cần con số. Bạn chỉ có chuỗi ký tự (string).

Mọi pipeline NLP đều phải trả lời cùng một câu hỏi: làm sao biến một chuỗi token có độ dài thay đổi thành một vector kích thước cố định mà một classifier có thể tiêu thụ. Câu trả lời đầu tiên mà lĩnh vực này tìm ra là câu trả lời "ngu" nhất trong số các câu trả lời khả dụng, nhưng lại hiệu quả. Đếm các từ. Tạo thành một vector.

Vector đó đã gánh vác nhiều hệ thống NLP production hơn bất kỳ embedding model nào. Bộ lọc spam, bộ phân loại chủ đề, phát hiện bất thường trong log, xếp hạng tìm kiếm (trước BM25), làn sóng phân tích cảm xúc (sentiment analysis) đầu tiên, cả một thập kỷ đầu tiên của các benchmark NLP học thuật. Người làm thực tế năm 2026 vẫn dùng nó đầu tiên cho các tác vụ phân loại phạm vi hẹp. Nó nhanh, dễ diễn giải, và thường không thể phân biệt được với một embedding model 400 triệu tham số trên các tác vụ mà sự hiện diện của từ (word presence) mới là điều quan trọng.

Bài học này xây dựng bag of words, rồi đến TF-IDF, từ đầu. Sau đó cho thấy scikit-learn làm điều tương tự chỉ trong ba dòng. Rồi chỉ ra kiểu thất bại (failure mode) khiến bạn phải quay sang embedding.

## Khái Niệm

**Bag of Words (BoW)** vứt bỏ thứ tự. Với mỗi document, đếm số lần mỗi từ trong vocabulary xuất hiện. Độ dài vector bằng kích thước vocabulary. Vị trí `i` là số lần xuất hiện của từ `i`.

**TF-IDF** gán lại trọng số cho BoW. Một từ xuất hiện trong mọi document là không mang nhiều thông tin, nên hạ trọng số của nó xuống. Một từ hiếm gặp trong toàn bộ corpus nhưng xuất hiện nhiều trong một document cụ thể chính là tín hiệu (signal), nên tăng trọng số của nó lên.

```
TF-IDF(w, d) = TF(w, d) * IDF(w)
             = count(w in d) / |d| * log(N / df(w))
```

Trong đó `TF` là term frequency (tần suất từ) trong document, `df` là document frequency (tần suất document, tức số document chứa từ đó), `N` là tổng số document. Hàm `log` giữ cho trọng số bị chặn (bounded) đối với các từ xuất hiện khắp nơi.

Tính chất quan trọng: cả hai cách biểu diễn đều tạo ra vector thưa (sparse) với các trục có thể diễn giải được. Bạn có thể nhìn vào weight của một classifier đã huấn luyện và đọc ra từ nào đẩy một document về phía mỗi class. Bạn không thể làm điều này với một embedding BERT 768 chiều.

```figure
bow-tfidf
```

## Xây Dựng

### Bước 1: xây dựng vocabulary

```python
def build_vocab(docs):
    vocab = {}
    for doc in docs:
        for token in doc:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab
```

Input: danh sách các document đã tokenize (bất kỳ tokenizer cấp từ (word-level) nào cũng được; `code/main.py` của bài học này dùng một biến thể viết thường (lowercase) đơn giản hóa). Output: dict `{word: index}`. Thứ tự chèn (insertion order) ổn định nghĩa là index 0 là từ đầu tiên xuất hiện trong document đầu tiên. Quy ước này có thể khác nhau giữa các cài đặt; scikit-learn sắp xếp theo thứ tự bảng chữ cái.

### Bước 2: bag of words

```python
def bag_of_words(docs, vocab):
    matrix = [[0] * len(vocab) for _ in docs]
    for i, doc in enumerate(docs):
        for token in doc:
            if token in vocab:
                matrix[i][vocab[token]] += 1
    return matrix
```

```python
>>> docs = [["cat", "sat", "on", "mat"], ["cat", "cat", "ran"]]
>>> vocab = build_vocab(docs)
>>> bag_of_words(docs, vocab)
[[1, 1, 1, 1, 0], [2, 0, 0, 0, 1]]
```

Hàng là document. Cột là index của vocabulary. Phần tử `[i][j]` là "từ `j` xuất hiện bao nhiêu lần trong document `i`". Doc 1 có `cat` hai lần vì đúng là như vậy. Doc 0 có `ran` bằng không lần vì nó không xuất hiện.

### Bước 3: term frequency và document frequency

```python
import math


def term_frequency(doc_bow, doc_length):
    return [c / doc_length if doc_length else 0 for c in doc_bow]


def document_frequency(bow_matrix):
    df = [0] * len(bow_matrix[0])
    for row in bow_matrix:
        for j, count in enumerate(row):
            if count > 0:
                df[j] += 1
    return df


def inverse_document_frequency(df, n_docs):
    return [math.log((n_docs + 1) / (d + 1)) + 1 for d in df]
```

Có hai mẹo làm mượt (smoothing) đáng nhắc tới. `(n+1)/(d+1)` giúp tránh `log(x/0)`. Số `+1` ở cuối đảm bảo một từ xuất hiện trong mọi document vẫn có IDF bằng 1 (không phải 0), khớp với giá trị mặc định của scikit-learn. Các cài đặt khác dùng `log(N/df)` thô. Cả hai đều hoạt động; phiên bản được làm mượt thân thiện hơn.

### Bước 4: TF-IDF

```python
def tfidf(bow_matrix):
    n_docs = len(bow_matrix)
    df = document_frequency(bow_matrix)
    idf = inverse_document_frequency(df, n_docs)
    out = []
    for row in bow_matrix:
        length = sum(row)
        tf = term_frequency(row, length)
        out.append([tf_j * idf_j for tf_j, idf_j in zip(tf, idf)])
    return out
```

```python
>>> docs = [
...     ["the", "cat", "sat"],
...     ["the", "dog", "sat"],
...     ["the", "cat", "ran"],
... ]
>>> vocab = build_vocab(docs)
>>> bow = bag_of_words(docs, vocab)
>>> tfidf(bow)
```

Ba document, năm từ trong vocabulary (`the`, `cat`, `sat`, `dog`, `ran`). `the` xuất hiện trong cả ba document, nên IDF của nó thấp. `dog` chỉ xuất hiện trong một document, nên IDF của nó cao. Các vector đều thưa (sparse) (phần lớn phần tử nhỏ) và các từ mang tính phân biệt (discriminative) nổi bật lên.

### Bước 5: chuẩn hóa L2 (L2-normalize) các hàng

```python
def l2_normalize(matrix):
    out = []
    for row in matrix:
        norm = math.sqrt(sum(x * x for x in row))
        out.append([x / norm if norm else 0 for x in row])
    return out
```

Nếu không chuẩn hóa, một document dài hơn sẽ có vector lớn hơn và chi phối các điểm số tương đồng (similarity score). Chuẩn hóa L2 đưa mọi document lên cùng một siêu cầu đơn vị (unit hypersphere). Độ tương đồng cosine (cosine similarity) giữa các hàng giờ chỉ đơn giản là một tích vô hướng (dot product).

## Sử Dụng

scikit-learn cung cấp sẵn phiên bản dùng cho production.

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

docs = ["the cat sat on the mat", "the dog sat on the mat", "the cat ran"]

bow_vectorizer = CountVectorizer()
bow = bow_vectorizer.fit_transform(docs)
print(bow_vectorizer.get_feature_names_out())
print(bow.toarray())

tfidf_vectorizer = TfidfVectorizer()
tfidf = tfidf_vectorizer.fit_transform(docs)
print(tfidf.toarray().round(3))
```

`CountVectorizer` thực hiện tokenization, xây vocabulary, và tính BoW chỉ trong một lệnh gọi. `TfidfVectorizer` bổ sung thêm trọng số IDF và chuẩn hóa L2. Cả hai đều trả về ma trận thưa (sparse matrix). Với 100 nghìn document, phiên bản dense sẽ không vừa bộ nhớ; hãy giữ ở dạng sparse cho đến khi classifier bắt buộc phải dùng dense.

Các tham số (knob) làm thay đổi mọi thứ:

| Tham số | Hiệu ứng |
|-----|--------|
| `ngram_range=(1, 2)` | Bao gồm cả bigram. Thường giúp tăng hiệu năng phân loại. |
| `min_df=2` | Loại bỏ các từ xuất hiện trong ít hơn 2 document. Cắt gọn vocabulary khi dữ liệu nhiễu. |
| `max_df=0.95` | Loại bỏ các từ xuất hiện trong hơn 95% document. Gần tương đương với việc loại bỏ stopword mà không cần một danh sách cứng. |
| `stop_words="english"` | Danh sách stopword có sẵn của scikit-learn. Phụ thuộc vào tác vụ, phân tích cảm xúc *không nên* loại bỏ các từ phủ định (negation). |
| `sublinear_tf=True` | Dùng `1 + log(tf)` thay vì `tf` thô. Hữu ích khi một từ lặp lại nhiều lần trong cùng một document. |

### Khi nào TF-IDF vẫn thắng (tính đến 2026)

- Phát hiện spam, gán nhãn chủ đề, gắn cờ bất thường trong log. Sự hiện diện của từ mới là điều quan trọng; sắc thái ngữ nghĩa (semantic nuance) thì không.
- Chế độ ít dữ liệu (low-data, vài trăm ví dụ đã gắn nhãn). TF-IDF cộng với logistic regression không tốn chi phí pretraining.
- Bất cứ nơi nào độ trễ (latency) quan trọng. TF-IDF cộng với một model tuyến tính trả lời trong vài micro giây. Embedding một document qua transformer mất 10-100ms.
- Các hệ thống bắt buộc phải giải thích được dự đoán của mình. Kiểm tra hệ số (coefficient) của classifier. Các từ dương cao nhất chính là lý do.

### Khi nào TF-IDF thất bại

Kiểu thất bại "mù ngữ nghĩa" (semantic blindness). Xét hai document sau:

- "The movie was not good at all." (Bộ phim thực ra chẳng hay chút nào.)
- "The movie was excellent." (Bộ phim xuất sắc.)

Một cái là review tiêu cực. Một cái là tích cực. Phần giao (overlap) TF-IDF của chúng chính xác là `{the, movie, was}`. Một classifier bag-of-words buộc phải học thuộc lòng rằng từ `not` đứng gần `good` sẽ đảo ngược nhãn. Nó có thể học được điều này nếu có đủ dữ liệu, nhưng không bao giờ mượt mà bằng một model hiểu được cú pháp (syntax).

Kiểu thất bại còn lại: các từ ngoài vocabulary (out-of-vocabulary) lúc inference. Một model BoW được huấn luyện trên review IMDb sẽ không biết phải làm gì với `Zoomer-approved` nếu token đó chưa từng xuất hiện lúc training. Subword embedding (lesson 04) xử lý được vấn đề này. TF-IDF thì không.

### Hybrid: embedding có trọng số TF-IDF

Lựa chọn thực dụng mặc định năm 2026 cho phân loại dữ liệu vừa phải (medium-data): dùng trọng số TF-IDF như một cơ chế attention lên các word embedding.

```python
def tfidf_weighted_embedding(doc, tfidf_scores, embedding_table, dim):
    vec = [0.0] * dim
    total_weight = 0.0
    for token in doc:
        if token not in embedding_table or token not in tfidf_scores:
            continue
        weight = tfidf_scores[token]
        emb = embedding_table[token]
        for i in range(dim):
            vec[i] += weight * emb[i]
        total_weight += weight
    if total_weight == 0:
        return vec
    return [v / total_weight for v in vec]
```

Bạn có được năng lực ngữ nghĩa (semantic capacity) từ embedding, và sự nhấn mạnh vào từ hiếm (rare-word emphasis) từ TF-IDF. Classifier huấn luyện trên vector đã pool này. Cách làm này vượt trội hơn cả hai phương pháp riêng lẻ đối với phân loại cảm xúc, chủ đề, và ý định (intent) khi có dưới khoảng 50 nghìn ví dụ đã gắn nhãn.

## Triển Khai

Lưu vào `outputs/prompt-vectorization-picker.md`:

```markdown
---
name: vectorization-picker
description: Given a text-classification task, recommend BoW, TF-IDF, embeddings, or a hybrid.
phase: 5
lesson: 02
---

You recommend a text-vectorization strategy. Given a task description, output:

1. Representation (BoW, TF-IDF, transformer embeddings, or a hybrid). Explain why in one sentence.
2. Specific vectorizer configuration. Name the library. Quote the arguments (`ngram_range`, `min_df`, `max_df`, `sublinear_tf`, `stop_words`).
3. One failure mode to test before shipping.

Refuse to recommend embeddings when the user has under 500 labeled examples unless they show evidence of semantic failure in a TF-IDF baseline. Refuse to remove stopwords for sentiment analysis (negations carry signal). Flag class imbalance as needing more than a vectorizer change.

Example input: "Classifying 30k customer support tickets into 12 categories. Most tickets are 2-3 sentences. English only. Need explainability for audit logs."

Example output:

- Representation: TF-IDF. 30k examples is not small; explainability requirement rules out dense embeddings.
- Config: `TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.95, sublinear_tf=True, stop_words=None)`. Keep stopwords because category keywords sometimes are stopwords ("not working" vs "working").
- Failure to test: verify `min_df=3` does not drop rare category keywords. Run `get_feature_names_out` filtered by class and eyeball.
```

## Bài Tập

1. **Dễ.** Cài đặt `cosine_similarity(doc_vec_a, doc_vec_b)` trên output TF-IDF đã chuẩn hóa L2. Kiểm chứng rằng các document giống hệt nhau cho điểm 1.0 và các document có vocabulary rời nhau hoàn toàn (disjoint) cho điểm 0.0.
2. **Trung bình.** Thêm hỗ trợ `n-gram` vào `bag_of_words`. Tham số `n` tạo ra số đếm trên các `n`-gram. Kiểm tra rằng `n=2` trên `["the", "cat", "sat"]` tạo ra số đếm bigram cho `["the cat", "cat sat"]`.
3. **Khó.** Xây dựng hybrid embedding có trọng số TF-IDF ở trên bằng vector GloVe 100 chiều (tải về một lần, cache lại). So sánh độ chính xác phân loại (classification accuracy) với TF-IDF thuần và embedding mean-pooled thuần trên bộ dữ liệu 20 Newsgroups. Báo cáo phương pháp nào thắng ở đâu.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| BoW | Vector tần suất từ | Số đếm các từ trong vocabulary xuất hiện trong một document. Vứt bỏ thứ tự. |
| TF | Term frequency | Số lần một từ xuất hiện trong document, có thể được chuẩn hóa theo độ dài document. |
| DF | Document frequency | Số document chứa từ đó ít nhất một lần. |
| IDF | Inverse document frequency | `log(N / df)` đã được làm mượt. Hạ trọng số các từ xuất hiện khắp nơi. |
| Sparse vector | Chủ yếu là số 0 | Vocabulary thường có 10 nghìn đến 100 nghìn từ; phần lớn vắng mặt trong bất kỳ document nào. |
| Cosine similarity | Góc giữa các vector | Tích vô hướng (dot product) của các vector đã chuẩn hóa L2. 1 là giống hệt nhau, 0 là trực giao (orthogonal). |

## Đọc Thêm

- [scikit-learn, feature extraction from text](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction), tài liệu tham khảo API chuẩn, kèm ghi chú về từng tham số.
- [Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval](https://www.sciencedirect.com/science/article/pii/0306457388900210), bài báo đã đưa TF-IDF trở thành lựa chọn mặc định suốt một thập kỷ.
- ["Why TF-IDF Still Beats Embeddings", Ashfaque Thonikkadavan (Medium)](https://medium.com/@cmtwskb/why-tf-idf-still-beats-embeddings-ad85c123e1b2), góc nhìn năm 2026 về khi nào phương pháp cũ vẫn thắng và vì sao.
