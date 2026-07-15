# Sentiment Analysis

> Bài toán kinh điển của NLP. Phần lớn những gì bạn cần biết về phân loại văn bản cổ điển (classical text classification) đều xuất hiện ở đây.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức nền:** Phase 5 · 02 (BoW + TF-IDF), Phase 2 · 14 (Naive Bayes)
**Thời gian:** ~75 phút

## Vấn Đề

"The food was not great." (Đồ ăn không ngon lắm.) Tích cực hay tiêu cực?

Sentiment (phân tích cảm xúc) nghe có vẻ đơn giản. Người review nói họ thích hay không thích thứ gì đó. Chỉ cần gán nhãn cho câu. Lý do nó trở thành bài toán kinh điển của NLP là vì mọi trường hợp trông có vẻ dễ đều ẩn chứa một trường hợp khó. Negation (phủ định) đảo ngược ý nghĩa. Sarcasm (mỉa mai) đảo ngược nó theo cách khác. "Not bad at all" (chẳng tệ chút nào) mang nghĩa tích cực dù chứa tới hai từ mang mã tiêu cực. Emoji đôi khi mang nhiều tín hiệu hơn cả phần văn bản xung quanh. Từ vựng theo domain (lĩnh vực) cũng quan trọng (`tight` trong review âm nhạc khác với `tight` trong review thời trang).

Sentiment là một phòng thí nghiệm hoạt động cho NLP cổ điển. Nếu bạn hiểu tại sao mỗi baseline ngây thơ (naive baseline) đều có một kiểu lỗi cụ thể, bạn sẽ hiểu tại sao mỗi mô hình phức tạp hơn lại được phát minh ra. Bài học này xây dựng một Naive Bayes baseline từ đầu, thêm logistic regression, và chỉ ra những cái bẫy khiến sentiment trong production trở thành bài toán ở mức độ tuân thủ (compliance-grade).

## Khái Niệm

Sentiment cổ điển là một công thức hai bước.

1. **Represent (biểu diễn).** Biến văn bản thành một feature vector. BoW, TF-IDF, hoặc n-gram.
2. **Classify (phân loại).** Fit một linear model (Naive Bayes, logistic regression, SVM) trên các ví dụ đã gán nhãn.

Naive Bayes là mô hình ngây thơ nhất nhưng vẫn hoạt động tốt. Giả định mọi feature đều độc lập với nhau khi biết trước nhãn (label). Ước lượng `P(word | positive)` và `P(word | negative)` từ số lần đếm (counts). Khi inference (suy luận), nhân các xác suất lại với nhau. Giả định độc lập "ngây thơ" này rõ ràng là sai, vậy mà kết quả lại tốt đến bất ngờ. Lý do: với các feature văn bản thưa (sparse) và lượng dữ liệu vừa phải, classifier quan tâm đến việc mỗi từ nghiêng về phía nào hơn là nghiêng bao nhiêu.

Logistic regression khắc phục giả định độc lập đó. Nó học một weight (trọng số) cho mỗi feature, kể cả weight âm. `not good` khi được coi là một bigram feature sẽ nhận một weight âm. Naive Bayes không thể làm điều đó với các bigram mà nó chưa từng thấy gán nhãn.

```figure
sentiment-logits
```

## Xây Dựng

### Bước 1: một mini-dataset thực tế

```python
POSITIVE = [
    "absolutely loved this movie",
    "beautiful cinematography and a great story",
    "one of the best films of the year",
    "brilliant acting from the lead",
    "heartwarming and funny",
]

NEGATIVE = [
    "boring and far too long",
    "not worth your time",
    "the plot made no sense",
    "terrible acting, awful script",
    "i want my two hours back",
]
```

Cố tình để nhỏ. Công việc thực tế dùng đến hàng chục nghìn ví dụ (IMDb, SST-2, Yelp polarity). Toán học thì y hệt.

### Bước 2: multinomial Naive Bayes từ đầu

```python
import math
from collections import Counter


def train_nb(docs_by_class, vocab, alpha=1.0):
    class_priors = {}
    class_word_probs = {}
    total_docs = sum(len(d) for d in docs_by_class.values())

    for cls, docs in docs_by_class.items():
        class_priors[cls] = len(docs) / total_docs
        counts = Counter()
        for doc in docs:
            for token in doc:
                counts[token] += 1
        total = sum(counts.values()) + alpha * len(vocab)
        class_word_probs[cls] = {
            w: (counts[w] + alpha) / total for w in vocab
        }
    return class_priors, class_word_probs


def predict_nb(doc, class_priors, class_word_probs):
    scores = {}
    for cls in class_priors:
        s = math.log(class_priors[cls])
        for token in doc:
            if token in class_word_probs[cls]:
                s += math.log(class_word_probs[cls][token])
        scores[cls] = s
    return max(scores, key=scores.get)
```

Additive smoothing (alpha=1.0) chính là Laplace smoothing. Nếu không có nó, một từ chưa từng xuất hiện trong một class sẽ có xác suất bằng không và log sẽ nổ (explode). `alpha=0.01` phổ biến hơn trong thực tế. `alpha=1.0` là giá trị mặc định dùng để giảng dạy.

### Bước 3: logistic regression từ đầu

```python
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def train_lr(X, y, epochs=500, lr=0.05, l2=0.01):
    n_features = X.shape[1]
    w = np.zeros(n_features)
    b = 0.0
    for _ in range(epochs):
        logits = X @ w + b
        preds = sigmoid(logits)
        err = preds - y
        grad_w = X.T @ err / len(y) + l2 * w
        grad_b = err.mean()
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def predict_lr(X, w, b):
    return (sigmoid(X @ w + b) >= 0.5).astype(int)
```

L2 regularization quan trọng ở đây. Feature văn bản vốn thưa (sparse); nếu không có L2, mô hình sẽ học thuộc lòng (memorize) các ví dụ training. Bắt đầu với `0.01` rồi tinh chỉnh.

### Bước 4: xử lý negation (kiểu lỗi thường gặp)

Xét "not good" và "not bad". Một BoW classifier thấy `{not, good}` và `{not, bad}` rồi học theo bên nào xuất hiện nhiều hơn trong training. Một bigram classifier thấy `not_good` và `not_bad` và học chúng như hai feature riêng biệt. Thường thì như vậy là đủ.

Một cách sửa thô hơn, dùng khi bạn không có bigram: **negation scoping**. Thêm tiền tố `NOT_` vào các token đứng sau một từ phủ định, cho tới dấu câu tiếp theo.

```python
NEGATION_WORDS = {"not", "no", "never", "nor", "none", "nothing", "neither"}
NEGATION_TERMINATORS = {".", "!", "?", ",", ";"}


def apply_negation(tokens):
    out = []
    negate = False
    for token in tokens:
        if token in NEGATION_TERMINATORS:
            negate = False
            out.append(token)
            continue
        if token in NEGATION_WORDS:
            negate = True
            out.append(token)
            continue
        out.append(f"NOT_{token}" if negate else token)
    return out
```

```python
>>> apply_negation(["not", "good", "at", "all", ".", "but", "funny"])
['not', 'NOT_good', 'NOT_at', 'NOT_all', '.', 'but', 'funny']
```

Giờ `good` và `NOT_good` là hai feature khác nhau. Classifier có thể gán cho chúng weight trái ngược nhau. Chỉ ba dòng tiền xử lý (preprocessing), nhưng độ chính xác tăng lên rõ rệt trên các benchmark sentiment.

### Bước 5: các metric đánh giá quan trọng

Chỉ dùng accuracy thôi thì dễ gây hiểu lầm nếu các class mất cân bằng (imbalanced). Các corpus sentiment thực tế thường có 70-80% tích cực hoặc 70-80% tiêu cực; một classifier chỉ đoán theo class đa số (constant-majority) đạt 80% accuracy mà vô dụng. Hãy báo cáo tất cả các mục sau:

- **Precision và recall theo từng class.** Một cặp cho mỗi class. Macro-average (lấy trung bình không trọng số) chúng lại để có một con số duy nhất tôn trọng sự cân bằng giữa các class.
- **Macro-F1 (metric chính cho dữ liệu mất cân bằng).** Trung bình của các điểm F1 theo từng class, có trọng số bằng nhau. Dùng cái này thay cho accuracy khi các class mất cân bằng.
- **Weighted-F1 (phương án thay thế).** Giống macro nhưng có trọng số theo tần suất class. Báo cáo cùng với macro-F1 khi bản thân sự mất cân bằng có ý nghĩa kinh doanh (business meaning).
- **Confusion matrix.** Số đếm thô (raw counts). Luôn kiểm tra trước khi tin vào bất kỳ metric dạng số vô hướng (scalar) nào; nó cho thấy cặp class nào bị mô hình nhầm lẫn.
- **Mẫu lỗi theo từng class.** Lấy 5 dự đoán sai cho mỗi class. Đọc chúng. Không gì thay thế được việc đọc các lỗi thực tế.

Với dữ liệu mất cân bằng nghiêm trọng (tỷ lệ > 95-5), hãy báo cáo **AUROC** và **AUPRC** thay vì accuracy. AUPRC nhạy hơn với minority class (class thiểu số), đây thường là thứ bạn thực sự quan tâm (spam, gian lận, sentiment hiếm gặp).

**Lỗi thường gặp cần tránh.** Báo cáo micro-F1 thay vì macro-F1 trên dữ liệu mất cân bằng cho ra một con số trông có vẻ cao vì nó bị chi phối bởi majority class. Macro-F1 buộc bạn phải thấy được hiệu năng trên minority class.

```python
def evaluate(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
```

## Ứng Dụng

scikit-learn làm được điều này trong sáu dòng, và làm đúng.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words=None)),
    ("clf", LogisticRegression(C=1.0, max_iter=1000)),
])
pipe.fit(X_train, y_train)
print(pipe.score(X_test, y_test))
```

Có ba điều cần chú ý. `stop_words=None` giữ lại các từ phủ định (negations). `ngram_range=(1, 2)` thêm bigram để `not_good` trở thành một feature. `sublinear_tf=True` giảm bớt ảnh hưởng của các từ lặp lại nhiều lần. Ba flag này chính là khác biệt giữa một baseline đạt 75% accuracy và một baseline đạt 85% accuracy trên SST-2.

### Khi nào nên dùng transformer

- Phát hiện sarcasm (mỉa mai). Các mô hình cổ điển thất bại ở đây. Chấm hết.
- Các review dài mà sentiment thay đổi giữa chừng văn bản.
- Aspect-based sentiment (sentiment theo khía cạnh). "Camera was great but battery was terrible." (Camera tốt nhưng pin thì tệ.) Bạn cần gán sentiment cho từng khía cạnh cụ thể. Chỉ transformer hoặc các mô hình structured output mới làm được.
- Ngôn ngữ không phải tiếng Anh, ít tài nguyên (low-resource). Multilingual BERT cho bạn một zero-shot baseline miễn phí.

Nếu bạn cần bất kỳ điều nào ở trên, hãy nhảy thẳng đến phase 7 (transformers deep dive). Nếu không, Naive Bayes hoặc logistic regression trên TF-IDF kèm bigram và xử lý negation chính là baseline production năm 2026 của bạn.

### Cái bẫy reproducibility (một lần nữa)

Retrain lại các mô hình sentiment là chuyện thường ngày. Nhưng re-evaluate (đánh giá lại) chúng thì không. Các con số accuracy được báo cáo trong paper dùng các split cụ thể, tiền xử lý cụ thể, tokenizer cụ thể. Nếu bạn so sánh mô hình mới của mình với một baseline mà không dùng cùng một pipeline y hệt, bạn sẽ nhận được những khác biệt (delta) gây hiểu lầm. Luôn tạo lại baseline trên pipeline của chính bạn, không phải dùng con số của paper.

## Triển Khai

Lưu thành `outputs/prompt-sentiment-baseline.md`:

```markdown
---
name: sentiment-baseline
description: Design a sentiment analysis baseline for a new dataset.
phase: 5
lesson: 05
---

Given a dataset description (domain, language, size, label granularity, latency budget), you output:

1. Feature extraction recipe. Specify tokenizer, n-gram range, stopword policy (usually keep), negation handling (scoped prefix or bigrams).
2. Classifier. Naive Bayes for baseline, logistic regression for production, transformer only if the domain needs sarcasm / aspects / cross-lingual.
3. Evaluation plan. Report precision, recall, F1, confusion matrix, and per-class error samples (not just scalars).
4. One failure mode to monitor post-deployment. Domain drift and sarcasm are the top two.

Refuse to recommend dropping stopwords for sentiment tasks. Refuse to report accuracy as the sole metric when classes are imbalanced (e.g., 90% positive). Flag subword-rich languages as needing FastText or transformer embeddings over word-level TF-IDF.
```

## Bài Tập

1. **Dễ.** Thêm `apply_negation` như một bước tiền xử lý trong pipeline của scikit-learn và đo mức thay đổi F1 trên một sentiment dataset nhỏ.
2. **Trung bình.** Cài đặt class-weighted logistic regression (truyền `class_weight="balanced"` cho scikit-learn, hoặc tự suy ra gradient). Đo tác động của nó trên một trường hợp mất cân bằng class tổng hợp (synthetic) tỷ lệ 90-10.
3. **Khó.** Xây dựng một bộ phát hiện sarcasm bằng cách train một classifier thứ hai trên phần dư (residuals) của mô hình sentiment. Ghi lại thiết lập thí nghiệm của bạn. Cảnh báo người đọc khi accuracy của bạn thấp hơn mức ngẫu nhiên (chance-level của sarcasm 2 class là khoảng 50%, và hầu hết các lần thử đầu tiên đều rơi vào mức đó).

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| Polarity | Tích cực hay tiêu cực | Nhãn nhị phân; đôi khi mở rộng thành trung tính hoặc chi tiết hơn (thang 5 sao). |
| Aspect-based sentiment | Sentiment theo từng khía cạnh | Gán sentiment cho các thực thể hoặc thuộc tính cụ thể được nhắc đến trong văn bản. |
| Negation scoping | Đảo ngược các token lân cận | Thêm tiền tố `NOT_` vào các token sau "not" cho tới dấu câu. |
| Laplace smoothing | Cộng thêm 1 vào số đếm | Ngăn các feature có xác suất bằng không trong Naive Bayes. |
| L2 regularization | Thu nhỏ weight | Cộng thêm `lambda * sum(w^2)` vào loss. Thiết yếu với các feature văn bản thưa. |

## Đọc Thêm

- [Pang and Lee (2008). Opinion Mining and Sentiment Analysis](https://www.cs.cornell.edu/home/llee/opinion-mining-sentiment-analysis-survey.html), bài khảo sát (survey) nền tảng. Dài, nhưng bốn phần đầu bao quát toàn bộ phần cổ điển.
- [Wang and Manning (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification](https://aclanthology.org/P12-2018/), bài paper cho thấy bigram kết hợp Naive Bayes rất khó vượt qua trên văn bản ngắn.
- [scikit-learn text feature extraction docs](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction), tài liệu tham khảo cho `CountVectorizer`, `TfidfVectorizer`, và mọi tham số bạn sẽ cần tinh chỉnh.
