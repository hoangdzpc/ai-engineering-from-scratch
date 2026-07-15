# Naive Bayes

> Giả định "naive" (ngây thơ) là sai, vậy mà nó vẫn hoạt động tốt. Đó chính là vẻ đẹp của nó.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 2, Lesson 01-07 (classification, định lý Bayes)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Cài đặt Multinomial Naive Bayes từ đầu với Laplace smoothing cho bài toán text classification
- Giải thích tại sao giả định độc lập (independence assumption) tuy sai về mặt toán học nhưng vẫn cho ra thứ hạng lớp (class ranking) đúng trong thực tế
- So sánh các biến thể Multinomial, Bernoulli và Gaussian Naive Bayes, chọn đúng biến thể cho từng loại feature
- Đánh giá Naive Bayes so với logistic regression trên dữ liệu sparse nhiều chiều, giải thích đánh đổi bias-variance đang diễn ra

## Vấn đề

Bạn cần phân loại văn bản. Email vào spam hoặc không phải spam. Đánh giá của khách hàng thành tích cực hoặc tiêu cực. Ticket hỗ trợ vào các danh mục. Bạn có hàng nghìn feature (mỗi từ một feature) và dữ liệu huấn luyện hạn chế.

Hầu hết các classifier đều "nghẹt" ở đây. Logistic regression cần đủ mẫu để ước lượng hàng nghìn trọng số một cách đáng tin cậy. Decision tree chia tách theo từng từ một và overfit rất nặng. KNN trong không gian 10.000 chiều gần như vô nghĩa vì mọi điểm đều cách đều mọi điểm khác.

Naive Bayes xử lý tốt trường hợp này. Nó đưa ra một giả định sai về mặt toán học (rằng mỗi feature độc lập với mọi feature khác khi biết class), vậy mà nó vẫn vượt trội hơn các model "thông minh hơn" trong text classification, đặc biệt với tập huấn luyện nhỏ. Nó huấn luyện chỉ trong một lượt duyệt qua dữ liệu. Nó mở rộng tốt tới hàng triệu feature. Nó cho ra các ước lượng xác suất (dù thường bị hiệu chỉnh kém do giả định độc lập).

Hiểu tại sao một giả định sai lại dẫn tới dự đoán tốt sẽ dạy bạn một điều nền tảng về machine learning: model tốt nhất không phải là model đúng nhất, mà là model có đánh đổi bias-variance tốt nhất cho dữ liệu của bạn.

## Khái niệm

### Định lý Bayes (ôn nhanh)

Định lý Bayes đảo ngược xác suất có điều kiện:

```
P(class | features) = P(features | class) * P(class) / P(features)
```

Chúng ta muốn tính `P(class | features)`, tức xác suất một văn bản thuộc về một class dựa trên các từ trong đó. Ta có thể tính điều này từ:
- `P(features | class)`, khả năng (likelihood) xuất hiện các từ này trong văn bản thuộc class đó
- `P(class)`, xác suất tiên nghiệm (prior) của class (spam phổ biến tới mức nào nói chung?)
- `P(features)`, bằng chứng (evidence), giống nhau cho mọi class, nên có thể bỏ qua khi so sánh

Class có `P(class | features)` cao nhất sẽ thắng.

### Giả định độc lập naive

Tính chính xác `P(features | class)` đòi hỏi ước lượng xác suất đồng thời (joint probability) của tất cả feature cùng lúc. Với vocabulary 10.000 từ, bạn sẽ cần ước lượng một phân phối trên 2^10.000 tổ hợp có thể xảy ra. Bất khả thi.

Giả định naive: mọi feature độc lập có điều kiện khi biết class.

```
P(w1, w2, ..., wn | class) = P(w1 | class) * P(w2 | class) * ... * P(wn | class)
```

Thay vì một phân phối đồng thời bất khả thi, bạn chỉ cần ước lượng n phân phối đơn giản cho từng feature riêng lẻ. Mỗi phân phối chỉ cần một phép đếm.

Giả định này rõ ràng là sai. Hai từ "machine" và "learning" không hề độc lập trong bất kỳ văn bản nào. Nhưng classifier không cần các ước lượng xác suất chính xác. Nó cần thứ hạng đúng, tức class nào có xác suất cao nhất. Giả định độc lập gây ra sai số hệ thống, nhưng những sai số đó ảnh hưởng tới mọi class theo cách tương tự nhau, nên thứ hạng vẫn giữ đúng.

### Tại sao nó vẫn hoạt động

Ba lý do:

1. **Ưu tiên thứ hạng hơn hiệu chỉnh (ranking over calibration).** Classification chỉ cần class xếp hạng cao nhất là đúng. Kể cả khi P(spam) = 0,99999 trong khi xác suất thật là 0,7, classifier vẫn chọn đúng spam. Chúng ta không cần xác suất chính xác. Chúng ta cần đúng "người thắng cuộc".

2. **Bias cao, variance thấp.** Giả định độc lập là một prior mạnh. Nó ràng buộc model rất chặt, nhờ đó ngăn overfitting. Với dữ liệu huấn luyện hạn chế, một model hơi sai nhưng ổn định sẽ thắng một model đúng về lý thuyết nhưng cực kỳ bất ổn. Đây chính là đánh đổi bias-variance đang phát huy tác dụng.

3. **Sự dư thừa của feature tự triệt tiêu nhau.** Các feature có tương quan cung cấp bằng chứng dư thừa. Classifier đếm bằng chứng này hai lần, nhưng nó cũng đếm hai lần cho class đúng. Nếu "machine" và "learning" luôn xuất hiện cùng nhau, cả hai đều cung cấp bằng chứng cho class "tech". NB đếm chúng hai lần, nhưng đếm hai lần cho đúng class.

Lý do thứ tư, mang tính thực tiễn: Naive Bayes cực kỳ nhanh. Huấn luyện chỉ là một lượt duyệt dữ liệu để đếm tần suất. Dự đoán là một phép nhân ma trận. Bạn có thể huấn luyện trên một triệu văn bản chỉ trong vài giây. Tốc độ này cho phép bạn lặp nhanh hơn, thử nhiều tập feature hơn, và chạy nhiều thí nghiệm hơn so với các model chậm hơn.

### Toán học, từng bước một

Hãy đi qua một ví dụ cụ thể. Giả sử chúng ta có hai class: spam và không phải spam. Vocabulary có ba từ: "free", "money", "meeting".

Dữ liệu huấn luyện:
- Email spam nhắc đến "free" 80 lần, "money" 60 lần, "meeting" 10 lần (tổng 150 từ)
- Email không phải spam nhắc đến "free" 5 lần, "money" 10 lần, "meeting" 100 lần (tổng 115 từ)
- 40% email là spam, 60% không phải spam

Với Laplace smoothing (alpha=1):

```
P(free | spam)    = (80 + 1) / (150 + 3) = 81/153 = 0.529
P(money | spam)   = (60 + 1) / (150 + 3) = 61/153 = 0.399
P(meeting | spam) = (10 + 1) / (150 + 3) = 11/153 = 0.072

P(free | not-spam)    = (5 + 1) / (115 + 3) = 6/118 = 0.051
P(money | not-spam)   = (10 + 1) / (115 + 3) = 11/118 = 0.093
P(meeting | not-spam) = (100 + 1) / (115 + 3) = 101/118 = 0.856
```

Một email mới chứa: "free" (2 lần), "money" (1 lần), "meeting" (0 lần).

```
log P(spam | email) = log(0.4) + 2*log(0.529) + 1*log(0.399) + 0*log(0.072)
                    = -0.916 + 2*(-0.637) + (-0.919) + 0
                    = -3.109

log P(not-spam | email) = log(0.6) + 2*log(0.051) + 1*log(0.093) + 0*log(0.856)
                        = -0.511 + 2*(-2.976) + (-2.375) + 0
                        = -8.838
```

Spam thắng với khoảng cách lớn. Từ "free" xuất hiện hai lần là bằng chứng mạnh cho spam. Lưu ý rằng "meeting" không xuất hiện đóng góp bằng 0 vào cả hai tổng log (0 * log(P)), trong Multinomial NB, các từ vắng mặt không có ảnh hưởng gì. Chính Bernoulli NB mới là biến thể mô hình hóa rõ ràng sự vắng mặt của từ.

### Ba biến thể

Naive Bayes có ba phiên bản. Mỗi phiên bản mô hình hóa `P(feature | class)` theo cách khác nhau.

#### Multinomial Naive Bayes

Mô hình hóa mỗi feature dưới dạng một phép đếm (count). Phù hợp nhất cho dữ liệu văn bản, nơi feature là tần suất từ hoặc giá trị TF-IDF.

```
P(word_i | class) = (count of word_i in class + alpha) / (total words in class + alpha * vocab_size)
```

`alpha` là Laplace smoothing (giải thích bên dưới). Biến thể này là "con ngựa thồ" cho text classification.

#### Gaussian Naive Bayes

Mô hình hóa mỗi feature như một phân phối chuẩn (normal distribution). Phù hợp nhất cho các feature liên tục.

```
P(x_i | class) = (1 / sqrt(2 * pi * var)) * exp(-(x_i - mean)^2 / (2 * var))
```

Mỗi class có mean và variance riêng cho từng feature. Cách này hoạt động tốt khi feature thực sự tuân theo đường cong chuông (bell curve) bên trong mỗi class.

#### Bernoulli Naive Bayes

Mô hình hóa mỗi feature dưới dạng nhị phân (có mặt hoặc vắng mặt). Phù hợp nhất cho văn bản ngắn hoặc vector feature nhị phân.

```
P(word_i | class) = (docs in class containing word_i + alpha) / (total docs in class + 2 * alpha)
```

Khác với Multinomial, Bernoulli phạt rõ ràng việc một từ vắng mặt. Nếu "free" thường xuất hiện trong spam nhưng lại vắng mặt trong email này, Bernoulli tính đó là bằng chứng chống lại spam.

### Khi nào dùng biến thể nào

| Biến thể | Loại feature | Phù hợp nhất cho | Ví dụ |
|---------|-------------|----------|---------|
| Multinomial | Counts hoặc frequencies | Text classification, bag-of-words | Email spam, phân loại chủ đề |
| Gaussian | Giá trị liên tục | Dữ liệu dạng bảng với feature gần chuẩn | Phân loại Iris, dữ liệu cảm biến |
| Bernoulli | Nhị phân (0/1) | Văn bản ngắn, vector feature nhị phân | SMS spam, feature dạng có/không |

### Laplace Smoothing

Điều gì xảy ra khi một từ xuất hiện trong dữ liệu test nhưng chưa từng xuất hiện trong dữ liệu huấn luyện cho một class cụ thể?

Không có smoothing: `P(word | class) = 0/N = 0`. Một số 0 nhân vào toàn bộ tích số khiến `P(class | features) = 0`, bất kể mọi bằng chứng khác. Một từ chưa từng thấy có thể phá hủy toàn bộ dự đoán, dù có bao nhiêu bằng chứng khác ủng hộ.

Laplace smoothing cộng thêm một lượng nhỏ `alpha` (thường là 1) vào mỗi phép đếm feature:

```
P(word_i | class) = (count(word_i, class) + alpha) / (total_words_in_class + alpha * vocab_size)
```

Với alpha=1, mọi từ đều nhận được ít nhất một xác suất rất nhỏ. Từ "discombobulate" xuất hiện trong một email test không còn giết chết xác suất spam nữa. Smoothing có một cách diễn giải Bayesian: nó tương đương với việc đặt một Dirichlet prior đồng nhất lên các phân phối từ.

Alpha cao hơn nghĩa là smoothing mạnh hơn (phân phối đồng nhất hơn). Alpha thấp hơn nghĩa là model tin tưởng dữ liệu nhiều hơn. Alpha là một hyperparameter bạn cần tune.

Ảnh hưởng của alpha:

| Alpha | Ảnh hưởng | Khi nào dùng |
|-------|--------|-------------|
| 0.001 | Gần như không smoothing, tin tưởng dữ liệu | Tập huấn luyện rất lớn, không mong đợi feature chưa từng thấy |
| 0.1 | Smoothing nhẹ | Tập huấn luyện lớn |
| 1.0 | Laplace smoothing chuẩn | Điểm khởi đầu mặc định |
| 10.0 | Smoothing mạnh, làm phẳng phân phối | Tập huấn luyện rất nhỏ, dự kiến nhiều feature chưa từng thấy |

### Tính toán trong không gian log

Nhân hàng trăm xác suất (mỗi giá trị nhỏ hơn 1) gây ra tràn số dưới (floating-point underflow). Tích số trở thành 0 trong floating point dù giá trị thật là một số dương rất nhỏ.

Giải pháp: làm việc trong không gian log. Thay vì nhân các xác suất, ta cộng logarit của chúng:

```
log P(class | x1, x2, ..., xn) = log P(class) + sum_i log P(xi | class)
```

Điều này biến việc dự đoán thành một phép nhân vô hướng (dot product):

```
log_scores = X @ log_feature_probs.T + log_class_priors
prediction = argmax(log_scores)
```

Phép nhân ma trận. Đó là lý do vì sao dự đoán của Naive Bayes nhanh đến vậy, nó chính là phép toán tương tự như một linear model một lớp.

### Naive Bayes so với Logistic Regression

Cả hai đều là linear classifier cho văn bản. Khác biệt nằm ở những gì chúng mô hình hóa.

| Khía cạnh | Naive Bayes | Logistic Regression |
|--------|------------|-------------------|
| Loại | Generative (mô hình hóa P(X\|Y)) | Discriminative (mô hình hóa P(Y\|X)) |
| Huấn luyện | Đếm tần suất | Tối ưu hóa hàm loss |
| Dữ liệu nhỏ | Tốt hơn (prior mạnh giúp ích) | Kém hơn (không đủ để ước lượng trọng số) |
| Dữ liệu lớn | Kém hơn (giả định sai gây hại) | Tốt hơn (ranh giới linh hoạt) |
| Feature | Giả định độc lập | Xử lý được tương quan |
| Tốc độ | Một lượt duyệt, rất nhanh | Tối ưu hóa lặp (iterative) |
| Hiệu chỉnh (calibration) | Xác suất kém | Xác suất tốt hơn |

Quy tắc kinh nghiệm: bắt đầu với Naive Bayes. Nếu bạn có đủ dữ liệu và NB đã "chững lại" (plateau), hãy chuyển sang logistic regression.

### Pipeline phân loại

```mermaid
flowchart LR
    A[Raw Text] --> B[Tokenize]
    B --> C[Build Vocabulary]
    C --> D[Count Word Frequencies]
    D --> E[Apply Smoothing]
    E --> F[Compute Log Probabilities]
    F --> G[Predict: argmax P class given words]

    style A fill:#f9f,stroke:#333
    style G fill:#9f9,stroke:#333
```

Trong thực tế, chúng ta làm việc trong không gian log để tránh tràn số dưới floating-point. Thay vì nhân nhiều xác suất nhỏ, ta cộng logarit của chúng:

```
log P(class | features) = log P(class) + sum_i log P(feature_i | class)
```

```figure
naive-bayes
```

## Build It

Code trong `code/naive_bayes.py` cài đặt cả MultinomialNB và GaussianNB từ đầu.

### MultinomialNB

Cài đặt từ đầu:

1. **fit(X, y)**: Với mỗi class, đếm tần suất của từng feature. Thêm Laplace smoothing. Tính log probability. Lưu class prior (log của tần suất class).

2. **predict_log_proba(X)**: Với mỗi sample, tính log P(class) + tổng log P(feature_i | class) cho tất cả class. Đây là một phép nhân ma trận: X @ log_probs.T + log_priors.

3. **predict(X)**: Trả về class có log probability cao nhất.

```python
class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        classes = np.unique(y)
        n_classes = len(classes)
        n_features = X.shape[1]

        self.classes_ = classes
        self.class_log_prior_ = np.zeros(n_classes)
        self.feature_log_prob_ = np.zeros((n_classes, n_features))

        for i, c in enumerate(classes):
            X_c = X[y == c]
            self.class_log_prior_[i] = np.log(X_c.shape[0] / X.shape[0])
            counts = X_c.sum(axis=0) + self.alpha
            self.feature_log_prob_[i] = np.log(counts / counts.sum())

        return self
```

Điểm mấu chốt: sau khi fit, dự đoán chỉ đơn giản là phép nhân ma trận cộng thêm một bias. Đây là lý do vì sao Naive Bayes nhanh đến vậy.

### GaussianNB

Với các feature liên tục, chúng ta ước lượng mean và variance cho mỗi class, mỗi feature:

```python
class GaussianNB:
    def __init__(self):
        pass

    def fit(self, X, y):
        classes = np.unique(y)
        self.classes_ = classes
        self.means_ = np.zeros((len(classes), X.shape[1]))
        self.vars_ = np.zeros((len(classes), X.shape[1]))
        self.priors_ = np.zeros(len(classes))

        for i, c in enumerate(classes):
            X_c = X[y == c]
            self.means_[i] = X_c.mean(axis=0)
            self.vars_[i] = X_c.var(axis=0) + 1e-9
            self.priors_[i] = X_c.shape[0] / X.shape[0]

        return self
```

Dự đoán sử dụng Gaussian PDF cho từng feature, nhân với nhau qua các feature (được cộng lại trong không gian log).

### Demo: Phân loại văn bản

Code tạo dữ liệu bag-of-words tổng hợp mô phỏng hai class (bài viết tech so với bài viết thể thao). Mỗi class có một phân phối tần suất từ khác nhau. MultinomialNB phân loại chúng dựa trên word count.

Dữ liệu tổng hợp hoạt động như sau: chúng ta tạo 200 "từ" (cột feature). Từ 0-39 có tần suất cao trong bài tech và thấp trong bài thể thao. Từ 80-119 có tần suất cao trong bài thể thao và thấp trong bài tech. Từ 40-79 có tần suất trung bình ở cả hai. Điều này tạo ra một kịch bản thực tế, trong đó một số từ là chỉ báo class mạnh còn số khác chỉ là nhiễu.

### Demo: Feature liên tục

Code tạo dữ liệu kiểu Iris (3 class, 4 feature, các cụm Gaussian). GaussianNB phân loại dựa trên mean và variance riêng của từng class. Mỗi class có một tâm khác nhau (mean vector) và độ phân tán khác nhau (variance), mô phỏng dữ liệu thực tế nơi các phép đo khác nhau một cách có hệ thống giữa các danh mục.

Code cũng minh họa thêm:
- **So sánh smoothing:** Huấn luyện MultinomialNB với các giá trị alpha khác nhau để cho thấy ảnh hưởng của độ mạnh smoothing lên accuracy.
- **Thí nghiệm kích thước tập huấn luyện:** Accuracy của NB cải thiện thế nào khi dữ liệu huấn luyện tăng từ 20 lên 1600 sample. NB đạt accuracy khá tốt ngay cả với rất ít sample, đây chính là lợi thế chính của nó.
- **Ma trận nhầm lẫn (confusion matrix):** Precision, recall và F1 score cho từng class để cho thấy NB mắc lỗi ở đâu.

### Tốc độ dự đoán

Dự đoán của Naive Bayes là một phép nhân ma trận. Với n sample có d feature và k class:
- MultinomialNB: một phép nhân ma trận (n x d) @ (d x k) = O(n * d * k)
- GaussianNB: n * k phép tính Gaussian PDF, mỗi phép trên d feature = O(n * d * k)

Cả hai đều tuyến tính theo mọi chiều. So sánh điều này với KNN (đòi hỏi tính khoảng cách tới toàn bộ điểm huấn luyện) hoặc SVM với RBF kernel (đòi hỏi tính kernel với toàn bộ support vector). NB nhanh hơn hàng bậc độ lớn tại thời điểm dự đoán.

## Use It

Với sklearn, cả hai biến thể chỉ cần một dòng code:

```python
from sklearn.naive_bayes import GaussianNB, MultinomialNB

gnb = GaussianNB()
gnb.fit(X_train, y_train)
print(f"GaussianNB accuracy: {gnb.score(X_test, y_test):.3f}")

mnb = MultinomialNB(alpha=1.0)
mnb.fit(X_train_counts, y_train)
print(f"MultinomialNB accuracy: {mnb.score(X_test_counts, y_test):.3f}")
```

Cho text classification với sklearn:

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

text_clf = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB(alpha=1.0)),
])

text_clf.fit(train_texts, train_labels)
accuracy = text_clf.score(test_texts, test_labels)
```

Code trong `naive_bayes.py` so sánh các cài đặt từ đầu với sklearn trên cùng dữ liệu để xác minh tính đúng đắn.

### TF-IDF kết hợp Naive Bayes

Word count thô cho mỗi từ trọng số bằng nhau theo mỗi lần xuất hiện. Nhưng các từ phổ biến như "the" và "is" xuất hiện thường xuyên ở mọi class, chúng không mang thông tin gì cả. TF-IDF (Term Frequency, Inverse Document Frequency) giảm trọng số các từ phổ biến và tăng trọng số các từ hiếm, có tính phân biệt cao.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

text_clf = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB(alpha=0.1)),
])
```

Giá trị TF-IDF luôn không âm, nên có thể dùng với MultinomialNB. Kết hợp TF-IDF cùng MultinomialNB là một trong những baseline mạnh nhất cho text classification. Nó thường vượt qua các model phức tạp hơn trên các dataset có ít hơn 10.000 sample huấn luyện.

### BernoulliNB cho văn bản ngắn

Với văn bản ngắn (tweet, SMS, tin nhắn chat), BernoulliNB có thể vượt trội hơn MultinomialNB. Văn bản ngắn có word count thấp, nên thông tin tần suất mà MultinomialNB dựa vào bị nhiễu. BernoulliNB chỉ quan tâm đến việc có mặt hay vắng mặt, điều này đáng tin cậy hơn với văn bản ngắn.

```python
from sklearn.naive_bayes import BernoulliNB
from sklearn.feature_extraction.text import CountVectorizer

text_clf = Pipeline([
    ("vectorizer", CountVectorizer(binary=True)),
    ("classifier", BernoulliNB(alpha=1.0)),
])
```

Cờ `binary=True` trong CountVectorizer chuyển mọi count thành 0/1. Nếu không có nó, BernoulliNB vẫn hoạt động nhưng đang nhận vào count, thứ mà nó không được thiết kế để xử lý.

### Hiệu chỉnh xác suất của NB

Xác suất của NB thường bị hiệu chỉnh kém. Khi NB nói P(spam) = 0,95, xác suất thật có thể chỉ là 0,7. Nếu bạn cần các ước lượng xác suất đáng tin cậy (ví dụ để đặt ngưỡng hoặc kết hợp với model khác), hãy dùng CalibratedClassifierCV của sklearn:

```python
from sklearn.calibration import CalibratedClassifierCV

calibrated_nb = CalibratedClassifierCV(MultinomialNB(), cv=5, method="sigmoid")
calibrated_nb.fit(X_train, y_train)
proba = calibrated_nb.predict_proba(X_test)
```

Cách này fit một logistic regression lên trên các điểm số thô của NB bằng cross-validation. Xác suất kết quả gần với tần suất class thật hơn nhiều.

### Những cái bẫy thường gặp

1. **Giá trị feature âm.** MultinomialNB yêu cầu feature không âm. Nếu bạn có giá trị âm (như TF-IDF với một số cấu hình nhất định hoặc feature đã chuẩn hóa), hãy dùng GaussianNB thay thế, hoặc dịch chuyển feature để chúng dương.

2. **Feature có variance bằng 0.** GaussianNB chia cho variance. Nếu một feature có variance bằng 0 với một class (tất cả giá trị giống hệt nhau), phép tính xác suất sẽ hỏng. Code thêm một số hạng smoothing nhỏ (1e-9) vào mọi variance để tránh điều này.

3. **Mất cân bằng class (class imbalance).** Nếu 99% email không phải spam, prior P(not-spam) = 0,99 mạnh đến mức lấn át bằng chứng likelihood. Bạn có thể đặt class prior thủ công hoặc dùng tham số class_prior trong sklearn.

4. **Chuẩn hóa feature (feature scaling).** MultinomialNB không cần scaling (nó làm việc trên count). GaussianNB cũng không cần scaling (nó ước lượng thống kê theo từng feature). Đây là một lợi thế so với logistic regression và SVM, vốn nhạy cảm với thang đo feature.

## Ship It

Bài học này tạo ra:
- `outputs/skill-naive-bayes-chooser.md`, một decision skill để chọn đúng biến thể NB
- `code/naive_bayes.py`, MultinomialNB và GaussianNB cài đặt từ đầu, kèm so sánh với sklearn

### Khi nào Naive Bayes thất bại

NB thất bại khi giả định độc lập gây ra thứ hạng sai (chứ không chỉ xác suất sai). Điều này xảy ra khi:

1. **Tương tác feature mạnh.** Nếu class phụ thuộc vào tổ hợp của hai feature nhưng không phụ thuộc vào từng feature riêng lẻ (các pattern kiểu XOR), NB sẽ bỏ lỡ hoàn toàn. Mỗi feature riêng lẻ không cung cấp bằng chứng nào, và NB không thể kết hợp chúng theo cách phi tuyến.

2. **Các feature tương quan cao với bằng chứng đối lập.** Nếu feature A nói "spam" và feature B nói "not-spam", nhưng A và B tương quan hoàn hảo (chúng luôn đồng thuận trong thực tế), NB sẽ thấy bằng chứng mâu thuẫn ở nơi không hề có mâu thuẫn.

3. **Tập huấn luyện rất lớn.** Với đủ dữ liệu, các model discriminative như logistic regression sẽ học được ranh giới quyết định thật và vượt trội hơn NB. Giả định độc lập từng giúp ích khi dữ liệu nhỏ giờ lại kìm hãm model.

Trong thực tế, các trường hợp thất bại này hiếm khi xảy ra với text classification. Feature văn bản rất nhiều, mỗi feature yếu, và sai số của giả định độc lập có xu hướng tự triệt tiêu nhau. Với dữ liệu dạng bảng có ít feature tương quan mạnh, hãy cân nhắc logistic regression hoặc các model dựa trên cây (tree-based) trước.

## Bài tập

1. **Thí nghiệm smoothing.** Huấn luyện MultinomialNB trên dữ liệu văn bản với các giá trị alpha là 0,01, 0,1, 1,0, 10,0 và 100,0. Vẽ đồ thị accuracy theo alpha. Hiệu năng đạt đỉnh ở đâu? Tại sao alpha quá cao lại gây hại?

2. **Kiểm tra tính độc lập của feature.** Lấy một dataset văn bản thật. Chọn hai từ rõ ràng có tương quan ("machine" và "learning"). Tính P(word1 | class) * P(word2 | class) và so sánh với P(word1 AND word2 | class). Giả định độc lập sai đến mức nào? Điều đó có ảnh hưởng tới accuracy phân loại không?

3. **Cài đặt Bernoulli.** Mở rộng code với một class BernoulliNB. Chuyển bag-of-words thành nhị phân (có mặt/vắng mặt) và so sánh accuracy với MultinomialNB trên dữ liệu văn bản. Khi nào Bernoulli thắng?

4. **NB so với Logistic Regression.** Huấn luyện cả hai trên dữ liệu văn bản. Bắt đầu với 100 sample huấn luyện và tăng lên 10.000. Vẽ đồ thị accuracy theo kích thước tập huấn luyện cho cả hai. Tại điểm nào Logistic Regression vượt qua Naive Bayes?

5. **Bộ lọc spam.** Xây dựng một spam classifier hoàn chỉnh: tokenize văn bản email thô, xây dựng vocabulary, tạo feature bag-of-words, huấn luyện MultinomialNB, đánh giá bằng precision và recall (không chỉ accuracy, tại sao?).

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Naive Bayes | "Bộ phân loại xác suất đơn giản" | Một classifier áp dụng định lý Bayes với giả định rằng các feature độc lập có điều kiện khi biết class |
| Conditional independence | "Feature không ảnh hưởng lẫn nhau" | P(A, B \| C) = P(A \| C) * P(B \| C), biết B không cho bạn thêm thông tin gì về A một khi đã biết C |
| Laplace smoothing | "Add-one smoothing" | Cộng thêm một lượng đếm nhỏ vào mỗi feature để ngăn xác suất bằng 0 lấn át toàn bộ dự đoán |
| Prior | "Điều bạn tin trước khi thấy dữ liệu" | P(class), xác suất của mỗi class trước khi quan sát bất kỳ feature nào |
| Likelihood | "Dữ liệu khớp tốt tới mức nào" | P(features \| class), xác suất quan sát được các feature này nếu đã biết class |
| Posterior | "Điều bạn tin sau khi thấy dữ liệu" | P(class \| features), xác suất đã cập nhật của class sau khi quan sát các feature |
| Generative model | "Mô hình hóa cách dữ liệu được sinh ra" | Một model học P(X \| Y) và P(Y), sau đó dùng định lý Bayes để suy ra P(Y \| X) |
| Discriminative model | "Mô hình hóa ranh giới quyết định" | Một model học trực tiếp P(Y \| X) mà không mô hình hóa cách X được sinh ra |
| Log probability | "Tránh underflow" | Làm việc với log P thay vì P để ngăn tích của nhiều số nhỏ trở thành 0 trong floating point |

## Đọc thêm

- [scikit-learn Naive Bayes docs](https://scikit-learn.org/stable/modules/naive_bayes.html), cả ba biến thể với chi tiết toán học
- [McCallum and Nigam, A Comparison of Event Models for Naive Bayes Text Classification (1998)](https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf), so sánh kinh điển giữa Multinomial và Bernoulli cho văn bản
- [Rennie et al., Tackling the Poor Assumptions of Naive Bayes Text Classifiers (2003)](https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf), các cải tiến cho NB áp dụng với văn bản
- [Ng and Jordan, On Discriminative vs. Generative Classifiers (2001)](https://ai.stanford.edu/~ang/papers/nips01-discriminativegenerative.pdf), chứng minh NB hội tụ nhanh hơn LR với ít dữ liệu hơn
