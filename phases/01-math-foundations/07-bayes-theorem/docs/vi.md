# Bayes' Theorem

> Probability là chuyện bạn kỳ vọng điều gì. Bayes' theorem là chuyện bạn học được gì.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lesson 06 (Probability Fundamentals)
**Time:** ~75 phút

## Learning Objectives

- Áp dụng Bayes' theorem để tính posterior probability từ prior, likelihood và evidence
- Tự tay xây dựng một Naive Bayes text classifier từ đầu, có Laplace smoothing và tính toán trong log-space
- So sánh MLE và MAP estimation, giải thích vì sao MAP tương ứng với L2 regularization
- Cài đặt sequential Bayesian updating bằng Beta-Binomial conjugate prior cho A/B testing

## The Problem

Một xét nghiệm y tế chính xác 99%. Bạn xét nghiệm ra dương tính. Xác suất bạn thật sự mắc bệnh là bao nhiêu?

Hầu hết mọi người trả lời 99%. Đáp án thật sự phụ thuộc vào việc bệnh đó hiếm tới mức nào. Nếu tỉ lệ mắc bệnh là 1 trên 10.000 người, thì một kết quả dương tính chỉ cho bạn khoảng 1% khả năng bị bệnh thật. 99% còn lại của các kết quả dương tính là báo động giả từ những người khỏe mạnh.

Đây không phải câu hỏi đánh đố. Đó chính là Bayes' theorem. Mọi spam filter, mọi công cụ chẩn đoán y tế, mọi machine learning model lượng hóa uncertainty đều dùng đúng kiểu suy luận này. Bạn bắt đầu với một niềm tin. Bạn thấy bằng chứng. Bạn cập nhật lại niềm tin đó.

Nếu bạn xây dựng hệ thống ML mà không hiểu điều này, bạn sẽ diễn giải sai output của model, đặt threshold sai, và cho ra đời những prediction tự tin quá mức so với thực tế.

## The Concept

### Từ joint probability đến Bayes

Từ Lesson 06 bạn đã biết conditional probability được định nghĩa là:

```
P(A|B) = P(A and B) / P(B)
```

Và một cách đối xứng:

```
P(B|A) = P(A and B) / P(A)
```

Cả hai biểu thức đều có chung tử số: P(A and B). Đặt chúng bằng nhau rồi sắp xếp lại:

```
P(A and B) = P(A|B) * P(B) = P(B|A) * P(A)

Therefore:

P(A|B) = P(B|A) * P(A) / P(B)
```

Đó chính là Bayes' theorem. Bốn đại lượng, một phương trình.

### Bốn thành phần

| Part | Name | What it means |
|------|------|---------------|
| P(A\|B) | Posterior | Niềm tin đã được cập nhật của bạn về A, sau khi thấy bằng chứng B |
| P(B\|A) | Likelihood | Bằng chứng B có khả năng xảy ra tới mức nào nếu A đúng |
| P(A) | Prior | Niềm tin của bạn về A trước khi thấy bất kỳ bằng chứng nào |
| P(B) | Evidence | Tổng xác suất quan sát được B, tính trên mọi khả năng |

Số hạng evidence P(B) đóng vai trò một hệ số chuẩn hóa (normalizer). Bạn có thể khai triển nó bằng law of total probability:

```
P(B) = P(B|A) * P(A) + P(B|not A) * P(not A)
```

### Ví dụ xét nghiệm y tế

Một căn bệnh ảnh hưởng 1 trên 10.000 người. Xét nghiệm chính xác 99% (bắt được 99% người bệnh, cho false positive 1% số lần).

```
P(sick)          = 0.0001     (prior: disease is rare)
P(positive|sick) = 0.99       (likelihood: test catches it)
P(positive|healthy) = 0.01    (false positive rate)

P(positive) = P(positive|sick) * P(sick) + P(positive|healthy) * P(healthy)
            = 0.99 * 0.0001 + 0.01 * 0.9999
            = 0.000099 + 0.009999
            = 0.010098

P(sick|positive) = P(positive|sick) * P(sick) / P(positive)
                 = 0.99 * 0.0001 / 0.010098
                 = 0.0098
                 = 0.98%
```

Chưa tới 1%. Prior chi phối kết quả. Khi một tình trạng hiếm gặp, ngay cả xét nghiệm chính xác cũng chủ yếu cho ra false positive. Đó là lý do bác sĩ luôn yêu cầu xét nghiệm xác nhận lại.

### Ví dụ spam filter

Bạn nhận một email chứa từ "lottery". Đây có phải spam không?

```
P(spam)                = 0.3      (30% of email is spam)
P("lottery"|spam)      = 0.05     (5% of spam emails contain "lottery")
P("lottery"|not spam)  = 0.001    (0.1% of legitimate emails contain "lottery")

P("lottery") = 0.05 * 0.3 + 0.001 * 0.7
             = 0.015 + 0.0007
             = 0.0157

P(spam|"lottery") = 0.05 * 0.3 / 0.0157
                  = 0.955
                  = 95.5%
```

Chỉ một từ đã đẩy xác suất từ 30% lên 95.5%. Một spam filter thực tế áp dụng Bayes trên hàng trăm từ cùng lúc.

### Naive Bayes: giả định independence

Naive Bayes mở rộng ý tưởng trên cho nhiều feature, bằng cách giả định rằng tất cả feature là conditionally independent với nhau khi biết class:

```
P(class | feature_1, feature_2, ..., feature_n)
  = P(class) * P(feature_1|class) * P(feature_2|class) * ... * P(feature_n|class)
    / P(feature_1, feature_2, ..., feature_n)
```

Phần "naive" (ngây thơ) chính là giả định independence này. Trong văn bản, các từ xuất hiện không hề độc lập với nhau ("New" và "York" có tương quan rõ ràng). Nhưng giả định này lại hoạt động tốt đến bất ngờ trong thực tế, vì classifier chỉ cần xếp hạng các class, chứ không cần tạo ra probability được hiệu chỉnh (calibrated) chính xác.

Vì mẫu số giống nhau ở mọi class, bạn có thể bỏ qua nó và chỉ so sánh tử số:

```
score(class) = P(class) * product of P(feature_i | class)
```

Chọn class có score cao nhất.

### Maximum likelihood estimation (MLE)

Làm sao lấy được P(feature|class) từ training data? Đơn giản là đếm.

```
P("free"|spam) = (number of spam emails containing "free") / (total spam emails)
```

Đây chính là MLE: chọn giá trị tham số sao cho dữ liệu quan sát được có khả năng xảy ra cao nhất. Bạn đang tối đa hóa hàm likelihood, và với dữ liệu đếm rời rạc, việc này quy về tần suất tương đối (relative frequency).

Vấn đề: nếu một từ chưa từng xuất hiện trong spam lúc training, MLE sẽ gán cho nó probability bằng 0. Một từ chưa từng thấy có thể làm "chết" toàn bộ phép nhân. Khắc phục bằng Laplace smoothing:

```
P(word|class) = (count(word, class) + 1) / (total_words_in_class + vocabulary_size)
```

Cộng thêm 1 vào mọi count đảm bảo không có probability nào bằng 0.

### Maximum a posteriori (MAP)

MLE hỏi: tham số nào tối đa hóa P(data|parameters)?

MAP hỏi: tham số nào tối đa hóa P(parameters|data)?

Theo Bayes' theorem:

```
P(parameters|data) proportional to P(data|parameters) * P(parameters)
```

MAP thêm vào một prior cho chính các tham số. Nếu bạn tin rằng tham số nên nhỏ, bạn mã hóa niềm tin đó thành một prior phạt các giá trị lớn. Điều này hoàn toàn giống với L2 regularization trong ML. "Ridge" penalty trong ridge regression thực chất chính là một Gaussian prior đặt lên weights.

| Estimation | Optimizes | ML equivalent |
|------------|-----------|---------------|
| MLE | P(data\|params) | Unregularized training |
| MAP | P(data\|params) * P(params) | L2 / L1 regularization |

### Bayesian vs frequentist: khác biệt thực tế

Frequentist coi tham số là những ẩn số cố định. Họ hỏi: "Nếu tôi lặp lại thí nghiệm này nhiều lần, chuyện gì sẽ xảy ra?"

Bayesian coi tham số là những distribution. Họ hỏi: "Với những gì tôi đã quan sát được, tôi tin gì về tham số này?"

Với việc xây dựng hệ thống ML, khác biệt thực tế là:

| Aspect | Frequentist | Bayesian |
|--------|-------------|----------|
| Output | Point estimate | Distribution over values |
| Uncertainty | Confidence interval (về quy trình) | Credible interval (về tham số) |
| Small data | Có thể overfit | Prior đóng vai trò regularization |
| Computation | Thường nhanh hơn | Thường cần sampling (MCMC) |

Phần lớn ML trong production là frequentist (SGD, point estimate). Bayesian method tỏa sáng khi bạn cần uncertainty được hiệu chỉnh tốt (quyết định y tế, hệ thống an toàn tính mạng) hoặc khi dữ liệu khan hiếm (few-shot learning, cold start).

### Vì sao tư duy Bayesian quan trọng với ML

Mối liên hệ này sâu sắc hơn là chỉ một phép so sánh:

**Prior chính là regularization.** Một Gaussian prior trên weights chính là L2 regularization. Một Laplace prior chính là L1. Mỗi lần bạn thêm một regularization term, bạn đang đưa ra một phát biểu kiểu Bayesian về giá trị tham số mà bạn kỳ vọng.

**Posterior chính là uncertainty.** Một con số probability dự đoán duy nhất không nói cho bạn biết model tự tin tới mức nào với con số đó. Bayesian method cho bạn cả một distribution: "Tôi nghĩ P(spam) nằm trong khoảng 0.8 đến 0.95."

**Bayes update chính là online learning.** Posterior của hôm nay trở thành prior của ngày mai. Khi model của bạn thấy dữ liệu mới, nó cập nhật niềm tin của mình dần dần, thay vì phải train lại từ đầu.

**So sánh model là một bài toán Bayesian.** Bayesian information criterion (BIC), marginal likelihood, và Bayes factor đều dùng lối suy luận Bayesian để chọn giữa các model mà không bị overfitting.

```figure
bayes-update
```

## Build It

### Step 1: Bayes theorem function

```python
def bayes(prior, likelihood, false_positive_rate):
    evidence = likelihood * prior + false_positive_rate * (1 - prior)
    posterior = likelihood * prior / evidence
    return posterior

result = bayes(prior=0.0001, likelihood=0.99, false_positive_rate=0.01)
print(f"P(sick|positive) = {result:.4f}")
```

### Step 2: Naive Bayes classifier

```python
import math
from collections import defaultdict

class NaiveBayes:
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.class_counts = defaultdict(int)
        self.word_counts = defaultdict(lambda: defaultdict(int))
        self.class_word_totals = defaultdict(int)
        self.vocab = set()

    def train(self, documents, labels):
        for doc, label in zip(documents, labels):
            self.class_counts[label] += 1
            words = doc.lower().split()
            for word in words:
                self.word_counts[label][word] += 1
                self.class_word_totals[label] += 1
                self.vocab.add(word)

    def predict(self, document):
        words = document.lower().split()
        total_docs = sum(self.class_counts.values())
        vocab_size = len(self.vocab)
        best_class = None
        best_score = float("-inf")
        for cls in self.class_counts:
            score = math.log(self.class_counts[cls] / total_docs)
            for word in words:
                count = self.word_counts[cls].get(word, 0)
                total = self.class_word_totals[cls]
                score += math.log((count + self.smoothing) / (total + self.smoothing * vocab_size))
            if score > best_score:
                best_score = score
                best_class = cls
        return best_class
```

Log probability giúp tránh underflow. Nhân nhiều số probability rất nhỏ với nhau sẽ cho ra những con số quá bé so với khả năng biểu diễn của floating point. Cộng các log-probability lại thì ổn định về mặt số học, và về mặt toán học thì hoàn toàn tương đương.

### Step 3: Train trên dữ liệu spam

```python
train_docs = [
    "win free money now",
    "free lottery ticket winner",
    "claim your prize today free",
    "urgent offer free cash",
    "congratulations you won free",
    "meeting tomorrow at noon",
    "project update attached",
    "can we schedule a call",
    "quarterly report review",
    "lunch on thursday sounds good",
    "team standup notes attached",
    "please review the pull request",
]

train_labels = [
    "spam", "spam", "spam", "spam", "spam",
    "ham", "ham", "ham", "ham", "ham", "ham", "ham",
]

classifier = NaiveBayes()
classifier.train(train_docs, train_labels)

test_messages = [
    "free money waiting for you",
    "meeting rescheduled to friday",
    "you won a free prize",
    "please review the attached report",
]

for msg in test_messages:
    print(f"  '{msg}' -> {classifier.predict(msg)}")
```

### Step 4: Xem lại các probability đã học được

```python
def show_top_words(classifier, cls, n=5):
    vocab_size = len(classifier.vocab)
    total = classifier.class_word_totals[cls]
    probs = {}
    for word in classifier.vocab:
        count = classifier.word_counts[cls].get(word, 0)
        probs[word] = (count + classifier.smoothing) / (total + classifier.smoothing * vocab_size)
    sorted_words = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    for word, prob in sorted_words[:n]:
        print(f"    {word}: {prob:.4f}")

print("\nTop spam words:")
show_top_words(classifier, "spam")
print("\nTop ham words:")
show_top_words(classifier, "ham")
```

## Use It

Scikit-learn cung cấp sẵn các cài đặt naive Bayes dùng được cho production:

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(train_docs)
clf = MultinomialNB()
clf.fit(X_train, train_labels)

X_test = vectorizer.transform(test_messages)
predictions = clf.predict(X_test)
for msg, pred in zip(test_messages, predictions):
    print(f"  '{msg}' -> {pred}")
```

Vẫn cùng một thuật toán. CountVectorizer lo việc tokenization và xây dựng vocabulary. MultinomialNB tự xử lý smoothing và log-probability bên trong. Phiên bản bạn tự xây từ đầu cũng làm đúng việc đó, chỉ trong 40 dòng code.

## Ship It

Class NaiveBayes xây ở đây minh họa toàn bộ pipeline: tokenization, ước lượng probability với Laplace smoothing, prediction trong log-space. Code trong `code/bayes.py` chạy được toàn trình mà không cần thêm dependency nào ngoài standard library của Python.

### Conjugate Priors

Khi prior và posterior thuộc cùng một họ distribution, prior đó được gọi là "conjugate". Điều này khiến việc cập nhật Bayesian trở nên gọn gàng về mặt đại số, bạn có được posterior dạng closed-form mà không cần tích phân số học.

| Likelihood | Conjugate Prior | Posterior | Example |
|-----------|----------------|-----------|---------|
| Bernoulli | Beta(a, b) | Beta(a + successes, b + failures) | Ước lượng độ lệch của một đồng xu |
| Normal (known variance) | Normal(mu_0, sigma_0) | Normal(weighted mean, smaller variance) | Hiệu chỉnh cảm biến |
| Poisson | Gamma(a, b) | Gamma(a + sum of counts, b + n) | Mô hình hóa tốc độ đến (arrival rate) |
| Multinomial | Dirichlet(alpha) | Dirichlet(alpha + counts) | Topic modeling, language model |

Vì sao điều này quan trọng: nếu không có conjugate prior, bạn cần Monte Carlo sampling hoặc variational inference để xấp xỉ posterior. Với conjugate prior, bạn chỉ cần cập nhật hai con số.

Beta distribution là conjugate prior phổ biến nhất trong thực tế. Beta(a, b) biểu diễn niềm tin của bạn về một tham số probability. Giá trị mean là a/(a+b). a+b càng lớn, distribution càng tập trung (tức là bạn càng tự tin).

Một số trường hợp đặc biệt của Beta prior:
- Beta(1, 1) = uniform. Bạn không có quan điểm gì về tham số này.
- Beta(10, 10) = đỉnh tại 0.5. Bạn tin mạnh rằng tham số gần 0.5.
- Beta(1, 10) = lệch về phía 0. Bạn tin rằng tham số nhỏ.

Quy tắc cập nhật đơn giản đến mức không thể đơn giản hơn:

```
Prior:     Beta(a, b)
Data:      s successes, f failures
Posterior: Beta(a + s, b + f)
```

Không tích phân. Không sampling. Chỉ là phép cộng.

### Sequential Bayesian Updating

Bayesian inference vốn dĩ mang tính tuần tự. Posterior hôm nay trở thành prior ngày mai. Đây chính là cách các hệ thống thực tế học tăng dần mà không cần xử lý lại toàn bộ dữ liệu lịch sử.

Ví dụ cụ thể: ước lượng xem một đồng xu có công bằng hay không.

**Ngày 1: Chưa có dữ liệu.**
Bắt đầu với Beta(1, 1), một prior dạng uniform. Bạn không có quan điểm gì cả.
- Prior mean: 0.5
- Prior phẳng đều trên [0, 1]

**Ngày 2: Quan sát 7 mặt ngửa, 3 mặt sấp.**
Posterior = Beta(1 + 7, 1 + 3) = Beta(8, 4)
- Posterior mean: 8/12 = 0.667
- Bằng chứng cho thấy đồng xu lệch về phía mặt ngửa

**Ngày 3: Quan sát thêm 5 mặt ngửa, 5 mặt sấp.**
Dùng posterior của hôm qua làm prior cho hôm nay.
Posterior = Beta(8 + 5, 4 + 5) = Beta(13, 9)
- Posterior mean: 13/22 = 0.591
- Dữ liệu mới cân bằng đã kéo ước lượng trở lại gần 0.5

```mermaid
graph LR
    A["Prior<br/>Beta(1,1)<br/>mean = 0.50"] -->|"7H, 3T"| B["Posterior 1<br/>Beta(8,4)<br/>mean = 0.67"]
    B -->|"becomes prior"| C["Prior 2<br/>Beta(8,4)"]
    C -->|"5H, 5T"| D["Posterior 2<br/>Beta(13,9)<br/>mean = 0.59"]
```

Thứ tự quan sát không quan trọng. Beta(1,1) cập nhật một lần với tổng cộng 12 mặt ngửa và 8 mặt sấp cho ra Beta(13, 9), y hệt kết quả trên. Sequential updating và batch updating tương đương nhau về mặt toán học. Nhưng sequential updating cho phép bạn ra quyết định ở từng bước, mà không cần lưu trữ dữ liệu thô.

Đây chính là nền tảng của online learning trong các hệ thống ML production. Thompson sampling cho bandit, hệ thống recommendation tăng dần (incremental), và bộ phát hiện bất thường theo dòng dữ liệu streaming đều dùng pattern này.

### Liên hệ với A/B Testing

A/B testing thực chất là Bayesian inference đội lốt.

Bối cảnh: bạn đang test hai màu nút bấm. Variant A (xanh dương) và variant B (xanh lá). Bạn muốn biết cái nào thu hút được nhiều click hơn.

Bayesian A/B test:

1. **Prior.** Bắt đầu với Beta(1, 1) cho cả hai variant. Không thiên vị bên nào trước.
2. **Data.** Variant A: 50 click trên 1000 lượt xem. Variant B: 65 click trên 1000 lượt xem.
3. **Posterior.**
   - A: Beta(1 + 50, 1 + 950) = Beta(51, 951). Mean = 0.051
   - B: Beta(1 + 65, 1 + 935) = Beta(66, 936). Mean = 0.066
4. **Decision.** Tính P(B > A), xác suất mà conversion rate thật sự của B cao hơn A.

Tính P(B > A) theo cách giải tích thì khó. Nhưng Monte Carlo lại làm việc đó trở nên đơn giản:

```
1. Draw 100,000 samples from Beta(51, 951)  -> samples_A
2. Draw 100,000 samples from Beta(66, 936)  -> samples_B
3. P(B > A) = fraction of samples where B > A
```

Nếu P(B > A) > 0.95, bạn triển khai variant B. Nếu nó nằm trong khoảng 0.05 đến 0.95, bạn tiếp tục thu thập thêm dữ liệu. Nếu P(B > A) < 0.05, bạn triển khai variant A.

Ưu điểm so với A/B testing kiểu frequentist:
- Bạn có được một phát biểu probability trực tiếp: "có 97% khả năng B tốt hơn"
- Không nhầm lẫn về p-value. Không có kiểu nói vòng vo "fail to reject the null hypothesis".
- Bạn có thể kiểm tra kết quả bất cứ lúc nào mà không làm tăng tỉ lệ false positive (không có "peeking problem")
- Bạn có thể lồng ghép kiến thức có sẵn (ví dụ, các test trước cho thấy conversion rate thường vào khoảng 3-8%)

| Aspect | Frequentist A/B | Bayesian A/B |
|--------|----------------|--------------|
| Output | p-value | P(B > A) |
| Interpretation | "Dữ liệu này bất ngờ tới mức nào nếu A=B?" | "B tốt hơn A với khả năng bao nhiêu?" |
| Early stopping | Làm tăng false positive | An toàn ở bất kỳ thời điểm nào (nếu chọn prior hợp lý và model được đặc tả đúng) |
| Prior knowledge | Không dùng tới | Được mã hóa thành Beta prior |
| Decision rule | p < 0.05 | P(B > A) > threshold |

## Exercises

1. **Multiple tests.** Một bệnh nhân xét nghiệm dương tính hai lần trên hai xét nghiệm độc lập (cả hai đều chính xác 99%, tỉ lệ mắc bệnh 1 trên 10.000). P(sick) sau cả hai lần xét nghiệm là bao nhiêu? Dùng posterior của lần xét nghiệm đầu làm prior cho lần thứ hai.

2. **Smoothing impact.** Chạy spam classifier với các giá trị smoothing 0.01, 0.1, 1.0, và 10.0. Các probability của top word thay đổi ra sao? Chuyện gì xảy ra nếu smoothing=0 và có một từ chỉ xuất hiện trong ham?

3. **Add features.** Mở rộng class NaiveBayes để dùng thêm độ dài message (ngắn/dài) làm một feature, bên cạnh word count. Ước lượng P(short|spam) và P(short|ham) từ training data và lồng nó vào prediction score.

4. **MAP by hand.** Cho dữ liệu quan sát được (7 mặt ngửa trong 10 lần tung đồng xu), tính MAP estimate của độ lệch bằng một Beta(2,2) prior. So sánh với MLE estimate (7/10).

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Prior | "Phỏng đoán ban đầu của tôi" | P(hypothesis) trước khi quan sát bằng chứng. Trong ML: chính là regularization term. |
| Likelihood | "Dữ liệu khớp tới mức nào" | P(evidence\|hypothesis). Dữ liệu quan sát được có khả năng xảy ra tới mức nào dưới một hypothesis cụ thể. |
| Posterior | "Niềm tin đã cập nhật của tôi" | P(hypothesis\|evidence). Prior nhân với likelihood, rồi chuẩn hóa lại. |
| Evidence | "Hằng số chuẩn hóa" | P(data) tính trên mọi hypothesis. Đảm bảo posterior cộng lại bằng 1. |
| Naive Bayes | "Cái text classifier đơn giản đó" | Một classifier giả định các feature độc lập với nhau khi biết class. Hoạt động tốt dù giả định này sai. |
| Laplace smoothing | "Add-one smoothing" | Cộng thêm một lượng nhỏ vào mọi feature count để tránh probability bằng 0 do dữ liệu chưa từng thấy. |
| MLE | "Cứ dùng tần suất thôi" | Chọn tham số tối đa hóa P(data\|parameters). Không có prior. Có thể overfit khi dữ liệu ít. |
| MAP | "MLE có kèm prior" | Chọn tham số tối đa hóa P(data\|parameters) * P(parameters). Tương đương MLE có regularization. |
| Log-probability | "Làm việc trong log space" | Dùng log(P) thay vì P để tránh floating-point underflow khi nhân nhiều số nhỏ với nhau. |
| False positive | "Một báo động sai" | Xét nghiệm báo dương tính, nhưng trạng thái thật là âm tính. Là nguyên nhân của base rate fallacy. |

## Further Reading

- [3Blue1Brown: Bayes' theorem](https://www.youtube.com/watch?v=HZGCoVF3YvM) - giải thích trực quan bằng ví dụ xét nghiệm y tế
- [Stanford CS229: Generative Learning Algorithms](https://cs229.stanford.edu/notes2022fall/cs229-notes2.pdf) - naive Bayes và mối liên hệ với các discriminative model
- [Think Bayes](https://greenteapress.com/wp/think-bayes/) - sách miễn phí, Bayesian statistics kèm code Python
- [scikit-learn Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html) - các cài đặt dùng cho production và khi nào nên chọn biến thể nào
