# Logistic Regression

> Logistic regression uốn cong một đường thẳng thành một đường cong hình chữ S để trả lời các câu hỏi có/không bằng xác suất.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 2 Lesson 1-2 (What Is ML, Linear Regression)
**Time:** ~90 phút

## Learning Objectives

- Cài đặt logistic regression từ đầu bằng sigmoid function và binary cross-entropy loss
- Tính toán và diễn giải precision, recall, F1 score, và confusion matrix cho bài toán binary classification
- Giải thích tại sao MSE thất bại với classification và tại sao binary cross-entropy tạo ra một cost surface convex
- Xây dựng một model softmax regression cho multi-class classification và đánh giá đánh đổi khi tune threshold

## The Problem

Bạn muốn dự đoán một khối u là ác tính (malignant) hay lành tính (benign) dựa trên kích thước của nó. Bạn thử linear regression. Nó xuất ra những con số như 0.3 hoặc 1.7 hoặc -0.5. Những con số đó có nghĩa là gì? 1.7 có phải là "rất ác tính"? -0.5 có phải là "rất lành tính"? Linear regression xuất ra những con số không bị giới hạn (unbounded). Classification cần xác suất bị giới hạn trong khoảng 0 và 1, và một quyết định rõ ràng: có hoặc không.

Logistic regression giải quyết vấn đề này. Nó lấy cùng một tổ hợp tuyến tính (wx + b), rồi đưa qua sigmoid function, hàm này nén bất kỳ con số nào vào khoảng (0, 1). Kết quả đầu ra là một xác suất. Bạn đặt một threshold (thường là 0.5) và đưa ra quyết định.

Đây là một trong những thuật toán được dùng rộng rãi nhất trong thực tế. Mặc dù có tên gọi như vậy, logistic regression là một thuật toán classification, không phải là một thuật toán regression. Cái tên xuất phát từ hàm logistic (sigmoid) mà nó sử dụng.

## The Concept

### Tại sao Linear Regression thất bại với Classification

Hãy tưởng tượng dự đoán đậu/rớt (1/0) dựa trên số giờ học. Linear regression khớp một đường thẳng qua dữ liệu:

```
hours:  1   2   3   4   5   6   7   8   9   10
actual: 0   0   0   0   1   1   1   1   1   1
```

Một fit tuyến tính có thể tạo ra các dự đoán như -0.2 tại giờ thứ 1 và 1.3 tại giờ thứ 10. Những giá trị này không phải là xác suất. Chúng đi xuống dưới 0 và vượt trên 1. Tệ hơn, chỉ một outlier duy nhất (một người học 50 giờ) sẽ kéo lệch toàn bộ đường thẳng, làm thay đổi dự đoán cho tất cả mọi người.

Classification cần một hàm:
- Xuất ra giá trị giữa 0 và 1 (xác suất)
- Tạo ra một sự chuyển đổi sắc nét (một decision boundary)
- Không bị biến dạng bởi các outlier nằm xa boundary

### Sigmoid Function

Sigmoid function làm chính xác điều này:

```
sigmoid(z) = 1 / (1 + e^(-z))
```

Các tính chất:
- Khi z lớn và dương, sigmoid(z) tiến gần đến 1
- Khi z lớn và âm, sigmoid(z) tiến gần đến 0
- Khi z = 0, sigmoid(z) = 0.5
- Kết quả đầu ra luôn nằm giữa 0 và 1
- Hàm số mượt và khả vi (differentiable) tại mọi điểm

Đạo hàm có một dạng thuận tiện: sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z)). Điều này giúp việc tính gradient trở nên hiệu quả.

### Logistic Regression = Linear Model + Sigmoid

Model tính z = wx + b (giống như linear regression), sau đó áp dụng sigmoid:

```mermaid
flowchart LR
    X[Input features x] --> L["Linear: z = wx + b"]
    L --> S["Sigmoid: p = 1/(1+e^-z)"]
    S --> D{"p >= 0.5?"}
    D -->|Yes| P[Predict 1]
    D -->|No| N[Predict 0]
```

Kết quả đầu ra p được diễn giải là P(y=1 | x), xác suất mà input thuộc về class 1. Decision boundary là nơi wx + b = 0, điều này khiến sigmoid xuất ra chính xác 0.5.

### Binary Cross-Entropy Loss

Bạn không thể dùng MSE cho logistic regression. MSE kết hợp với sigmoid tạo ra một cost surface non-convex với nhiều local minima. Thay vào đó, hãy dùng binary cross-entropy (log loss):

```
Loss = -(1/n) * sum(y * log(p) + (1-y) * log(1-p))
```

Tại sao cách này hiệu quả:
- Khi y=1 và p gần bằng 1: log(1) = 0, nên loss gần bằng 0 (đúng, chi phí thấp)
- Khi y=1 và p gần bằng 0: log(0) tiến đến âm vô cực, nên loss rất lớn (sai, chi phí cao)
- Khi y=0 và p gần bằng 0: log(1) = 0, nên loss gần bằng 0 (đúng, chi phí thấp)
- Khi y=0 và p gần bằng 1: log(0) tiến đến âm vô cực, nên loss rất lớn (sai, chi phí cao)

Loss function này là convex đối với logistic regression, đảm bảo có duy nhất một global minimum.

### Gradient Descent cho Logistic Regression

Các gradient cho binary cross-entropy kết hợp với sigmoid có một dạng gọn gàng:

```
dL/dw = (1/n) * sum((p - y) * x)
dL/db = (1/n) * sum(p - y)
```

Những công thức này trông giống hệt gradient của linear regression. Điểm khác biệt là p = sigmoid(wx + b) thay vì p = wx + b. Sigmoid tạo ra tính phi tuyến (nonlinearity), nhưng quy tắc cập nhật gradient thì vẫn giữ nguyên.

```mermaid
flowchart TD
    A[Initialize w=0, b=0] --> B[Forward pass: z = wx+b, p = sigmoid z]
    B --> C[Compute loss: binary cross-entropy]
    C --> D["Compute gradients: dw = (1/n) * sum((p-y)*x)"]
    D --> E[Update: w = w - lr*dw, b = b - lr*db]
    E --> F{Converged?}
    F -->|No| B
    F -->|Yes| G[Model trained]
```

### Decision Boundary

Với một input 2D (hai feature), decision boundary là đường thẳng nơi:

```
w1*x1 + w2*x2 + b = 0
```

Các điểm ở một bên được phân loại là 1, các điểm ở bên còn lại là 0. Logistic regression luôn tạo ra một decision boundary tuyến tính. Nếu bạn cần một boundary cong, bạn phải thêm polynomial feature hoặc dùng một model phi tuyến.

### Multi-Class Classification với Softmax

Binary logistic regression xử lý hai class. Với k class, hãy dùng softmax function:

```
softmax(z_i) = e^(z_i) / sum(e^(z_j) for all j)
```

Mỗi class có weight vector riêng của nó. Model tính một score z_i cho mỗi class, sau đó softmax chuyển đổi các score thành xác suất có tổng bằng 1. Class được dự đoán là class có xác suất cao nhất.

Loss function trở thành categorical cross-entropy:

```
Loss = -(1/n) * sum(sum(y_k * log(p_k)))
```

trong đó y_k bằng 1 với class đúng và bằng 0 với tất cả các class còn lại (one-hot encoding).

### Các Metric Đánh Giá

Chỉ dùng accuracy thôi là chưa đủ. Với một dataset có 95% negative và 5% positive, một model luôn dự đoán negative sẽ đạt 95% accuracy nhưng lại vô dụng.

**Confusion Matrix**:

| | Predicted Positive | Predicted Negative |
|---|---|---|
| Actually Positive | True Positive (TP) | False Negative (FN) |
| Actually Negative | False Positive (FP) | True Negative (TN) |

**Precision**: Trong tất cả các dự đoán positive, có bao nhiêu cái thực sự là positive?
```
Precision = TP / (TP + FP)
```

**Recall** (Sensitivity): Trong tất cả các trường hợp positive thực sự, ta bắt được bao nhiêu?
```
Recall = TP / (TP + FN)
```

**F1 Score**: Trung bình điều hòa (harmonic mean) của precision và recall. Cân bằng cả hai metric.
```
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

Khi nào nên ưu tiên cái nào:
- **Precision**: khi false positive tốn kém (bộ lọc spam, bạn không muốn chặn email hợp lệ)
- **Recall**: khi false negative tốn kém (tầm soát ung thư, bạn không muốn bỏ sót một khối u)
- **F1**: khi bạn cần một metric cân bằng duy nhất

```figure
logistic-sigmoid
```

## Build It

### Step 1: Sigmoid function và tạo dữ liệu

```python
import random
import math

def sigmoid(z):
    z = max(-500, min(500, z))
    return 1.0 / (1.0 + math.exp(-z))


random.seed(42)
N = 200
X = []
y = []

for _ in range(N // 2):
    X.append([random.gauss(2, 1), random.gauss(2, 1)])
    y.append(0)

for _ in range(N // 2):
    X.append([random.gauss(5, 1), random.gauss(5, 1)])
    y.append(1)

combined = list(zip(X, y))
random.shuffle(combined)
X, y = zip(*combined)
X = list(X)
y = list(y)

print(f"Generated {N} samples (2 classes, 2 features)")
print(f"Class 0 center: (2, 2), Class 1 center: (5, 5)")
print(f"First 5 samples:")
for i in range(5):
    print(f"  Features: [{X[i][0]:.2f}, {X[i][1]:.2f}], Label: {y[i]}")
```

### Step 2: Logistic regression từ đầu

```python
class LogisticRegression:
    def __init__(self, n_features, learning_rate=0.01):
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.lr = learning_rate
        self.loss_history = []

    def predict_proba(self, x):
        z = sum(w * xi for w, xi in zip(self.weights, x)) + self.bias
        return sigmoid(z)

    def predict(self, x, threshold=0.5):
        return 1 if self.predict_proba(x) >= threshold else 0

    def compute_loss(self, X, y):
        n = len(y)
        total = 0.0
        for i in range(n):
            p = self.predict_proba(X[i])
            p = max(1e-15, min(1 - 1e-15, p))
            total += y[i] * math.log(p) + (1 - y[i]) * math.log(1 - p)
        return -total / n

    def fit(self, X, y, epochs=1000, print_every=200):
        n = len(y)
        n_features = len(X[0])
        for epoch in range(epochs):
            dw = [0.0] * n_features
            db = 0.0
            for i in range(n):
                p = self.predict_proba(X[i])
                error = p - y[i]
                for j in range(n_features):
                    dw[j] += error * X[i][j]
                db += error
            for j in range(n_features):
                self.weights[j] -= self.lr * (dw[j] / n)
            self.bias -= self.lr * (db / n)
            loss = self.compute_loss(X, y)
            self.loss_history.append(loss)
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Loss: {loss:.4f} | w: [{self.weights[0]:.3f}, {self.weights[1]:.3f}] | b: {self.bias:.3f}")
        return self

    def accuracy(self, X, y):
        correct = sum(1 for i in range(len(y)) if self.predict(X[i]) == y[i])
        return correct / len(y)


split = int(0.8 * N)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print("\n=== Training Logistic Regression ===")
model = LogisticRegression(n_features=2, learning_rate=0.1)
model.fit(X_train, y_train, epochs=1000, print_every=200)

print(f"\nTrain accuracy: {model.accuracy(X_train, y_train):.4f}")
print(f"Test accuracy:  {model.accuracy(X_test, y_test):.4f}")
print(f"Weights: [{model.weights[0]:.4f}, {model.weights[1]:.4f}]")
print(f"Bias: {model.bias:.4f}")
```

### Step 3: Confusion matrix và các metric từ đầu

```python
class ClassificationMetrics:
    def __init__(self, y_true, y_pred):
        self.tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
        self.tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
        self.fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
        self.fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    def accuracy(self):
        total = self.tp + self.tn + self.fp + self.fn
        return (self.tp + self.tn) / total if total > 0 else 0

    def precision(self):
        denom = self.tp + self.fp
        return self.tp / denom if denom > 0 else 0

    def recall(self):
        denom = self.tp + self.fn
        return self.tp / denom if denom > 0 else 0

    def f1(self):
        p = self.precision()
        r = self.recall()
        return 2 * p * r / (p + r) if (p + r) > 0 else 0

    def print_confusion_matrix(self):
        print(f"\n  Confusion Matrix:")
        print(f"                  Predicted")
        print(f"                  Pos   Neg")
        print(f"  Actual Pos     {self.tp:4d}  {self.fn:4d}")
        print(f"  Actual Neg     {self.fp:4d}  {self.tn:4d}")

    def print_report(self):
        self.print_confusion_matrix()
        print(f"\n  Accuracy:  {self.accuracy():.4f}")
        print(f"  Precision: {self.precision():.4f}")
        print(f"  Recall:    {self.recall():.4f}")
        print(f"  F1 Score:  {self.f1():.4f}")


y_pred_test = [model.predict(x) for x in X_test]
print("\n=== Classification Report (Test Set) ===")
metrics = ClassificationMetrics(y_test, y_pred_test)
metrics.print_report()
```

### Step 4: Phân tích decision boundary

```python
print("\n=== Decision Boundary ===")
w1, w2 = model.weights
b = model.bias
print(f"Decision boundary: {w1:.4f}*x1 + {w2:.4f}*x2 + {b:.4f} = 0")
if abs(w2) > 1e-10:
    print(f"Solved for x2:     x2 = {-w1/w2:.4f}*x1 + {-b/w2:.4f}")

print("\nSample predictions near the boundary:")
test_points = [
    [3.0, 3.0],
    [3.5, 3.5],
    [4.0, 4.0],
    [2.5, 2.5],
    [5.0, 5.0],
]
for point in test_points:
    prob = model.predict_proba(point)
    pred = model.predict(point)
    print(f"  [{point[0]}, {point[1]}] -> prob={prob:.4f}, class={pred}")
```

### Step 5: Multi-class với softmax

```python
class SoftmaxRegression:
    def __init__(self, n_features, n_classes, learning_rate=0.01):
        self.n_features = n_features
        self.n_classes = n_classes
        self.lr = learning_rate
        self.weights = [[0.0] * n_features for _ in range(n_classes)]
        self.biases = [0.0] * n_classes

    def softmax(self, scores):
        max_score = max(scores)
        exp_scores = [math.exp(s - max_score) for s in scores]
        total = sum(exp_scores)
        return [e / total for e in exp_scores]

    def predict_proba(self, x):
        scores = [
            sum(self.weights[k][j] * x[j] for j in range(self.n_features)) + self.biases[k]
            for k in range(self.n_classes)
        ]
        return self.softmax(scores)

    def predict(self, x):
        probs = self.predict_proba(x)
        return probs.index(max(probs))

    def fit(self, X, y, epochs=1000, print_every=200):
        n = len(y)
        for epoch in range(epochs):
            grad_w = [[0.0] * self.n_features for _ in range(self.n_classes)]
            grad_b = [0.0] * self.n_classes
            total_loss = 0.0
            for i in range(n):
                probs = self.predict_proba(X[i])
                for k in range(self.n_classes):
                    target = 1.0 if y[i] == k else 0.0
                    error = probs[k] - target
                    for j in range(self.n_features):
                        grad_w[k][j] += error * X[i][j]
                    grad_b[k] += error
                true_prob = max(probs[y[i]], 1e-15)
                total_loss -= math.log(true_prob)
            for k in range(self.n_classes):
                for j in range(self.n_features):
                    self.weights[k][j] -= self.lr * (grad_w[k][j] / n)
                self.biases[k] -= self.lr * (grad_b[k] / n)
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Loss: {total_loss / n:.4f}")
        return self

    def accuracy(self, X, y):
        correct = sum(1 for i in range(len(y)) if self.predict(X[i]) == y[i])
        return correct / len(y)


random.seed(42)
X_3class = []
y_3class = []

centers = [(1, 1), (5, 1), (3, 5)]
for label, (cx, cy) in enumerate(centers):
    for _ in range(50):
        X_3class.append([random.gauss(cx, 0.8), random.gauss(cy, 0.8)])
        y_3class.append(label)

combined = list(zip(X_3class, y_3class))
random.shuffle(combined)
X_3class, y_3class = zip(*combined)
X_3class = list(X_3class)
y_3class = list(y_3class)

split_3 = int(0.8 * len(X_3class))
X_train_3 = X_3class[:split_3]
y_train_3 = y_3class[:split_3]
X_test_3 = X_3class[split_3:]
y_test_3 = y_3class[split_3:]

print("\n=== Multi-class Softmax Regression (3 classes) ===")
softmax_model = SoftmaxRegression(n_features=2, n_classes=3, learning_rate=0.1)
softmax_model.fit(X_train_3, y_train_3, epochs=1000, print_every=200)
print(f"\nTrain accuracy: {softmax_model.accuracy(X_train_3, y_train_3):.4f}")
print(f"Test accuracy:  {softmax_model.accuracy(X_test_3, y_test_3):.4f}")

print("\nSample predictions:")
for i in range(5):
    probs = softmax_model.predict_proba(X_test_3[i])
    pred = softmax_model.predict(X_test_3[i])
    print(f"  True: {y_test_3[i]}, Predicted: {pred}, Probs: [{', '.join(f'{p:.3f}' for p in probs)}]")
```

### Step 6: Tune threshold

```python
print("\n=== Threshold Tuning ===")
print("Default threshold: 0.5. Adjusting the threshold trades precision for recall.\n")

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
print(f"{'Threshold':>10} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 52)

for t in thresholds:
    y_pred_t = [1 if model.predict_proba(x) >= t else 0 for x in X_test]
    m = ClassificationMetrics(y_test, y_pred_t)
    print(f"{t:>10.1f} {m.accuracy():>10.4f} {m.precision():>10.4f} {m.recall():>10.4f} {m.f1():>10.4f}")
```

## Use It

Bây giờ cùng làm lại với scikit-learn.

```python
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

np.random.seed(42)
X_0 = np.random.randn(100, 2) + [2, 2]
X_1 = np.random.randn(100, 2) + [5, 5]
X_sk = np.vstack([X_0, X_1])
y_sk = np.array([0] * 100 + [1] * 100)

X_tr, X_te, y_tr, y_te = train_test_split(X_sk, y_sk, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_te_sc = scaler.transform(X_te)

lr = SklearnLR()
lr.fit(X_tr_sc, y_tr)
y_pred = lr.predict(X_te_sc)

print("=== Scikit-learn Logistic Regression ===")
print(f"Accuracy:  {accuracy_score(y_te, y_pred):.4f}")
print(f"Precision: {precision_score(y_te, y_pred):.4f}")
print(f"Recall:    {recall_score(y_te, y_pred):.4f}")
print(f"F1:        {f1_score(y_te, y_pred):.4f}")
print(f"\nConfusion Matrix:\n{confusion_matrix(y_te, y_pred)}")
print(f"\nClassification Report:\n{classification_report(y_te, y_pred)}")
```

Bản cài đặt from-scratch của bạn tạo ra decision boundary và các metric giống hệt như vậy. Scikit-learn còn bổ sung thêm các tùy chọn solver (liblinear, lbfgs, saga), regularization tự động, các chiến lược multi-class (one-vs-rest, multinomial), và các tối ưu về tính ổn định số học (numerical stability).

## Ship It

Bài học này tạo ra:
- `code/logistic_regression.py` - logistic regression từ đầu kèm các metric

## Exercises

1. Tạo một dataset KHÔNG linearly separable (ví dụ: hai vòng tròn đồng tâm). Train logistic regression và quan sát nó thất bại như thế nào. Sau đó thêm các polynomial feature (x1^2, x2^2, x1*x2) và train lại. Chứng minh rằng accuracy được cải thiện.
2. Cài đặt một confusion matrix multi-class cho model softmax 3 class. Tính precision và recall cho từng class. Class nào khó phân loại nhất?
3. Xây dựng một ROC curve từ đầu. Với 100 giá trị threshold từ 0 đến 1, tính true positive rate và false positive rate. Tính AUC (area under the curve) bằng trapezoidal rule.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Logistic regression | "Regression để classification" | Một linear model theo sau bởi một sigmoid function để xuất ra xác suất của class |
| Sigmoid function | "Đường cong hình chữ S" | Hàm số 1/(1+e^(-z)) ánh xạ bất kỳ số thực nào vào khoảng (0, 1) |
| Binary cross-entropy | "Log loss" | Loss function -[y*log(p) + (1-y)*log(1-p)] phạt nặng những dự đoán sai mà lại tự tin |
| Decision boundary | "Đường phân chia" | Bề mặt nơi xác suất đầu ra của model bằng 0.5, phân tách các class được dự đoán |
| Softmax | "Sigmoid cho multi-class" | Một hàm chuyển đổi một vector các score thành xác suất có tổng bằng 1 |
| Precision | "Trong số các item được chọn, bao nhiêu là relevant" | TP / (TP + FP), tỷ lệ các dự đoán positive thực sự là positive |
| Recall | "Trong số các item relevant, bao nhiêu được chọn" | TP / (TP + FN), tỷ lệ các trường hợp positive thực sự mà model xác định đúng |
| F1 score | "Accuracy cân bằng" | Trung bình điều hòa của precision và recall: 2*P*R / (P+R) |
| Confusion matrix | "Bảng phân tích lỗi" | Một bảng thể hiện số lượng TP, TN, FP, FN cho mỗi cặp class |
| Threshold | "Ngưỡng cắt" | Giá trị xác suất mà trên đó model dự đoán class 1 (mặc định 0.5, có thể tune) |
| One-hot encoding | "Các cột nhị phân cho từng category" | Biểu diễn class k dưới dạng một vector toàn số 0 với một số 1 tại vị trí k |
| Categorical cross-entropy | "Log loss cho multi-class" | Phần mở rộng của binary cross-entropy cho k class dùng one-hot encoded labels |
