# Model Evaluation

> Một model chỉ tốt bằng chính cách bạn đo lường nó.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 1 (Probability & Distributions, Statistics for ML), Phase 2 Lesson 1-8
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Triển khai K-fold và stratified K-fold cross-validation từ đầu, và giải thích vì sao stratification lại quan trọng với dữ liệu mất cân bằng (imbalanced)
- Tính precision, recall, F1, AUC-ROC, và các metric cho regression (MSE, RMSE, MAE, R-squared) từ đầu
- Diễn giải learning curve để chẩn đoán xem model đang gặp high bias hay high variance
- Nhận diện các lỗi đánh giá thường gặp, bao gồm data leakage, chọn sai metric, và nhiễm bẩn (contamination) test set

## Vấn đề

Bạn đã train một model. Nó đạt 95% accuracy trên dữ liệu của bạn. Vậy nó tốt không?

Có thể có. Có thể không. Nếu 95% dữ liệu của bạn thuộc về một class, thì một model luôn dự đoán class đó cũng đạt 95% accuracy trong khi hoàn toàn vô dụng. Nếu bạn đánh giá trên chính dữ liệu đã dùng để train, con số 95% đó vô nghĩa vì model chỉ đang học thuộc lòng đáp án. Nếu dataset của bạn có yếu tố thời gian và bạn xáo trộn (shuffle) ngẫu nhiên trước khi split, model của bạn có thể đang dùng dữ liệu tương lai để dự đoán quá khứ.

Model evaluation chính là nơi phần lớn các dự án ML đi sai hướng. Chọn sai metric khiến một model tệ trông có vẻ tốt. Chọn sai cách split cho phép model gian lận. So sánh sai khiến bạn chọn nhầm model kém hơn. Đánh giá đúng không phải là điều tùy chọn. Đó chính là ranh giới giữa một model hoạt động tốt trong production và một model thất bại ngay khi gặp dữ liệu thực tế.

## Khái niệm

### Train, Validation, Test

```mermaid
flowchart LR
    A[Full Dataset] --> B[Train Set 60-70%]
    A --> C[Validation Set 15-20%]
    A --> D[Test Set 15-20%]
    B --> E[Fit Model]
    E --> C
    C --> F[Tune Hyperparameters]
    F --> E
    F --> G[Final Model]
    G --> D
    D --> H[Report Performance]
```

Ba lần split, ba mục đích:

- **Training set**: model học từ dữ liệu này. Nó nhìn thấy các mẫu này trong quá trình training.
- **Validation set**: dùng để tune hyperparameter và chọn giữa các model. Model không bao giờ train trên dữ liệu này, nhưng các quyết định của bạn lại bị ảnh hưởng bởi nó.
- **Test set**: chỉ được động vào đúng một lần, ở cuối cùng, để báo cáo hiệu năng cuối cùng. Nếu bạn xem hiệu năng trên test rồi quay lại chỉnh sửa model, nó không còn là test set nữa. Nó đã trở thành một validation set thứ hai.

Test set chính là sự đảm bảo giữ lại (hold-out) cho việc hiệu năng báo cáo phản ánh đúng cách model sẽ hoạt động trên dữ liệu thực sự chưa từng thấy.

### K-Fold Cross-Validation

Với dataset nhỏ, một lần split train/validation duy nhất lãng phí dữ liệu và cho ra ước lượng nhiễu. K-fold cross-validation sử dụng toàn bộ dữ liệu cho cả training lẫn validation:

```mermaid
flowchart TB
    subgraph Fold1["Fold 1"]
        direction LR
        V1["Val"] --- T1a["Train"] --- T1b["Train"] --- T1c["Train"] --- T1d["Train"]
    end
    subgraph Fold2["Fold 2"]
        direction LR
        T2a["Train"] --- V2["Val"] --- T2b["Train"] --- T2c["Train"] --- T2d["Train"]
    end
    subgraph Fold3["Fold 3"]
        direction LR
        T3a["Train"] --- T3b["Train"] --- V3["Val"] --- T3c["Train"] --- T3d["Train"]
    end
    subgraph Fold4["Fold 4"]
        direction LR
        T4a["Train"] --- T4b["Train"] --- T4c["Train"] --- V4["Val"] --- T4d["Train"]
    end
    subgraph Fold5["Fold 5"]
        direction LR
        T5a["Train"] --- T5b["Train"] --- T5c["Train"] --- T5d["Train"] --- V5["Val"]
    end
    Fold1 --> R["Average scores"]
    Fold2 --> R
    Fold3 --> R
    Fold4 --> R
    Fold5 --> R
```

1. Chia dữ liệu thành K fold có kích thước bằng nhau
2. Với mỗi fold, train trên K-1 fold còn lại và validate trên fold còn lại
3. Lấy trung bình K điểm validation

K=5 hoặc K=10 là các lựa chọn tiêu chuẩn. Mỗi điểm dữ liệu được dùng cho validation đúng một lần. Điểm trung bình là một ước lượng ổn định hơn so với bất kỳ lần split đơn lẻ nào.

**Stratified K-fold**: giữ nguyên phân bố class trong mỗi fold. Nếu dataset của bạn gồm 70% class A và 30% class B, mỗi fold sẽ có tỉ lệ tương tự như vậy. Điều này quan trọng với dataset mất cân bằng, nơi một lần split ngẫu nhiên có thể dồn toàn bộ mẫu thuộc class thiểu số vào một fold duy nhất.

### Classification Metrics

**Confusion matrix**: nền tảng cơ bản. Với binary classification:

|  | Predicted Positive | Predicted Negative |
|--|---|---|
| Actually Positive | True Positive (TP) | False Negative (FN) |
| Actually Negative | False Positive (FP) | True Negative (TN) |

Từ ma trận này, mọi metric khác đều được suy ra:

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN). Tỉ lệ dự đoán đúng. Gây hiểu lầm khi các class mất cân bằng.
- **Precision** = TP / (TP + FP). Trong số mọi thứ được dự đoán là positive, có bao nhiêu thực sự là positive? Dùng khi false positive gây tốn kém (ví dụ: bộ lọc spam đánh dấu email thật là spam).
- **Recall** (sensitivity) = TP / (TP + FN). Trong số mọi trường hợp thực sự positive, chúng ta bắt được bao nhiêu? Dùng khi false negative gây tốn kém (ví dụ: sàng lọc ung thư bỏ sót một khối u).
- **F1 score** = 2 * precision * recall / (precision + recall). Trung bình điều hòa (harmonic mean) giữa precision và recall. Cân bằng cả hai khi không cái nào rõ ràng chiếm ưu thế.
- **AUC-ROC**: diện tích dưới đường cong Receiver Operating Characteristic (Area Under the ROC curve). Vẽ true positive rate so với false positive rate ở nhiều ngưỡng (threshold) classification khác nhau. AUC = 0.5 nghĩa là đoán ngẫu nhiên, AUC = 1.0 nghĩa là tách biệt hoàn hảo. Không phụ thuộc threshold: nó đo mức độ model xếp hạng các mẫu positive cao hơn negative, bất kể ngưỡng cắt bạn chọn.

### Regression Metrics

- **MSE** (Mean Squared Error) = mean((y_true - y_pred)^2). Phạt các sai số lớn theo hàm bậc hai. Nhạy cảm với outlier.
- **RMSE** (Root Mean Squared Error) = sqrt(MSE). Cùng đơn vị với biến target. Dễ diễn giải hơn MSE.
- **MAE** (Mean Absolute Error) = mean(|y_true - y_pred|). Xử lý mọi sai số theo cách tuyến tính. Chống chịu outlier tốt hơn MSE.
- **R-squared** = 1 - SS_res / SS_tot, trong đó SS_res = sum((y_true - y_pred)^2) và SS_tot = sum((y_true - y_mean)^2). Tỉ lệ phương sai được model giải thích. R^2 = 1.0 là hoàn hảo. R^2 = 0.0 nghĩa là model không tốt hơn việc luôn dự đoán giá trị trung bình. R^2 có thể âm nếu model tệ hơn cả việc dự đoán giá trị trung bình.

### Learning Curves

Vẽ điểm training và validation theo kích thước training set:

- **High bias (underfitting)**: cả hai đường cong hội tụ về một điểm số thấp. Thêm dữ liệu sẽ không giúp ích gì. Bạn cần một model phức tạp hơn.
- **High variance (overfitting)**: điểm training cao nhưng điểm validation thấp hơn nhiều. Khoảng cách giữa chúng lớn. Thêm dữ liệu sẽ giúp ích.

### Validation Curves

Vẽ điểm training và validation theo một hyperparameter:

- Ở độ phức tạp thấp: cả hai điểm số đều thấp (underfitting)
- Ở độ phức tạp phù hợp: cả hai điểm số đều cao và gần nhau
- Ở độ phức tạp cao: điểm training vẫn cao nhưng điểm validation giảm xuống (overfitting)

Giá trị hyperparameter tối ưu là nơi điểm validation đạt đỉnh.

### Các lỗi đánh giá thường gặp

**Data leakage**: thông tin từ test set rò rỉ vào quá trình training. Ví dụ: fit một scaler trên toàn bộ dataset trước khi split, đưa dữ liệu tương lai vào dự đoán time series, dùng một feature được suy ra từ chính target. Luôn split trước, rồi mới preprocess.

**Class imbalance**: 99% giao dịch là hợp lệ, 1% là gian lận. Một model luôn dự đoán "hợp lệ" đạt 99% accuracy. Hãy dùng precision, recall, F1, hoặc AUC-ROC thay vào đó.

**Sai metric**: tối ưu accuracy trong khi lẽ ra nên tối ưu recall (chẩn đoán y khoa), hoặc tối ưu RMSE khi dữ liệu của bạn có nhiều outlier nặng (nên dùng MAE thay thế).

**Không dùng stratified split**: với dữ liệu mất cân bằng, một lần split ngẫu nhiên có thể đưa rất ít mẫu thuộc class thiểu số vào fold validation, cho ra ước lượng không ổn định.

**Kiểm tra test quá thường xuyên**: mỗi lần bạn xem hiệu năng trên test rồi điều chỉnh, bạn đang overfit vào chính test set đó. Test set chỉ được dùng một lần.

```figure
precision-recall-threshold
```

## Tự Thực Hiện

### Bước 1: Split train/validation/test

```python
import random
import math


def train_val_test_split(X, y, train_ratio=0.6, val_ratio=0.2, seed=42):
    random.seed(seed)
    n = len(X)
    indices = list(range(n))
    random.shuffle(indices)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_val = [X[i] for i in val_idx]
    y_val = [y[i] for i in val_idx]
    X_test = [X[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]

    return X_train, y_train, X_val, y_val, X_test, y_test
```

### Bước 2: K-fold và stratified K-fold cross-validation

```python
def kfold_split(n, k=5, seed=42):
    random.seed(seed)
    indices = list(range(n))
    random.shuffle(indices)

    fold_size = n // k
    folds = []

    for i in range(k):
        start = i * fold_size
        end = start + fold_size if i < k - 1 else n
        val_idx = indices[start:end]
        train_idx = indices[:start] + indices[end:]
        folds.append((train_idx, val_idx))

    return folds


def stratified_kfold_split(y, k=5, seed=42):
    random.seed(seed)

    class_indices = {}
    for i, label in enumerate(y):
        class_indices.setdefault(label, []).append(i)

    for label in class_indices:
        random.shuffle(class_indices[label])

    folds = [{"train": [], "val": []} for _ in range(k)]

    for label, indices in class_indices.items():
        fold_size = len(indices) // k
        for i in range(k):
            start = i * fold_size
            end = start + fold_size if i < k - 1 else len(indices)
            val_part = indices[start:end]
            train_part = indices[:start] + indices[end:]
            folds[i]["val"].extend(val_part)
            folds[i]["train"].extend(train_part)

    return [(f["train"], f["val"]) for f in folds]


def cross_validate(X, y, model_fn, k=5, metric_fn=None, stratified=False):
    n = len(X)

    if stratified:
        folds = stratified_kfold_split(y, k)
    else:
        folds = kfold_split(n, k)

    scores = []
    for train_idx, val_idx in folds:
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_val = [X[i] for i in val_idx]
        y_val = [y[i] for i in val_idx]

        model = model_fn()
        model.fit(X_train, y_train)
        predictions = [model.predict(x) for x in X_val]

        if metric_fn:
            score = metric_fn(y_val, predictions)
        else:
            score = sum(1 for yt, yp in zip(y_val, predictions) if yt == yp) / len(y_val)
        scores.append(score)

    return scores
```

### Bước 3: Confusion matrix và các metric classification

```python
def confusion_matrix(y_true, y_pred):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    return tp, tn, fp, fn


def accuracy(y_true, y_pred):
    tp, tn, fp, fn = confusion_matrix(y_true, y_pred)
    total = tp + tn + fp + fn
    return (tp + tn) / total if total > 0 else 0.0


def precision(y_true, y_pred):
    tp, tn, fp, fn = confusion_matrix(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(y_true, y_pred):
    tp, tn, fp, fn = confusion_matrix(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(y_true, y_pred):
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def roc_curve(y_true, y_scores):
    thresholds = sorted(set(y_scores), reverse=True)
    tpr_list = []
    fpr_list = []

    total_positives = sum(y_true)
    total_negatives = len(y_true) - total_positives

    for threshold in thresholds:
        y_pred = [1 if s >= threshold else 0 for s in y_scores]
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)

        tpr = tp / total_positives if total_positives > 0 else 0.0
        fpr = fp / total_negatives if total_negatives > 0 else 0.0

        tpr_list.append(tpr)
        fpr_list.append(fpr)

    return fpr_list, tpr_list, thresholds


def auc_roc(y_true, y_scores):
    fpr_list, tpr_list, _ = roc_curve(y_true, y_scores)

    pairs = sorted(zip(fpr_list, tpr_list))
    fpr_sorted = [p[0] for p in pairs]
    tpr_sorted = [p[1] for p in pairs]

    area = 0.0
    for i in range(1, len(fpr_sorted)):
        width = fpr_sorted[i] - fpr_sorted[i - 1]
        height = (tpr_sorted[i] + tpr_sorted[i - 1]) / 2
        area += width * height

    return area
```

### Bước 4: Các metric cho regression

```python
def mse(y_true, y_pred):
    n = len(y_true)
    return sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / n


def rmse(y_true, y_pred):
    return math.sqrt(mse(y_true, y_pred))


def mae(y_true, y_pred):
    n = len(y_true)
    return sum(abs(yt - yp) for yt, yp in zip(y_true, y_pred)) / n


def r_squared(y_true, y_pred):
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    ss_tot = sum((yt - mean_y) ** 2 for yt in y_true)
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot
```

### Bước 5: Learning curves

```python
def learning_curve(X, y, model_fn, metric_fn, train_sizes=None, val_ratio=0.2, seed=42):
    random.seed(seed)
    n = len(X)
    indices = list(range(n))
    random.shuffle(indices)

    val_size = int(n * val_ratio)
    val_idx = indices[:val_size]
    pool_idx = indices[val_size:]

    X_val = [X[i] for i in val_idx]
    y_val = [y[i] for i in val_idx]

    if train_sizes is None:
        train_sizes = [int(len(pool_idx) * r) for r in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]]

    train_scores = []
    val_scores = []

    for size in train_sizes:
        subset = pool_idx[:size]
        X_train = [X[i] for i in subset]
        y_train = [y[i] for i in subset]

        model = model_fn()
        model.fit(X_train, y_train)

        train_pred = [model.predict(x) for x in X_train]
        val_pred = [model.predict(x) for x in X_val]

        train_scores.append(metric_fn(y_train, train_pred))
        val_scores.append(metric_fn(y_val, val_pred))

    return train_sizes, train_scores, val_scores
```

### Bước 6: Một classifier đơn giản để kiểm thử, cùng bản demo đầy đủ

```python
class SimpleLogistic:
    def __init__(self, lr=0.1, epochs=100):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0

    def sigmoid(self, z):
        z = max(-500, min(500, z))
        return 1.0 / (1.0 + math.exp(-z))

    def fit(self, X, y):
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0

        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                z = sum(w * x for w, x in zip(self.weights, xi)) + self.bias
                pred = self.sigmoid(z)
                error = yi - pred
                for j in range(n_features):
                    self.weights[j] += self.lr * error * xi[j]
                self.bias += self.lr * error

    def predict_proba(self, x):
        z = sum(w * xi for w, xi in zip(self.weights, x)) + self.bias
        return self.sigmoid(z)

    def predict(self, x):
        return 1 if self.predict_proba(x) >= 0.5 else 0


class SimpleLinearRegression:
    def __init__(self, lr=0.001, epochs=200):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0

    def fit(self, X, y):
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0
        n = len(X)

        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                pred = sum(w * x for w, x in zip(self.weights, xi)) + self.bias
                error = yi - pred
                for j in range(n_features):
                    self.weights[j] += self.lr * error * xi[j] / n
                self.bias += self.lr * error / n

    def predict(self, x):
        return sum(w * xi for w, xi in zip(self.weights, x)) + self.bias


def standardize(values):
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    std = math.sqrt(var) if var > 0 else 1.0
    return [(v - mean) / std for v in values], mean, std


def make_classification_data(n=300, seed=42):
    random.seed(seed)
    X = []
    y = []
    for _ in range(n):
        x1 = random.gauss(0, 1)
        x2 = random.gauss(0, 1)
        label = 1 if (x1 + x2 + random.gauss(0, 0.5)) > 0 else 0
        X.append([x1, x2])
        y.append(label)
    return X, y


def make_regression_data(n=200, seed=42):
    random.seed(seed)
    X = []
    y = []
    for _ in range(n):
        x1 = random.uniform(0, 10)
        x2 = random.uniform(0, 5)
        target = 3 * x1 + 2 * x2 + random.gauss(0, 2)
        X.append([x1, x2])
        y.append(target)
    return X, y


def make_imbalanced_data(n=300, minority_ratio=0.05, seed=42):
    random.seed(seed)
    X = []
    y = []
    for _ in range(n):
        if random.random() < minority_ratio:
            x1 = random.gauss(3, 0.5)
            x2 = random.gauss(3, 0.5)
            label = 1
        else:
            x1 = random.gauss(0, 1)
            x2 = random.gauss(0, 1)
            label = 0
        X.append([x1, x2])
        y.append(label)
    return X, y


if __name__ == "__main__":
    X_clf, y_clf = make_classification_data(300)

    print("=== Train/Validation/Test Split ===")
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X_clf, y_clf)
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"  Train class distribution: {sum(y_train)}/{len(y_train)} positive")
    print(f"  Val class distribution: {sum(y_val)}/{len(y_val)} positive")

    model = SimpleLogistic(lr=0.1, epochs=200)
    model.fit(X_train, y_train)

    print("\n=== Classification Metrics ===")
    y_pred = [model.predict(x) for x in X_test]
    tp, tn, fp, fn = confusion_matrix(y_test, y_pred)
    print(f"  Confusion matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"  Accuracy:  {accuracy(y_test, y_pred):.4f}")
    print(f"  Precision: {precision(y_test, y_pred):.4f}")
    print(f"  Recall:    {recall(y_test, y_pred):.4f}")
    print(f"  F1 Score:  {f1_score(y_test, y_pred):.4f}")

    y_scores = [model.predict_proba(x) for x in X_test]
    auc = auc_roc(y_test, y_scores)
    print(f"  AUC-ROC:   {auc:.4f}")

    print("\n=== K-Fold Cross-Validation (K=5) ===")
    cv_scores = cross_validate(
        X_clf, y_clf,
        model_fn=lambda: SimpleLogistic(lr=0.1, epochs=200),
        k=5,
        metric_fn=accuracy,
    )
    mean_cv = sum(cv_scores) / len(cv_scores)
    std_cv = math.sqrt(sum((s - mean_cv) ** 2 for s in cv_scores) / len(cv_scores))
    print(f"  Fold scores: {[round(s, 4) for s in cv_scores]}")
    print(f"  Mean: {mean_cv:.4f} (+/- {std_cv:.4f})")

    print("\n=== Stratified K-Fold Cross-Validation (K=5) ===")
    strat_scores = cross_validate(
        X_clf, y_clf,
        model_fn=lambda: SimpleLogistic(lr=0.1, epochs=200),
        k=5,
        metric_fn=accuracy,
        stratified=True,
    )
    strat_mean = sum(strat_scores) / len(strat_scores)
    strat_std = math.sqrt(sum((s - strat_mean) ** 2 for s in strat_scores) / len(strat_scores))
    print(f"  Fold scores: {[round(s, 4) for s in strat_scores]}")
    print(f"  Mean: {strat_mean:.4f} (+/- {strat_std:.4f})")

    print("\n=== Imbalanced Data: Why Accuracy Lies ===")
    X_imb, y_imb = make_imbalanced_data(300, minority_ratio=0.05)
    positives = sum(y_imb)
    print(f"  Class distribution: {positives} positive, {len(y_imb) - positives} negative ({positives/len(y_imb)*100:.1f}% positive)")

    always_negative = [0] * len(y_imb)
    print(f"  Always-negative baseline:")
    print(f"    Accuracy:  {accuracy(y_imb, always_negative):.4f}")
    print(f"    Precision: {precision(y_imb, always_negative):.4f}")
    print(f"    Recall:    {recall(y_imb, always_negative):.4f}")
    print(f"    F1 Score:  {f1_score(y_imb, always_negative):.4f}")

    X_tr_i, y_tr_i, X_v_i, y_v_i, X_te_i, y_te_i = train_val_test_split(X_imb, y_imb)
    model_imb = SimpleLogistic(lr=0.5, epochs=500)
    model_imb.fit(X_tr_i, y_tr_i)
    y_pred_imb = [model_imb.predict(x) for x in X_te_i]
    print(f"\n  Trained model on imbalanced data:")
    print(f"    Accuracy:  {accuracy(y_te_i, y_pred_imb):.4f}")
    print(f"    Precision: {precision(y_te_i, y_pred_imb):.4f}")
    print(f"    Recall:    {recall(y_te_i, y_pred_imb):.4f}")
    print(f"    F1 Score:  {f1_score(y_te_i, y_pred_imb):.4f}")

    print("\n=== Regression Metrics ===")
    X_reg, y_reg = make_regression_data(200)

    col0 = [x[0] for x in X_reg]
    col1 = [x[1] for x in X_reg]
    col0_s, m0, s0 = standardize(col0)
    col1_s, m1, s1 = standardize(col1)
    X_reg_scaled = [[col0_s[i], col1_s[i]] for i in range(len(X_reg))]

    X_tr_r, y_tr_r, X_v_r, y_v_r, X_te_r, y_te_r = train_val_test_split(X_reg_scaled, y_reg)
    reg_model = SimpleLinearRegression(lr=0.01, epochs=500)
    reg_model.fit(X_tr_r, y_tr_r)
    y_pred_r = [reg_model.predict(x) for x in X_te_r]

    print(f"  MSE:       {mse(y_te_r, y_pred_r):.4f}")
    print(f"  RMSE:      {rmse(y_te_r, y_pred_r):.4f}")
    print(f"  MAE:       {mae(y_te_r, y_pred_r):.4f}")
    print(f"  R-squared: {r_squared(y_te_r, y_pred_r):.4f}")

    mean_baseline = [sum(y_tr_r) / len(y_tr_r)] * len(y_te_r)
    print(f"\n  Mean baseline:")
    print(f"    MSE:       {mse(y_te_r, mean_baseline):.4f}")
    print(f"    R-squared: {r_squared(y_te_r, mean_baseline):.4f}")

    print("\n=== Learning Curve ===")
    sizes, train_sc, val_sc = learning_curve(
        X_clf, y_clf,
        model_fn=lambda: SimpleLogistic(lr=0.1, epochs=200),
        metric_fn=accuracy,
    )
    print(f"  {'Size':>6} {'Train':>8} {'Val':>8}")
    for s, tr, va in zip(sizes, train_sc, val_sc):
        print(f"  {s:>6} {tr:>8.4f} {va:>8.4f}")

    print("\n=== Statistical Model Comparison ===")
    model_a_scores = cross_validate(
        X_clf, y_clf,
        model_fn=lambda: SimpleLogistic(lr=0.1, epochs=100),
        k=5, metric_fn=accuracy,
    )
    model_b_scores = cross_validate(
        X_clf, y_clf,
        model_fn=lambda: SimpleLogistic(lr=0.1, epochs=500),
        k=5, metric_fn=accuracy,
    )
    diffs = [a - b for a, b in zip(model_a_scores, model_b_scores)]
    mean_diff = sum(diffs) / len(diffs)
    std_diff = math.sqrt(sum((d - mean_diff) ** 2 for d in diffs) / len(diffs))
    t_stat = mean_diff / (std_diff / math.sqrt(len(diffs))) if std_diff > 0 else 0.0
    print(f"  Model A (100 epochs) mean: {sum(model_a_scores)/len(model_a_scores):.4f}")
    print(f"  Model B (500 epochs) mean: {sum(model_b_scores)/len(model_b_scores):.4f}")
    print(f"  Mean difference: {mean_diff:.4f}")
    print(f"  Paired t-statistic: {t_stat:.4f}")
    print(f"  (|t| > 2.78 for significance at p<0.05 with df=4)")
```

## Ứng Dụng Thực Tế

Với scikit-learn, việc đánh giá đã được tích hợp sẵn vào workflow:

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold, learning_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, mean_squared_error, r2_score,
)
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
scores = cross_val_score(model, X, y, cv=StratifiedKFold(5), scoring="f1")
```

Các phiên bản tự triển khai từ đầu cho thấy chính xác cross-validation làm gì (không có phép màu nào cả, chỉ là các vòng for-loop và theo dõi index), mỗi metric được tính như thế nào (chỉ là đếm TP/FP/TN/FN), và vì sao stratification lại quan trọng (giữ nguyên tỉ lệ class trong mỗi fold). Các phiên bản thư viện bổ sung thêm khả năng chạy song song, nhiều tùy chọn scoring hơn, và khả năng tích hợp với pipeline.

## Kết Quả Bàn Giao

Bài học này tạo ra:
- `outputs/skill-evaluation.md` - một skill mô tả chiến lược đánh giá cho cả model classification và regression

## Bài Tập

1. Triển khai precision-recall curve: vẽ precision so với recall ở nhiều threshold khác nhau. Tính average precision (diện tích dưới đường cong PR). So sánh đường cong PR với đường cong ROC trên một dataset mất cân bằng và giải thích khi nào mỗi loại cung cấp nhiều thông tin hơn.
2. Xây dựng một vòng lặp nested cross-validation: vòng lặp ngoài đánh giá hiệu năng model, vòng lặp trong tune hyperparameter. Dùng nó để so sánh công bằng hai model mà không để rò rỉ dữ liệu validation vào quá trình đánh giá.
3. Triển khai một permutation test để so sánh model: xáo trộn nhãn, train lại, và đo hiệu năng. Lặp lại 100 lần để xây dựng một phân bố null (null distribution). Tính p-value cho hiệu năng model quan sát được so với phân bố này.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Overfitting | "Học thuộc lòng dữ liệu training" | Model nắm bắt cả nhiễu (noise) trong dữ liệu training, hoạt động tốt trên training nhưng kém trên dữ liệu chưa từng thấy |
| Cross-validation | "Kiểm tra trên các tập con khác nhau" | Luân phiên một cách có hệ thống phần dữ liệu nào được dùng để validation, lấy trung bình kết quả qua tất cả các lượt luân phiên |
| Precision | "Bao nhiêu dự đoán positive là đúng" | TP / (TP + FP): tỉ lệ các dự đoán positive thực sự là positive |
| Recall | "Bao nhiêu trường hợp positive thực tế mà chúng ta tìm ra được" | TP / (TP + FN): tỉ lệ các trường hợp positive thực tế được nhận diện đúng |
| AUC-ROC | "Model phân tách các class tốt đến mức nào" | Diện tích dưới đường cong true positive rate so với false positive rate qua mọi threshold, từ 0.5 (ngẫu nhiên) đến 1.0 (hoàn hảo) |
| R-squared | "Bao nhiêu phần phương sai được giải thích" | 1 - (tổng bình phương phần dư / tổng bình phương toàn phần): tỉ lệ phương sai của target được model nắm bắt |
| Data leakage | "Model đã gian lận" | Sử dụng thông tin trong quá trình training mà sẽ không có sẵn tại thời điểm dự đoán, dẫn đến đánh giá lạc quan quá mức |
| Learning curve | "Hiệu năng thay đổi thế nào khi có thêm dữ liệu" | Một biểu đồ điểm training và validation theo kích thước training set, hé lộ tình trạng underfitting hoặc overfitting |
| Stratified split | "Giữ tỉ lệ class cân bằng" | Split dữ liệu sao cho mỗi tập con có cùng tỉ lệ từng class như toàn bộ dataset |

## Đọc Thêm

- [scikit-learn Model Selection Guide](https://scikit-learn.org/stable/model_selection.html) - tài liệu tham khảo toàn diện về cross-validation, metric, và tune hyperparameter
- [Beyond Accuracy: Precision and Recall (Google ML Crash Course)](https://developers.google.com/machine-learning/crash-course/classification/precision-and-recall) - giải thích rõ ràng kèm ví dụ tương tác
- [A Survey of Cross-Validation Procedures (Arlot & Celisse, 2010)](https://projecteuclid.org/journals/statistics-surveys/volume-4/issue-none/A-survey-of-cross-validation-procedures-for-model-selection/10.1214/09-SS054.full) - trình bày chặt chẽ về khi nào và vì sao các chiến lược CV khác nhau hoạt động hiệu quả
