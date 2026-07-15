# Xử Lý Dữ Liệu Mất Cân Bằng (Imbalanced Data)

> Khi 99% dữ liệu của bạn là "bình thường," accuracy là một lời nói dối.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 2, Lessons 01-09 (đặc biệt là evaluation metrics)
**Thời gian:** ~90 phút

## Mục Tiêu Học Tập

- Cài đặt SMOTE từ đầu và giải thích synthetic oversampling khác gì so với duplication ngẫu nhiên
- Đánh giá các classifier trên dữ liệu mất cân bằng bằng F1, AUPRC, và Matthews Correlation Coefficient thay vì accuracy
- So sánh class weighting, threshold tuning, và các chiến lược resampling, rồi chọn cách tiếp cận phù hợp cho một tỉ lệ imbalance cho trước
- Xây dựng một pipeline hoàn chỉnh xử lý dữ liệu mất cân bằng, kết hợp SMOTE, class weights, và threshold optimization

## Vấn Đề

Bạn xây dựng một mô hình phát hiện gian lận (fraud detection). Nó đạt 99.9% accuracy. Bạn ăn mừng. Rồi bạn nhận ra nó dự đoán "not fraud" cho mọi giao dịch, không sót một cái nào.

Đây không phải là bug. Đây là điều hợp lý nhất mà mô hình có thể làm khi chỉ 0.1% giao dịch là gian lận. Mô hình học được rằng luôn đoán class đa số (majority class) sẽ tối thiểu hóa tổng lỗi. Nó đúng về mặt kỹ thuật và hoàn toàn vô dụng.

Chuyện này xảy ra ở mọi nơi mà classification thực sự có ý nghĩa. Chẩn đoán bệnh: tỉ lệ dương tính 1%. Xâm nhập mạng (network intrusion): 0.01% là tấn công. Lỗi sản xuất: 0.5% sản phẩm lỗi. Lọc spam: 20% là spam. Dự đoán churn: 5% khách hàng rời bỏ. Class thiểu số (minority class) càng quan trọng thì nó càng có xu hướng hiếm gặp.

Accuracy thất bại vì nó coi mọi dự đoán đúng là như nhau. Gắn nhãn đúng cho một giao dịch hợp lệ và bắt đúng một vụ gian lận đều được tính một điểm accuracy như nhau. Nhưng bắt được gian lận mới chính là lý do tồn tại của mô hình. Chúng ta cần các metric, kỹ thuật, và chiến lược huấn luyện buộc mô hình phải chú ý đến class hiếm nhưng quan trọng này.

## Khái Niệm

### Vì Sao Accuracy Thất Bại

Xét một dataset gồm 1000 mẫu: 990 negative, 10 positive. Một mô hình luôn dự đoán negative:

|  | Predicted Positive | Predicted Negative |
|--|---|---|
| Actually Positive | 0 (TP) | 10 (FN) |
| Actually Negative | 0 (FP) | 990 (TN) |

Accuracy = (0 + 990) / 1000 = 99.0%

Mô hình bắt được số 0 vụ gian lận. Số 0 ca bệnh. Số 0 lỗi sản phẩm. Nhưng accuracy nói 99%. Đây là lý do accuracy nguy hiểm đối với các bài toán mất cân bằng.

### Các Metric Tốt Hơn

**Precision** = TP / (TP + FP). Trong số tất cả những gì bị gắn cờ là positive, bao nhiêu phần thực sự đúng? Precision cao nghĩa là ít báo động giả (false alarm).

**Recall** = TP / (TP + FN). Trong số tất cả những gì thực sự là positive, chúng ta bắt được bao nhiêu? Recall cao nghĩa là ít bỏ sót positive.

**F1 Score** = 2 * precision * recall / (precision + recall). Trung bình điều hòa (harmonic mean). Phạt sự mất cân bằng cực đoan giữa precision và recall nặng hơn so với trung bình cộng.

**F-beta Score** = (1 + beta^2) * precision * recall / (beta^2 * precision + recall). Khi beta > 1, recall quan trọng hơn. Khi beta < 1, precision quan trọng hơn. F2 thường được dùng trong phát hiện gian lận (bỏ sót gian lận tệ hơn là báo động giả).

**AUPRC** (Area Under Precision-Recall Curve, diện tích dưới đường cong precision-recall). Giống AUC-ROC nhưng cung cấp nhiều thông tin hơn với dữ liệu mất cân bằng. Một classifier ngẫu nhiên có AUPRC bằng đúng tỉ lệ class positive (chứ không phải 0.5 như ROC). Điều này giúp việc cải thiện dễ nhìn thấy hơn.

**Matthews Correlation Coefficient** = (TP * TN - FP * FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)). Nằm trong khoảng -1 đến +1. Chỉ cho điểm cao khi mô hình làm tốt trên cả hai class. Cân bằng ngay cả khi kích thước các class chênh lệch rất lớn.

Với mô hình "luôn dự đoán negative" ở trên: precision = 0/0 (không xác định, thường được đặt bằng 0), recall = 0/10 = 0, F1 = 0, MCC = 0. Các metric này xác định đúng rằng mô hình vô giá trị.

### Pipeline Xử Lý Dữ Liệu Mất Cân Bằng

```mermaid
flowchart TD
    A[Imbalanced Dataset] --> B{Imbalance Ratio?}
    B -->|Mild: 80/20| C[Class Weights]
    B -->|Moderate: 95/5| D[SMOTE + Threshold Tuning]
    B -->|Severe: 99/1| E[SMOTE + Class Weights + Threshold]
    C --> F[Train Model]
    D --> F
    E --> F
    F --> G[Evaluate with F1 / AUPRC / MCC]
    G --> H{Good Enough?}
    H -->|No| I[Try Different Strategy]
    H -->|Yes| J[Deploy with Monitoring]
    I --> B
```

### SMOTE: Synthetic Minority Oversampling Technique

Random oversampling nhân bản (duplicate) các mẫu minority hiện có. Cách này có hiệu quả nhưng có nguy cơ overfitting vì mô hình nhìn thấy cùng những điểm giống hệt nhau lặp đi lặp lại.

SMOTE tạo ra các mẫu minority tổng hợp (synthetic) mới, hợp lý nhưng không phải bản sao. Thuật toán:

1. Với mỗi mẫu minority x, tìm k neighbor gần nhất của nó trong số các mẫu minority khác
2. Chọn ngẫu nhiên một neighbor
3. Tạo một mẫu mới nằm trên đoạn thẳng nối giữa x và neighbor đó

Công thức: `new_sample = x + random(0, 1) * (neighbor - x)`

Cách này nội suy (interpolate) giữa các điểm minority thật, tạo ra các mẫu trong cùng vùng của không gian đặc trưng (feature space) mà không chỉ đơn thuần sao chép dữ liệu có sẵn.

```mermaid
flowchart LR
    subgraph Original["Original Minority Points"]
        P1["x1 (1.0, 2.0)"]
        P2["x2 (1.5, 2.5)"]
        P3["x3 (2.0, 1.5)"]
    end
    subgraph SMOTE["SMOTE Generation"]
        direction TB
        S1["Pick x1, neighbor x2"]
        S2["random t = 0.4"]
        S3["new = x1 + 0.4*(x2-x1)"]
        S4["new = (1.2, 2.2)"]
        S1 --> S2 --> S3 --> S4
    end
    Original --> SMOTE
    subgraph Result["Augmented Set"]
        R1["x1 (1.0, 2.0)"]
        R2["x2 (1.5, 2.5)"]
        R3["x3 (2.0, 1.5)"]
        R4["synthetic (1.2, 2.2)"]
    end
    SMOTE --> Result
```

### So Sánh Các Chiến Lược Sampling

**Random Oversampling**: nhân bản các mẫu minority cho đến khi bằng số lượng majority.
- Ưu điểm: đơn giản, không mất thông tin
- Nhược điểm: các bản sao y hệt gây overfitting, tăng thời gian huấn luyện

**Random Undersampling**: bỏ bớt các mẫu majority cho đến khi bằng số lượng minority.
- Ưu điểm: huấn luyện nhanh, đơn giản
- Nhược điểm: bỏ đi dữ liệu majority có thể hữu ích, phương sai (variance) cao hơn

**SMOTE**: tạo các mẫu minority tổng hợp bằng nội suy.
- Ưu điểm: sinh ra các điểm dữ liệu mới, giảm overfitting so với random oversampling
- Nhược điểm: có thể tạo ra các mẫu nhiễu gần decision boundary, không tính đến phân bố của class majority

| Strategy | Data Changed | Risk | When to Use |
|----------|-------------|------|-------------|
| Oversample | Minority duplicated | Overfitting | Small datasets, moderate imbalance |
| Undersample | Majority removed | Information loss | Large datasets, want fast training |
| SMOTE | Synthetic minority added | Boundary noise | Moderate imbalance, enough minority samples for k-NN |

### Class Weights

Thay vì thay đổi dữ liệu, hãy thay đổi cách mô hình xử lý lỗi. Gán trọng số (weight) cao hơn cho việc phân loại sai class minority.

Với một bài toán nhị phân gồm 950 mẫu negative và 50 mẫu positive:
- Weight cho class negative = n_samples / (2 * n_negative) = 1000 / (2 * 950) = 0.526
- Weight cho class positive = n_samples / (2 * n_positive) = 1000 / (2 * 50) = 10.0

Class positive nhận trọng số gấp 19 lần. Phân loại sai một mẫu positive có "giá" tương đương với việc phân loại sai 19 mẫu negative. Mô hình bị buộc phải chú ý đến class minority.

Trong logistic regression, điều này làm thay đổi hàm loss:

```
weighted_loss = -sum(w_i * [y_i * log(p_i) + (1-y_i) * log(1-p_i)])
```

trong đó w_i phụ thuộc vào class của mẫu i.

Về mặt kỳ vọng (in expectation), class weights tương đương về mặt toán học với oversampling, nhưng không tạo ra điểm dữ liệu mới. Điều này khiến chúng nhanh hơn và tránh được nguy cơ overfitting do dữ liệu bị nhân bản.

### Threshold Tuning

Hầu hết các classifier xuất ra một xác suất (probability). Ngưỡng (threshold) mặc định là 0.5: nếu P(positive) >= 0.5, dự đoán positive. Nhưng 0.5 là một con số tùy tiện. Khi các class mất cân bằng, threshold tối ưu thường thấp hơn nhiều.

Quy trình:
1. Huấn luyện một mô hình
2. Lấy xác suất dự đoán trên validation set
3. Quét (sweep) threshold từ 0.0 đến 1.0
4. Tính F1 (hoặc metric bạn chọn) tại mỗi threshold
5. Chọn threshold tối đa hóa metric của bạn

```mermaid
flowchart LR
    A[Model] --> B[Predict Probabilities]
    B --> C[Sweep Thresholds 0.0 to 1.0]
    C --> D[Compute F1 at Each]
    D --> E[Pick Best Threshold]
    E --> F[Use in Production]
```

Một mô hình có thể xuất ra P(fraud) = 0.15 cho một giao dịch gian lận. Ở threshold 0.5, giao dịch này bị phân loại là not fraud. Ở threshold 0.10, nó được bắt đúng. Việc hiệu chỉnh xác suất (probability calibration) không quan trọng bằng thứ hạng (ranking) của nó, miễn là fraud nhận được xác suất cao hơn non-fraud thì luôn tồn tại một threshold có thể tách chúng ra.

### Cost-Sensitive Learning

Đây là sự tổng quát hóa của class weights. Thay vì dùng cost đồng nhất, ta gán các cost phân loại sai cụ thể:

| | Predict Positive | Predict Negative |
|--|---|---|
| Actually Positive | 0 (correct) | C_FN = 100 |
| Actually Negative | C_FP = 1 | 0 (correct) |

Bỏ sót một giao dịch gian lận (FN) có cost gấp 100 lần một báo động giả (FP). Mô hình tối ưu cho tổng cost, chứ không phải tổng số lỗi.

Đây là cách tiếp cận có nguyên tắc nhất khi bạn có thể ước lượng cost thực tế. Một ca chẩn đoán ung thư bị bỏ sót có cost rất khác so với một báo động giả dẫn đến sinh thiết (biopsy) thừa. Việc làm rõ các cost này buộc ta phải đánh đổi (tradeoff) đúng cách.

### Sơ Đồ Ra Quyết Định

```mermaid
flowchart TD
    A[Start: Imbalanced Dataset] --> B{How imbalanced?}
    B -->|"< 70/30"| C["Mild: try class weights first"]
    B -->|"70/30 to 95/5"| D["Moderate: SMOTE + class weights"]
    B -->|"> 95/5"| E["Severe: combine multiple strategies"]
    C --> F{Enough data?}
    D --> F
    E --> F
    F -->|"< 1000 samples"| G["Oversample or SMOTE, avoid undersampling"]
    F -->|"1000-10000"| H["SMOTE + threshold tuning"]
    F -->|"> 10000"| I["Undersampling OK, or class weights"]
    G --> J[Train + Evaluate with F1/AUPRC]
    H --> J
    I --> J
    J --> K{Recall high enough?}
    K -->|No| L[Lower threshold]
    K -->|Yes| M{Precision acceptable?}
    M -->|No| N[Raise threshold or add features]
    M -->|Yes| O[Ship it]
```

```figure
class-imbalance
```

## Xây Dựng

### Bước 1: Tạo một dataset mất cân bằng

```python
import numpy as np


def make_imbalanced_data(n_majority=950, n_minority=50, seed=42):
    rng = np.random.RandomState(seed)

    X_maj = rng.randn(n_majority, 2) * 1.0 + np.array([0.0, 0.0])
    X_min = rng.randn(n_minority, 2) * 0.8 + np.array([2.5, 2.5])

    X = np.vstack([X_maj, X_min])
    y = np.concatenate([np.zeros(n_majority), np.ones(n_minority)])

    shuffle_idx = rng.permutation(len(y))
    return X[shuffle_idx], y[shuffle_idx]
```

### Bước 2: SMOTE từ đầu

```python
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def find_k_neighbors(X, idx, k):
    distances = []
    for i in range(len(X)):
        if i == idx:
            continue
        d = euclidean_distance(X[idx], X[i])
        distances.append((i, d))
    distances.sort(key=lambda x: x[1])
    return [d[0] for d in distances[:k]]


def smote(X_minority, k=5, n_synthetic=100, seed=42):
    rng = np.random.RandomState(seed)
    n_samples = len(X_minority)
    k = min(k, n_samples - 1)
    synthetic = []

    for _ in range(n_synthetic):
        idx = rng.randint(0, n_samples)
        neighbors = find_k_neighbors(X_minority, idx, k)
        neighbor_idx = neighbors[rng.randint(0, len(neighbors))]
        t = rng.random()
        new_point = X_minority[idx] + t * (X_minority[neighbor_idx] - X_minority[idx])
        synthetic.append(new_point)

    return np.array(synthetic)
```

### Bước 3: Random oversampling và undersampling

```python
def random_oversample(X, y, seed=42):
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()

    X_resampled = list(X)
    y_resampled = list(y)

    for cls, count in zip(classes, counts):
        if count < max_count:
            cls_indices = np.where(y == cls)[0]
            n_needed = max_count - count
            chosen = rng.choice(cls_indices, size=n_needed, replace=True)
            X_resampled.extend(X[chosen])
            y_resampled.extend(y[chosen])

    X_out = np.array(X_resampled)
    y_out = np.array(y_resampled)
    shuffle = rng.permutation(len(y_out))
    return X_out[shuffle], y_out[shuffle]


def random_undersample(X, y, seed=42):
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    min_count = counts.min()

    X_resampled = []
    y_resampled = []

    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        chosen = rng.choice(cls_indices, size=min_count, replace=False)
        X_resampled.extend(X[chosen])
        y_resampled.extend(y[chosen])

    X_out = np.array(X_resampled)
    y_out = np.array(y_resampled)
    shuffle = rng.permutation(len(y_out))
    return X_out[shuffle], y_out[shuffle]
```

### Bước 4: Logistic regression với class weights

```python
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def logistic_regression_weighted(X, y, weights, lr=0.01, epochs=200):
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0

    for _ in range(epochs):
        z = X @ w + b
        pred = sigmoid(z)
        error = pred - y
        weighted_error = error * weights

        gradient_w = (X.T @ weighted_error) / n_samples
        gradient_b = np.mean(weighted_error)

        w -= lr * gradient_w
        b -= lr * gradient_b

    return w, b


def compute_class_weights(y):
    classes, counts = np.unique(y, return_counts=True)
    n_samples = len(y)
    n_classes = len(classes)
    weight_map = {}
    for cls, count in zip(classes, counts):
        weight_map[cls] = n_samples / (n_classes * count)
    return np.array([weight_map[yi] for yi in y])
```

### Bước 5: Threshold tuning

```python
def find_optimal_threshold(y_true, y_probs, metric="f1"):
    best_threshold = 0.5
    best_score = -1.0

    for threshold in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_probs >= threshold).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))

        if metric == "f1":
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        elif metric == "recall":
            score = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        elif metric == "precision":
            score = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold, best_score
```

### Bước 6: Các hàm evaluation

```python
def confusion_matrix_values(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    return tp, tn, fp, fn


def compute_metrics(y_true, y_pred):
    tp, tn, fp, fn = confusion_matrix_values(y_true, y_pred)
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
    }
```

### Bước 7: So sánh tất cả các cách tiếp cận

```python
X, y = make_imbalanced_data(950, 50, seed=42)
split = int(0.8 * len(y))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Baseline: no treatment
w_base, b_base = logistic_regression_weighted(
    X_train, y_train, np.ones(len(y_train)), lr=0.1, epochs=300
)
probs_base = sigmoid(X_test @ w_base + b_base)
preds_base = (probs_base >= 0.5).astype(int)

# Oversampled
X_over, y_over = random_oversample(X_train, y_train)
w_over, b_over = logistic_regression_weighted(
    X_over, y_over, np.ones(len(y_over)), lr=0.1, epochs=300
)
preds_over = (sigmoid(X_test @ w_over + b_over) >= 0.5).astype(int)

# SMOTE
minority_mask = y_train == 1
X_minority = X_train[minority_mask]
synthetic = smote(X_minority, k=5, n_synthetic=len(y_train) - 2 * int(minority_mask.sum()))
X_smote = np.vstack([X_train, synthetic])
y_smote = np.concatenate([y_train, np.ones(len(synthetic))])
w_sm, b_sm = logistic_regression_weighted(
    X_smote, y_smote, np.ones(len(y_smote)), lr=0.1, epochs=300
)
preds_smote = (sigmoid(X_test @ w_sm + b_sm) >= 0.5).astype(int)

# Class weights
sample_weights = compute_class_weights(y_train)
w_cw, b_cw = logistic_regression_weighted(
    X_train, y_train, sample_weights, lr=0.1, epochs=300
)
probs_cw = sigmoid(X_test @ w_cw + b_cw)
preds_cw = (probs_cw >= 0.5).astype(int)

# Threshold tuning (tune on held-out validation set, not test set)
probs_val = sigmoid(X_val @ w_cw + b_cw)
best_thresh, best_f1 = find_optimal_threshold(y_val, probs_val, metric="f1")
preds_thresh = (probs_cw >= best_thresh).astype(int)
```

File code chạy toàn bộ nội dung này trong một script duy nhất và in ra kết quả.

## Ứng Dụng

Với scikit-learn và imbalanced-learn, các kỹ thuật này chỉ gói gọn trong một dòng lệnh:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y)

model_weighted = LogisticRegression(class_weight="balanced")
model_weighted.fit(X_train, y_train)
print(classification_report(y_test, model_weighted.predict(X_test)))

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
model_smote = LogisticRegression()
model_smote.fit(X_resampled, y_resampled)
print(classification_report(y_test, model_smote.predict(X_test)))

pipeline = Pipeline([
    ("smote", SMOTE()),
    ("model", LogisticRegression(class_weight="balanced")),
])
pipeline.fit(X_train, y_train)
print(classification_report(y_test, pipeline.predict(X_test)))
```

Các bản cài đặt từ đầu (from-scratch) cho thấy chính xác từng kỹ thuật làm gì. SMOTE chỉ đơn giản là nội suy k-NN trên class minority. Class weights nhân vào hàm loss. Threshold tuning chỉ là một vòng lặp for quét qua các ngưỡng cắt. Không có gì huyền bí cả.

## Triển Khai

Lesson này tạo ra:
- `outputs/skill-imbalanced-data.md` - một checklist ra quyết định để xử lý các bài toán classification mất cân bằng

## Bài Tập

1. **Borderline-SMOTE**: chỉnh sửa bản cài đặt SMOTE để chỉ sinh các mẫu tổng hợp cho các điểm minority nằm gần decision boundary (những điểm mà k-nearest neighbor của nó bao gồm cả các mẫu majority class). So sánh kết quả với SMOTE tiêu chuẩn trên một dataset mà các class chồng lấn (overlap) nhau.

2. **Tối ưu hóa cost matrix**: cài đặt cost-sensitive learning trong đó cost matrix là một tham số. Viết một hàm nhận vào một cost matrix và trả về các dự đoán tối ưu để tối thiểu hóa expected cost. Thử nghiệm với các tỉ lệ cost khác nhau (1:10, 1:100, 1:1000) và vẽ đồ thị cho thấy tradeoff giữa precision và recall thay đổi thế nào.

3. **Hiệu chỉnh threshold (threshold calibration)**: cài đặt Platt scaling (fit một logistic regression trên đầu ra thô của mô hình để tạo ra xác suất đã hiệu chỉnh). So sánh đường cong precision-recall trước và sau khi hiệu chỉnh. Chứng minh rằng việc hiệu chỉnh không làm thay đổi thứ hạng (AUC vẫn giữ nguyên) nhưng khiến các xác suất có ý nghĩa hơn.

4. **Ensemble với balanced bagging**: huấn luyện nhiều mô hình, mỗi mô hình trên một bootstrap sample cân bằng (toàn bộ minority + một tập con ngẫu nhiên của majority). Lấy trung bình các dự đoán của chúng. So sánh cách tiếp cận này với một mô hình đơn dùng SMOTE. Đo cả performance lẫn variance qua các lần chạy.

5. **Thí nghiệm tỉ lệ imbalance**: lấy một dataset cân bằng và tăng dần tỉ lệ imbalance (50/50, 70/30, 90/10, 95/5, 99/1). Với mỗi tỉ lệ, huấn luyện có và không có SMOTE. Vẽ đồ thị F1 theo tỉ lệ imbalance cho cả hai cách tiếp cận. Ở tỉ lệ nào thì SMOTE bắt đầu tạo ra sự khác biệt đáng kể?

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Class imbalance | "Một class có nhiều mẫu hơn hẳn" | Phân bố các class trong dataset lệch đáng kể, khiến mô hình thiên vị class đa số |
| SMOTE | "Synthetic oversampling" | Tạo ra các mẫu minority mới bằng cách nội suy giữa các mẫu minority hiện có và k-nearest minority neighbor của chúng |
| Class weights | "Làm cho lỗi trên class hiếm đắt hơn" | Nhân hàm loss với các trọng số riêng theo từng class để mô hình phạt nặng hơn khi phân loại sai class minority |
| Threshold tuning | "Dịch chuyển decision boundary" | Thay đổi ngưỡng cắt xác suất dùng cho classification từ mặc định 0.5 sang một giá trị tối ưu hóa metric mong muốn |
| Precision-recall tradeoff | "Không thể có cả hai" | Hạ threshold sẽ bắt được nhiều positive hơn (recall cao hơn) nhưng cũng gắn cờ nhiều false positive hơn (precision thấp hơn), và ngược lại |
| AUPRC | "Diện tích dưới đường cong PR" | Tóm gọn đường cong precision-recall thành một con số duy nhất; cung cấp nhiều thông tin hơn AUC-ROC khi các class mất cân bằng nghiêm trọng |
| Matthews Correlation Coefficient | "Metric cân bằng" | Một hệ số tương quan giữa nhãn dự đoán và nhãn thực tế, chỉ cho điểm cao khi mô hình hoạt động tốt trên cả hai class |
| Cost-sensitive learning | "Các lỗi khác nhau có cost khác nhau" | Đưa các cost phân loại sai trong thực tế vào mục tiêu huấn luyện để mô hình tối ưu cho tổng cost, chứ không phải số lượng lỗi |
| Random oversampling | "Nhân bản class minority" | Lặp lại các mẫu class minority để cân bằng số lượng giữa các class; đơn giản nhưng có nguy cơ overfitting vào các điểm bị nhân bản |

## Đọc Thêm

- [SMOTE: Synthetic Minority Over-sampling Technique (Chawla et al., 2002)](https://arxiv.org/abs/1106.1813) - bài báo gốc về SMOTE, vẫn là công trình được trích dẫn nhiều nhất về imbalanced learning
- [Learning from Imbalanced Data (He & Garcia, 2009)](https://ieeexplore.ieee.org/document/5128907) - bài khảo sát toàn diện về sampling, cost-sensitive, và các cách tiếp cận thuật toán
- [imbalanced-learn documentation](https://imbalanced-learn.org/stable/) - thư viện Python với các biến thể SMOTE, chiến lược undersampling, và tích hợp pipeline
- [The Precision-Recall Plot Is More Informative than the ROC Plot (Saito & Rehmsmeier, 2015)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432) - khi nào và tại sao nên ưu tiên đường cong PR hơn ROC cho các bài toán mất cân bằng
