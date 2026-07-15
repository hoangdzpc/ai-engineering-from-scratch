# Feature Selection

> Nhiều feature hơn không có nghĩa là tốt hơn. Feature đúng mới là tốt hơn.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 2, Lessons 01-09, 08 (feature engineering)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Triển khai từ đầu các filter method (variance threshold, mutual information, chi-squared) và wrapper method (RFE, forward selection)
- Giải thích vì sao mutual information nắm bắt được các mối quan hệ phi tuyến (nonlinear) giữa feature và target mà correlation bỏ lỡ
- So sánh L1 regularization (embedded selection) với RFE (wrapper selection) và đánh giá đánh đổi về mặt tính toán giữa chúng
- Xây dựng một pipeline feature selection kết hợp nhiều phương pháp và chứng minh khả năng generalization được cải thiện trên dữ liệu held-out

## Vấn đề

Bạn có 500 feature. Model của bạn train chậm, overfit liên tục, và không ai giải thích được nó đã học được gì. Bạn thêm nhiều feature hơn với hy vọng cải thiện performance. Kết quả lại tệ hơn.

Đây chính là curse of dimensionality (lời nguyền chiều dữ liệu) đang diễn ra. Khi số lượng feature tăng, thể tích của không gian feature bùng nổ. Các data point trở nên thưa thớt. Khoảng cách giữa các điểm hội tụ lại gần nhau. Model cần lượng dữ liệu tăng theo cấp số nhân để tìm ra pattern thật sự. Các feature nhiễu (noise feature) lấn át các feature mang tín hiệu (signal feature). Overfitting trở thành điều mặc định.

Feature selection chính là liều thuốc giải. Loại bỏ nhiễu. Xóa bỏ sự dư thừa. Giữ lại những feature thực sự mang thông tin về target. Kết quả: train nhanh hơn, generalization tốt hơn, và có được model mà bạn thực sự có thể giải thích được.

Mục tiêu không phải là sử dụng toàn bộ thông tin sẵn có. Mục tiêu là sử dụng đúng thông tin.

## Khái niệm

### Ba nhóm phương pháp Feature Selection

Mọi phương pháp feature selection đều rơi vào một trong ba nhóm:

```mermaid
flowchart TD
    A[Feature Selection Methods] --> B[Filter Methods]
    A --> C[Wrapper Methods]
    A --> D[Embedded Methods]

    B --> B1["Variance Threshold"]
    B --> B2["Mutual Information"]
    B --> B3["Chi-squared Test"]
    B --> B4["Correlation Filtering"]

    C --> C1["Recursive Feature Elimination"]
    C --> C2["Forward Selection"]
    C --> C3["Backward Elimination"]

    D --> D1["L1 / Lasso Regularization"]
    D --> D2["Tree-based Importance"]
    D --> D3["Elastic Net"]
```

**Filter method** chấm điểm từng feature một cách độc lập bằng một thước đo thống kê. Chúng không dùng model. Nhanh, nhưng bỏ lỡ các tương tác giữa các feature (feature interaction).

**Wrapper method** train một model để đánh giá các tập con feature (feature subset). Chúng dùng performance của model làm điểm số. Kết quả tốt hơn, nhưng tốn kém vì phải train lại model nhiều lần.

**Embedded method** chọn feature như một phần của quá trình train model. L1 regularization đẩy weight về zero. Decision tree chia nhánh (split) dựa trên các feature hữu ích nhất. Việc lựa chọn diễn ra ngay trong lúc fit, không phải một bước riêng biệt.

### Variance Threshold

Đây là filter đơn giản nhất. Nếu một feature hầu như không biến thiên giữa các sample, nó gần như không mang thông tin gì.

Hãy xét một feature có giá trị 0.0 ở 999 trên 1000 sample. Variance của nó gần bằng 0. Không model nào có thể dùng nó để phân biệt giữa các class. Loại bỏ nó.

```
variance(x) = mean((x - mean(x))^2)
```

Đặt một ngưỡng (threshold, ví dụ 0.01). Loại bỏ mọi feature có variance thấp hơn ngưỡng đó. Cách này loại bỏ các feature hằng số hoặc gần như hằng số mà hoàn toàn không cần nhìn vào biến target.

Khi nào nên dùng: như một bước tiền xử lý (preprocessing) trước các phương pháp khác. Nó bắt được những feature rõ ràng vô dụng với chi phí gần như bằng không.

Hạn chế: một feature có thể có variance cao nhưng vẫn thuần túy là nhiễu. Variance threshold là điều kiện cần nhưng chưa đủ.

### Mutual Information

Mutual information đo lường việc biết giá trị của feature X giúp giảm bao nhiêu sự bất định (uncertainty) về target Y.

```
I(X; Y) = sum_x sum_y p(x, y) * log(p(x, y) / (p(x) * p(y)))
```

Nếu X và Y độc lập, p(x, y) = p(x) * p(y), nên số hạng log bằng 0 và I(X; Y) = 0. X càng cho biết nhiều thông tin về Y, mutual information càng cao.

Ưu điểm chính so với correlation: mutual information nắm bắt được các mối quan hệ phi tuyến. Một feature có thể có correlation bằng 0 với target nhưng lại có mutual information cao vì mối quan hệ giữa chúng là dạng bậc hai (quadratic) hoặc tuần hoàn (periodic).

Với các feature liên tục (continuous), hãy rời rạc hóa (discretize) chúng thành các bin trước (ước lượng dựa trên histogram). Số lượng bin ảnh hưởng đến ước lượng, quá ít bin sẽ mất thông tin, quá nhiều bin sẽ thêm nhiễu. Một lựa chọn phổ biến: sqrt(n) bin hoặc quy tắc Sturges (1 + log2(n)).

```mermaid
flowchart LR
    A[Feature X] --> B[Discretize into Bins]
    B --> C["Compute Joint Distribution p(x,y)"]
    C --> D["Compute MI = sum p(x,y) * log(p(x,y) / p(x)p(y))"]
    D --> E["Rank Features by MI Score"]
    E --> F[Select Top K]
```

### Recursive Feature Elimination (RFE)

RFE là một wrapper method. Nó dùng chính feature importance của model để loại bỏ dần dần:

1. Train model với toàn bộ feature
2. Xếp hạng feature theo mức độ quan trọng (coefficient đối với linear model, impurity reduction đối với tree)
3. Loại bỏ feature ít quan trọng nhất
4. Lặp lại cho đến khi còn lại số lượng feature mong muốn

```mermaid
flowchart TD
    A["Start: All N Features"] --> B["Train Model"]
    B --> C["Rank Feature Importances"]
    C --> D["Remove Least Important"]
    D --> E{"Features == Target Count?"}
    E -->|No| B
    E -->|Yes| F["Return Selected Features"]
```

RFE tính đến tương tác giữa các feature vì model nhìn thấy tất cả các feature còn lại cùng một lúc. Loại bỏ một feature sẽ thay đổi độ quan trọng của các feature khác. Điều này khiến nó kỹ lưỡng hơn các filter method.

Cái giá phải trả: bạn phải train model N trừ target lần. Với 500 feature và target là 10, đó là 490 lần chạy training. Với các model tốn kém, việc này rất chậm. Bạn có thể tăng tốc bằng cách loại bỏ nhiều feature mỗi bước (ví dụ loại bỏ 10% thấp nhất mỗi vòng).

### L1 (Lasso) Regularization

L1 regularization cộng thêm giá trị tuyệt đối của weight vào hàm loss:

```
loss = prediction_error + alpha * sum(|w_i|)
```

Tham số alpha kiểm soát mức độ mạnh mẽ khi cắt tỉa (prune) feature. Alpha càng cao, càng nhiều weight bị đưa về đúng bằng zero.

Vì sao lại đúng bằng zero? L1 penalty tạo ra một vùng ràng buộc (constraint region) hình thoi (diamond) trong không gian weight. Nghiệm tối ưu có xu hướng rơi vào một góc của hình thoi này, nơi một hoặc nhiều weight bằng zero. L2 regularization (ridge) tạo ra một vùng ràng buộc hình tròn, nơi weight co lại nhưng hiếm khi chạm zero.

Đây chính là embedded feature selection: model học trong quá trình train xem nên bỏ qua feature nào. Các feature có weight bằng zero coi như đã bị loại bỏ.

Ưu điểm: chỉ cần một lần train, xử lý được các feature tương quan với nhau (correlated feature, chọn một và đưa các feature còn lại về zero), đã được tích hợp sẵn trong hầu hết các implementation của linear model.

Hạn chế: chỉ hoạt động với linear model. Không thể nắm bắt được feature importance dạng phi tuyến.

### Tree-Based Feature Importance

Decision tree và các ensemble của nó (random forest, gradient boosting) tự nhiên xếp hạng feature. Mỗi lần split đều làm giảm impurity (Gini hoặc entropy đối với classification, variance đối với regression). Feature nào tạo ra mức giảm impurity lớn hơn thì quan trọng hơn.

Với một random forest có T cây:

```
importance(feature_j) = (1/T) * sum over all trees of
    sum over all nodes splitting on feature_j of
        (n_samples * impurity_decrease)
```

Điều này cho ra một điểm importance đã được chuẩn hóa (normalized) cho mỗi feature. Nó tự động xử lý được các mối quan hệ phi tuyến và tương tác giữa các feature.

Lưu ý: tree-based importance có xu hướng thiên vị (bias) các feature có nhiều giá trị duy nhất (cardinality cao). Một cột ID ngẫu nhiên sẽ trông có vẻ quan trọng vì nó chia (split) hoàn hảo mọi sample. Hãy dùng permutation importance như một bước kiểm tra để đảm bảo tính hợp lý (sanity check).

### Permutation Importance

Một phương pháp không phụ thuộc vào model (model-agnostic):

1. Train model và ghi lại performance nền (baseline) trên dữ liệu validation
2. Với mỗi feature: xáo trộn (shuffle) ngẫu nhiên giá trị của nó, đo mức độ sụt giảm performance
3. Mức sụt giảm càng lớn, feature đó càng quan trọng

Nếu xáo trộn một feature không làm hại performance, model không phụ thuộc vào nó. Nếu performance sụp đổ, feature đó là thiết yếu.

Permutation importance tránh được thiên vị về cardinality của tree-based importance. Nhưng nó chậm: cần một lần đánh giá đầy đủ cho mỗi feature, lặp lại nhiều lần để đảm bảo tính ổn định.

### Bảng so sánh

| Method | Type | Speed | Nonlinear | Feature Interactions |
|--------|------|-------|-----------|---------------------|
| Variance threshold | Filter | Very fast | No | No |
| Mutual information | Filter | Fast | Yes | No |
| Correlation filter | Filter | Fast | No | No |
| RFE | Wrapper | Slow | Depends on model | Yes |
| L1 / Lasso | Embedded | Fast | No (linear) | No |
| Tree importance | Embedded | Medium | Yes | Yes |
| Permutation importance | Model-agnostic | Slow | Yes | Yes |

### Sơ đồ ra quyết định

```mermaid
flowchart TD
    A[Start: Feature Selection] --> B{How many features?}
    B -->|"< 50"| C["Start with variance threshold + mutual information"]
    B -->|"50-500"| D["Variance threshold, then L1 or tree importance"]
    B -->|"> 500"| E["Variance threshold, then mutual info filter, then RFE on survivors"]

    C --> F{Using linear model?}
    D --> F
    E --> F

    F -->|Yes| G["L1 regularization for final selection"]
    F -->|No - trees| H["Tree importance + permutation importance"]
    F -->|No - other| I["RFE with your model"]

    G --> J[Validate: compare selected vs all features]
    H --> J
    I --> J

    J --> K{Performance improved?}
    K -->|Yes| L["Ship with selected features"]
    K -->|No| M["Try different method or keep all features"]
```

## Thực hành xây dựng

### Bước 1: Tạo dữ liệu tổng hợp (synthetic data) với cấu trúc feature đã biết trước

```python
import numpy as np


def make_feature_selection_data(n_samples=500, seed=42):
    rng = np.random.RandomState(seed)

    x1 = rng.randn(n_samples)
    x2 = rng.randn(n_samples)
    x3 = rng.randn(n_samples)
    x4 = x1 + 0.1 * rng.randn(n_samples)
    x5 = x2 + 0.1 * rng.randn(n_samples)

    informative = np.column_stack([x1, x2, x3, x4, x5])

    correlated = np.column_stack([
        x1 * 0.9 + 0.1 * rng.randn(n_samples),
        x2 * 0.8 + 0.2 * rng.randn(n_samples),
        x3 * 0.7 + 0.3 * rng.randn(n_samples),
        x1 * 0.5 + x2 * 0.5 + 0.1 * rng.randn(n_samples),
        x2 * 0.6 + x3 * 0.4 + 0.1 * rng.randn(n_samples),
    ])

    noise = rng.randn(n_samples, 10) * 0.5

    X = np.hstack([informative, correlated, noise])
    y = (2 * x1 - 1.5 * x2 + x3 + 0.5 * rng.randn(n_samples) > 0).astype(int)

    feature_names = (
        [f"info_{i}" for i in range(5)]
        + [f"corr_{i}" for i in range(5)]
        + [f"noise_{i}" for i in range(10)]
    )

    return X, y, feature_names
```

Chúng ta biết ground truth (sự thật nền): feature 0-4 mang tính thông tin (informative) (trong đó 3 và 4 là bản sao có tương quan của 0 và 1), feature 5-9 tương quan với các feature mang thông tin, feature 10-19 là nhiễu thuần túy. Một phương pháp lựa chọn tốt sẽ xếp hạng 0-4 cao nhất và 10-19 thấp nhất.

### Bước 2: Variance threshold

```python
def variance_threshold(X, threshold=0.01):
    variances = np.var(X, axis=0)
    mask = variances > threshold
    return mask, variances
```

### Bước 3: Mutual information (dạng rời rạc)

```python
def discretize(x, n_bins=10):
    min_val, max_val = x.min(), x.max()
    if max_val == min_val:
        return np.zeros_like(x, dtype=int)
    bin_edges = np.linspace(min_val, max_val, n_bins + 1)
    binned = np.digitize(x, bin_edges[1:-1])
    return binned


def mutual_information(X, y, n_bins=10):
    n_samples, n_features = X.shape
    mi_scores = np.zeros(n_features)

    y_vals, y_counts = np.unique(y, return_counts=True)
    p_y = y_counts / n_samples

    for f in range(n_features):
        x_binned = discretize(X[:, f], n_bins)
        x_vals, x_counts = np.unique(x_binned, return_counts=True)
        p_x = dict(zip(x_vals, x_counts / n_samples))

        mi = 0.0
        for xv in x_vals:
            for yi, yv in enumerate(y_vals):
                joint_mask = (x_binned == xv) & (y == yv)
                p_xy = np.sum(joint_mask) / n_samples
                if p_xy > 0:
                    mi += p_xy * np.log(p_xy / (p_x[xv] * p_y[yi]))
        mi_scores[f] = mi

    return mi_scores
```

### Bước 4: Recursive Feature Elimination

```python
def simple_logistic_importance(X, y, lr=0.1, epochs=100):
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0

    for _ in range(epochs):
        z = X @ w + b
        pred = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        error = pred - y
        w -= lr * (X.T @ error) / n_samples
        b -= lr * np.mean(error)

    return w, b


def rfe(X, y, n_features_to_select=5, lr=0.1, epochs=100):
    n_total = X.shape[1]
    remaining = list(range(n_total))
    rankings = np.ones(n_total, dtype=int)
    rank = n_total

    while len(remaining) > n_features_to_select:
        X_subset = X[:, remaining]
        w, _ = simple_logistic_importance(X_subset, y, lr, epochs)
        importances = np.abs(w)

        least_idx = np.argmin(importances)
        original_idx = remaining[least_idx]
        rankings[original_idx] = rank
        rank -= 1
        remaining.pop(least_idx)

    for idx in remaining:
        rankings[idx] = 1

    selected_mask = rankings == 1
    return selected_mask, rankings
```

### Bước 5: Feature selection với L1

```python
def soft_threshold(w, alpha):
    return np.sign(w) * np.maximum(np.abs(w) - alpha, 0)


def l1_feature_selection(X, y, alpha=0.1, lr=0.01, epochs=500):
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0

    for _ in range(epochs):
        z = X @ w + b
        pred = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        error = pred - y

        gradient_w = (X.T @ error) / n_samples
        gradient_b = np.mean(error)

        w -= lr * gradient_w
        w = soft_threshold(w, lr * alpha)
        b -= lr * gradient_b

    selected_mask = np.abs(w) > 1e-6
    return selected_mask, w
```

### Bước 6: Tree-based importance (decision tree đơn giản)

```python
def gini_impurity(y):
    if len(y) == 0:
        return 0.0
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return 1.0 - np.sum(probs ** 2)


def best_split(X, y, feature_idx):
    values = np.unique(X[:, feature_idx])
    if len(values) <= 1:
        return None, -1.0

    best_threshold = None
    best_gain = -1.0
    parent_gini = gini_impurity(y)
    n = len(y)

    for i in range(len(values) - 1):
        threshold = (values[i] + values[i + 1]) / 2.0
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask

        n_left = np.sum(left_mask)
        n_right = np.sum(right_mask)

        if n_left == 0 or n_right == 0:
            continue

        gain = parent_gini - (n_left / n) * gini_impurity(y[left_mask]) - (n_right / n) * gini_impurity(y[right_mask])

        if gain > best_gain:
            best_gain = gain
            best_threshold = threshold

    return best_threshold, best_gain


def tree_importance(X, y, n_trees=50, max_depth=5, seed=42):
    rng = np.random.RandomState(seed)
    n_samples, n_features = X.shape
    importances = np.zeros(n_features)

    for _ in range(n_trees):
        sample_idx = rng.choice(n_samples, size=n_samples, replace=True)
        feature_subset = rng.choice(n_features, size=max(1, int(np.sqrt(n_features))), replace=False)

        X_boot = X[sample_idx]
        y_boot = y[sample_idx]

        tree_imp = _build_tree_importance(X_boot, y_boot, feature_subset, max_depth)
        importances += tree_imp

    total = importances.sum()
    if total > 0:
        importances /= total

    return importances


def _build_tree_importance(X, y, feature_subset, max_depth, depth=0):
    n_features = X.shape[1]
    importances = np.zeros(n_features)

    if depth >= max_depth or len(np.unique(y)) <= 1 or len(y) < 4:
        return importances

    best_feature = None
    best_threshold = None
    best_gain = -1.0

    for f in feature_subset:
        threshold, gain = best_split(X, y, f)
        if gain > best_gain:
            best_gain = gain
            best_feature = f
            best_threshold = threshold

    if best_feature is None or best_gain <= 0:
        return importances

    importances[best_feature] += best_gain * len(y)

    left_mask = X[:, best_feature] <= best_threshold
    right_mask = ~left_mask

    importances += _build_tree_importance(X[left_mask], y[left_mask], feature_subset, max_depth, depth + 1)
    importances += _build_tree_importance(X[right_mask], y[right_mask], feature_subset, max_depth, depth + 1)

    return importances
```

### Bước 7: Chạy tất cả các phương pháp và so sánh

File code sẽ chạy cả năm phương pháp trên cùng một bộ dữ liệu tổng hợp và in ra một bảng so sánh cho thấy feature nào được mỗi phương pháp lựa chọn.

## Áp dụng thực tế

Với scikit-learn, feature selection đã được tích hợp sẵn vào pipeline:

```python
from sklearn.feature_selection import (
    VarianceThreshold,
    mutual_info_classif,
    RFE,
    SelectFromModel,
)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.ensemble import RandomForestClassifier

vt = VarianceThreshold(threshold=0.01)
X_filtered = vt.fit_transform(X)

mi_scores = mutual_info_classif(X, y)
top_k = np.argsort(mi_scores)[-10:]

rfe_selector = RFE(LogisticRegression(), n_features_to_select=10)
rfe_selector.fit(X, y)
X_rfe = rfe_selector.transform(X)

lasso_selector = SelectFromModel(Lasso(alpha=0.01))
lasso_selector.fit(X, y)
X_lasso = lasso_selector.transform(X)

rf = RandomForestClassifier(n_estimators=100)
rf.fit(X, y)
importances = rf.feature_importances_
```

Các implementation từ đầu (from-scratch) cho thấy chính xác điều gì đang diễn ra bên trong mỗi phương pháp. Variance threshold chỉ đơn giản là tính `var(X, axis=0)` rồi áp mask. Mutual information là việc đếm tần suất kết hợp (joint) và biên (marginal) trong một bảng contingency. RFE là một vòng lặp train, xếp hạng, rồi cắt tỉa. L1 là gradient descent với một bước soft-thresholding. Tree importance tích lũy mức giảm impurity qua các lần split. Không có phép màu nào cả, chỉ là thống kê và vòng lặp.

Các phiên bản sklearn bổ sung thêm độ ổn định (robustness) (ví dụ mutual_info_classif dùng ước lượng mật độ k-NN thay vì binning), tốc độ (implementation bằng C), và khả năng tích hợp pipeline.

## Sản phẩm đầu ra

Bài học này tạo ra:
- `outputs/skill-feature-selector.md`, một sơ đồ ra quyết định tham khảo nhanh để chọn đúng phương pháp feature selection

## Bài tập

1. **Forward selection**: triển khai phương pháp ngược lại với RFE. Bắt đầu với zero feature. Ở mỗi bước, thêm vào feature giúp cải thiện performance của model nhiều nhất. Dừng lại khi việc thêm feature không còn giúp ích nữa. So sánh các feature được chọn với kết quả của RFE. Cách nào nhanh hơn? Cách nào cho kết quả tốt hơn?

2. **Stability selection**: chạy L1 feature selection 50 lần, mỗi lần trên một tập con ngẫu nhiên 80% của dữ liệu, với các giá trị alpha hơi khác nhau. Đếm xem mỗi feature được chọn bao nhiêu lần. Các feature được chọn trong > 80% số lần chạy được coi là "ổn định" (stable). So sánh các feature ổn định với kết quả L1 selection chạy một lần duy nhất. Cách nào đáng tin cậy hơn?

3. **Phát hiện multicollinearity**: tính ma trận correlation cho tất cả các feature. Triển khai một hàm mà, với một ngưỡng correlation cho trước (ví dụ 0.9), loại bỏ một feature khỏi mỗi cặp feature có tương quan cao (giữ lại feature có mutual information cao hơn với target). Kiểm tra trên bộ dữ liệu tổng hợp và xác nhận rằng nó loại bỏ được các feature tương quan dư thừa.

4. **Pipeline feature selection**: nối tiếp variance threshold, mutual information filter, và RFE thành một pipeline duy nhất. Đầu tiên loại bỏ các feature có variance gần bằng zero, sau đó giữ lại top 50% theo mutual information, rồi chạy RFE trên các feature còn sống sót. So sánh pipeline này với việc chỉ chạy RFE một mình trên toàn bộ feature. Pipeline có nhanh hơn không? Nó có chính xác tương đương không?

5. **Permutation importance từ đầu**: triển khai permutation importance. Với mỗi feature, xáo trộn giá trị của nó 10 lần, đo mức sụt giảm trung bình của F1 score. So sánh thứ hạng này với tree-based importance. Tìm các trường hợp chúng không đồng thuận và giải thích tại sao (gợi ý: các feature tương quan với nhau).

## Thuật ngữ chính

| Thuật ngữ | Mọi người thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Filter method | "Chấm điểm feature một cách độc lập" | Một cách tiếp cận feature selection xếp hạng feature bằng một thước đo thống kê mà không cần train model, đánh giá từng feature một cách riêng lẻ |
| Wrapper method | "Dùng model để chọn feature" | Một cách tiếp cận feature selection đánh giá các tập con feature bằng cách train một model và dùng performance của nó làm tiêu chí lựa chọn |
| Embedded method | "Model tự chọn feature trong quá trình train" | Feature selection diễn ra như một phần của việc fit model, chẳng hạn L1 regularization đẩy weight về zero |
| Mutual information | "Một biến cho biết bao nhiêu về biến kia" | Một thước đo mức giảm bất định (uncertainty) về Y khi biết X, nắm bắt được cả sự phụ thuộc tuyến tính lẫn phi tuyến |
| Recursive Feature Elimination | "Train, xếp hạng, cắt tỉa, lặp lại" | Một wrapper method lặp đi lặp lại việc train model, loại bỏ feature ít quan trọng nhất, và lặp lại cho đến khi đạt được số lượng mục tiêu |
| L1 / Lasso regularization | "Penalty giết chết feature" | Cộng thêm tổng giá trị tuyệt đối của weight vào hàm loss, việc này đẩy weight của các feature không quan trọng về đúng bằng zero |
| Variance threshold | "Loại bỏ các feature hằng số" | Loại bỏ các feature có variance giữa các sample thấp hơn một ngưỡng xác định, lọc bỏ những feature không mang thông tin |
| Feature importance | "Feature nào quan trọng nhất" | Một điểm số cho biết mỗi feature đóng góp bao nhiêu vào dự đoán của model, được tính từ split gain (đối với tree) hoặc độ lớn coefficient (đối với linear model) |
| Permutation importance | "Xáo trộn và đo mức thiệt hại" | Đánh giá feature importance bằng cách xáo trộn ngẫu nhiên giá trị của từng feature và đo mức sụt giảm performance của model |
| Curse of dimensionality | "Quá nhiều feature, không đủ dữ liệu" | Hiện tượng khi thêm feature làm thể tích của không gian feature tăng theo cấp số nhân, khiến dữ liệu trở nên thưa thớt và khoảng cách mất đi ý nghĩa |

## Đọc thêm

- [An Introduction to Variable and Feature Selection (Guyon & Elisseeff, 2003)](https://jmlr.org/papers/v3/guyon03a.html), bài khảo sát nền tảng về các phương pháp feature selection, vẫn được tham chiếu rộng rãi cho đến nay
- [scikit-learn Feature Selection Guide](https://scikit-learn.org/stable/modules/feature_selection.html), tài liệu tham khảo thực tế cho các filter, wrapper, và embedded method kèm ví dụ code
- [Stability Selection (Meinshausen & Buhlmann, 2010)](https://arxiv.org/abs/0809.2932), kết hợp subsampling với feature selection để cho kết quả ổn định và có thể tái lập
- [Beware Default Random Forest Importances (Strobl et al., 2007)](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-8-25), chứng minh sự thiên vị về cardinality trong tree-based importance và đề xuất conditional importance như một giải pháp thay thế
