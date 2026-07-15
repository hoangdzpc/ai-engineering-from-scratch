# Bias-Variance Tradeoff

> Mọi sai số của mô hình đều đến từ một trong ba nguồn: bias, variance, hoặc noise. Bạn chỉ có thể kiểm soát hai nguồn đầu.

**Loại:** Học
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 2, Lesson 01-09 (kiến thức nền ML, regression, classification, evaluation)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Suy ra công thức phân rã bias-variance của expected prediction error và giải thích vai trò của irreducible noise
- Chẩn đoán một mô hình đang gặp vấn đề high bias hay high variance dựa trên pattern của training error và test error
- Giải thích cách các kỹ thuật regularization (L1, L2, dropout, early stopping) đánh đổi bias lấy variance
- Triển khai các thí nghiệm trực quan hóa bias-variance tradeoff qua các mô hình có độ phức tạp tăng dần

## Vấn đề

Bạn đã huấn luyện một mô hình. Nó có một mức error nào đó trên test data. Sai số đó đến từ đâu?

Nếu mô hình của bạn quá đơn giản (linear regression trên một dataset có dạng đường cong), nó sẽ luôn bỏ lỡ pattern thực sự. Đó là bias. Nếu mô hình quá phức tạp (đa thức bậc 20 trên 15 điểm dữ liệu), nó sẽ khớp hoàn hảo với training data nhưng lại cho ra các dự đoán khác biệt hoàn toàn trên dữ liệu mới. Đó là variance.

Bạn không thể giảm cả hai cùng lúc với một capacity mô hình cố định. Giảm bias thì variance tăng lên. Giảm variance thì bias tăng lên. Hiểu được sự đánh đổi này là kỹ năng chẩn đoán hữu ích nhất trong machine learning. Nó cho bạn biết nên làm mô hình phức tạp hơn hay đơn giản hơn, nên lấy thêm dữ liệu hay thiết kế feature tốt hơn, nên tăng hay giảm regularization.

## Khái niệm

### Bias: Sai số hệ thống

Bias đo mức độ lệch giữa dự đoán trung bình của mô hình so với giá trị thực. Nếu bạn huấn luyện cùng một mô hình trên nhiều training set khác nhau được lấy mẫu từ cùng một phân phối rồi lấy trung bình các dự đoán, bias chính là khoảng cách giữa trung bình đó và giá trị thực.

High bias nghĩa là mô hình quá cứng nhắc để nắm bắt pattern thực sự. Một đường thẳng khớp với một parabola sẽ luôn bỏ lỡ đường cong, dù bạn có cho nó bao nhiêu dữ liệu đi nữa. Đây là underfitting.

```
High bias (underfitting):
  Model always predicts roughly the same wrong thing.
  Training error: HIGH
  Test error: HIGH
  Gap between them: SMALL
```

### Variance: Độ nhạy với training data

Variance đo mức độ thay đổi của các dự đoán khi bạn huấn luyện trên các tập con dữ liệu khác nhau. Nếu những thay đổi nhỏ trong training set gây ra thay đổi lớn ở mô hình, variance sẽ cao.

High variance nghĩa là mô hình đang khớp với noise trong training data, chứ không phải tín hiệu (signal) nền tảng. Một đa thức bậc 20 sẽ đi xuyên qua từng điểm training nhưng dao động dữ dội giữa các điểm đó. Đây là overfitting.

```
High variance (overfitting):
  Model fits training data perfectly but fails on new data.
  Training error: LOW
  Test error: HIGH
  Gap between them: LARGE
```

### Công thức phân rã

Với bất kỳ điểm x nào, expected prediction error dưới squared loss được phân rã chính xác như sau:

```
Expected Error = Bias^2 + Variance + Irreducible Noise

where:
  Bias^2   = (E[f_hat(x)] - f(x))^2
  Variance = E[(f_hat(x) - E[f_hat(x)])^2]
  Noise    = E[(y - f(x))^2]             (sigma^2)
```

- `f(x)` là hàm thực (true function)
- `f_hat(x)` là dự đoán của mô hình
- `E[...]` là expectation (kỳ vọng) trên các training set khác nhau
- `y` là label quan sát được (hàm thực cộng với noise)

Thành phần noise là irreducible (không thể giảm được). Không mô hình nào có thể làm tốt hơn sigma^2 trên dữ liệu có noise. Nhiệm vụ của bạn là tìm ra sự cân bằng đúng giữa bias^2 và variance.

### Độ phức tạp mô hình so với sai số

```mermaid
graph LR
    A[Simple Model] -->|increase complexity| B[Sweet Spot]
    B -->|increase complexity| C[Complex Model]

    style A fill:#f9f,stroke:#333
    style B fill:#9f9,stroke:#333
    style C fill:#f99,stroke:#333
```

Đường cong hình chữ U kinh điển:

| Complexity | Bias | Variance | Total Error |
|-----------|------|----------|-------------|
| Too low | HIGH | LOW | HIGH (underfitting) |
| Just right | MODERATE | MODERATE | LOWEST |
| Too high | LOW | HIGH | HIGH (overfitting) |

### Regularization như một công cụ kiểm soát bias-variance

Regularization cố tình tăng bias để giảm variance. Nó ràng buộc mô hình để nó không thể "đuổi theo" noise.

- **L2 (Ridge):** Co các weight về gần 0. Vẫn giữ tất cả feature nhưng giảm mức độ ảnh hưởng của chúng.
- **L1 (Lasso):** Đẩy một số weight về đúng bằng 0. Thực hiện feature selection.
- **Dropout:** Vô hiệu hóa ngẫu nhiên các neuron trong quá trình huấn luyện. Buộc mô hình phải học các representation dư thừa (redundant).
- **Early stopping:** Dừng huấn luyện trước khi mô hình khớp hoàn toàn với training data.

Cường độ regularization (lambda, dropout rate, số epoch) trực tiếp kiểm soát vị trí của bạn trên đường cong bias-variance. Regularization càng mạnh thì bias càng cao, variance càng thấp.

### Double Descent: Góc nhìn hiện đại

Lý thuyết cổ điển nói rằng: sau sweet spot, độ phức tạp tăng thêm luôn có hại. Nhưng các nghiên cứu từ năm 2019 đã cho thấy một điều bất ngờ. Nếu bạn tiếp tục tăng model capacity vượt xa qua interpolation threshold (điểm mà mô hình có đủ tham số để khớp hoàn hảo training data), test error có thể giảm trở lại.

```mermaid
graph LR
    A[Underfit Zone] --> B[Classical Sweet Spot]
    B --> C[Interpolation Threshold]
    C --> D[Double Descent - Error Drops Again]

    style A fill:#fdd,stroke:#333
    style B fill:#dfd,stroke:#333
    style C fill:#fdd,stroke:#333
    style D fill:#dfd,stroke:#333
```

Hiện tượng "double descent" này giải thích tại sao các neural network được overparameterize cực mạnh (có số tham số lớn hơn nhiều so với số ví dụ huấn luyện) vẫn generalize tốt. Bias-variance tradeoff cổ điển không sai, nhưng nó chưa đầy đủ đối với chế độ (regime) hiện đại.

Những quan sát chính về double descent:
- Nó xảy ra ở linear model, decision tree, và neural network
- Nhiều dữ liệu hơn thực ra có thể gây hại trong vùng interpolation (sample-wise double descent)
- Huấn luyện nhiều epoch hơn cũng có thể gây ra hiện tượng này (epoch-wise double descent)
- Regularization làm mượt đỉnh (peak) nhưng không loại bỏ hoàn toàn nó

Tại sao điều này xảy ra? Tại interpolation threshold, mô hình chỉ vừa đủ capacity để khớp tất cả các điểm training. Nó bị ép vào một solution rất cụ thể đi xuyên qua từng điểm, và những nhiễu loạn nhỏ trong dữ liệu gây ra thay đổi lớn trong kết quả fit. Đây là nơi variance đạt đỉnh. Vượt qua threshold, mô hình có nhiều solution khả dĩ khớp hoàn hảo với dữ liệu. Learning algorithm (ví dụ gradient descent với implicit regularization) có xu hướng chọn solution đơn giản nhất trong số đó. Thiên hướng ngầm (implicit bias) hướng tới solution đơn giản này chính là lý do vì sao các mô hình overparameterized lại generalize tốt.

| Regime | Parameters vs Samples | Behavior |
|--------|----------------------|----------|
| Underparameterized | p << n | Classical tradeoff applies |
| Interpolation threshold | p ~ n | Variance peaks, test error spikes |
| Overparameterized | p >> n | Implicit regularization kicks in, test error drops |

Về mặt thực tiễn: nếu bạn đang dùng neural network hoặc large tree ensemble, đừng dừng lại ở interpolation threshold. Hoặc là ở lại hẳn phía dưới ngưỡng đó (với explicit regularization), hoặc đi hẳn qua bên kia. Vị trí tệ nhất là ngay tại threshold.

### Chẩn đoán mô hình của bạn

```mermaid
flowchart TD
    A[Compare train error vs test error] --> B{Large gap?}
    B -->|Yes| C[High variance - overfitting]
    B -->|No| D{Both errors high?}
    D -->|Yes| E[High bias - underfitting]
    D -->|No| F[Good fit]

    C --> G[More data / Regularize / Simpler model]
    E --> H[More features / Complex model / Less regularization]
    F --> I[Deploy]
```

| Symptom | Diagnosis | Fix |
|---------|-----------|-----|
| High train error, high test error | Bias | More features, complex model, less regularization |
| Low train error, high test error | Variance | More data, regularization, simpler model, dropout |
| Low train error, low test error | Good fit | Ship it |
| Train error decreasing, test error increasing | Overfitting in progress | Early stopping |

### Chiến lược thực tiễn

**Khi bias là vấn đề:**
- Thêm polynomial feature hoặc interaction feature
- Dùng mô hình linh hoạt hơn (tree ensemble thay vì linear)
- Giảm cường độ regularization
- Huấn luyện lâu hơn (nếu chưa hội tụ)

**Khi variance là vấn đề:**
- Lấy thêm training data
- Dùng bagging (random forest)
- Tăng regularization (lambda lớn hơn, dropout nhiều hơn)
- Feature selection (loại bỏ feature gây nhiễu)
- Dùng cross-validation để phát hiện sớm

### Ensemble Methods và giảm Variance

Ensemble method là công cụ thực tế nhất để chống lại variance.

**Bagging (Bootstrap Aggregating)** huấn luyện nhiều mô hình trên các bootstrap sample khác nhau của training data, sau đó lấy trung bình các dự đoán. Mỗi mô hình riêng lẻ có variance cao, nhưng trung bình của chúng có variance thấp hơn nhiều. Random forest chính là bagging áp dụng cho decision tree.

Tại sao nó hiệu quả về mặt toán học: nếu bạn lấy trung bình N dự đoán độc lập, mỗi dự đoán có variance sigma^2, thì variance của trung bình là sigma^2 / N. Các mô hình không thực sự độc lập (chúng đều nhìn thấy dữ liệu tương tự nhau), nên mức giảm không đạt đúng 1/N, nhưng vẫn đáng kể.

**Boosting** giảm bias bằng cách xây dựng các mô hình tuần tự, trong đó mỗi mô hình mới tập trung vào các sai số của ensemble tính đến thời điểm đó. Gradient boosting và AdaBoost là hai ví dụ chính. Boosting có thể overfit nếu bạn thêm quá nhiều mô hình, nên bạn cần early stopping hoặc regularization.

| Method | Primary Effect | Bias Change | Variance Change |
|--------|---------------|-------------|-----------------|
| Bagging | Reduces variance | No change | Decreases |
| Boosting | Reduces bias | Decreases | Can increase |
| Stacking | Reduces both | Depends on meta-learner | Depends on base models |
| Dropout | Implicit bagging | Slight increase | Decreases |

**Quy tắc thực tiễn:** nếu base model của bạn có high variance (tree sâu, đa thức bậc cao), hãy dùng bagging. Nếu base model có high bias (stump nông, linear model đơn giản), hãy dùng boosting.

### Learning Curves

Learning curve vẽ đồ thị training error và validation error theo kích thước training set. Đây là công cụ chẩn đoán thực tiễn nhất mà bạn có. Khác với một phép so sánh train/test đơn lẻ, learning curve cho bạn thấy quỹ đạo (trajectory) của mô hình và cho biết liệu thêm dữ liệu có giúp ích hay không.

```mermaid
flowchart TD
    subgraph HB["High Bias Learning Curve"]
        direction LR
        HB1["Small N: both errors high"]
        HB2["Large N: both errors converge to HIGH error"]
        HB1 --> HB2
    end

    subgraph HV["High Variance Learning Curve"]
        direction LR
        HV1["Small N: train low, test high (big gap)"]
        HV2["Large N: gap shrinks but slowly"]
        HV1 --> HV2
    end

    subgraph GF["Good Fit Learning Curve"]
        direction LR
        GF1["Small N: some gap"]
        GF2["Large N: both converge to LOW error"]
        GF1 --> GF2
    end
```

Cách đọc:

| Scenario | Training Error | Validation Error | Gap | What It Means | What to Do |
|----------|---------------|-----------------|-----|---------------|------------|
| High bias | High | High | Small | Model cannot capture the pattern | More features, complex model, less regularization |
| High variance | Low | High | Large | Model memorizes training data | More data, regularization, simpler model |
| Good fit | Moderate | Moderate | Small | Model generalizes well | Ship it |
| High variance, improving | Low | Decreasing with more data | Shrinking | Variance problem that data can fix | Collect more data |
| High bias, flat | High | High and flat | Small and flat | More data will NOT help | Change model architecture |

Điểm mấu chốt: nếu cả hai đường cong đã đi vào trạng thái phẳng (plateau) và gap nhỏ nhưng cả hai error đều cao, thêm dữ liệu là vô ích. Bạn cần một mô hình tốt hơn. Nếu gap lớn và vẫn đang thu hẹp, thêm dữ liệu sẽ có ích.

### Cách tạo Learning Curves

Có hai cách tiếp cận:

**Cách 1: Thay đổi kích thước training set, giữ nguyên mô hình.** Giữ cố định mô hình và hyperparameter. Huấn luyện trên các tập con của training data có kích thước tăng dần. Đo training error và validation error tại mỗi kích thước. Đây là learning curve tiêu chuẩn.

**Cách 2: Thay đổi độ phức tạp mô hình, giữ nguyên dữ liệu.** Giữ cố định dữ liệu. Quét (sweep) một tham số độ phức tạp (bậc đa thức, độ sâu tree, số layer). Đo training error và validation error tại mỗi mức độ phức tạp. Đây là validation curve và cho thấy trực tiếp bias-variance tradeoff.

Cả hai cách tiếp cận bổ trợ cho nhau. Cách đầu cho bạn biết thêm dữ liệu có giúp ích hay không. Cách thứ hai cho bạn biết một mô hình khác có giúp ích hay không. Hãy chạy cả hai trước khi ra quyết định cho bước tiếp theo.

```mermaid
flowchart TD
    A[Model underperforming] --> B[Generate learning curve]
    B --> C{Gap between train and val?}
    C -->|Large gap, val still decreasing| D[More data will help]
    C -->|Small gap, both high| E[More data will NOT help]
    C -->|Large gap, val flat| F[Regularize or simplify]
    E --> G[Generate validation curve]
    G --> H[Try more complex model]
```

```figure
bias-variance
```

## Xây dựng nó

Đoạn code trong `code/bias_variance.py` chạy toàn bộ thí nghiệm phân rã bias-variance. Dưới đây là cách tiếp cận, từng bước một.

### Bước 1: Sinh dữ liệu tổng hợp từ một hàm đã biết

Chúng ta dùng `f(x) = sin(1.5x) + 0.5x` với Gaussian noise. Việc biết trước hàm thực cho phép ta tính chính xác bias và variance.

```python
def true_function(x):
    return np.sin(1.5 * x) + 0.5 * x

def generate_data(n_samples=30, noise_std=0.5, x_range=(-3, 3), seed=None):
    rng = np.random.RandomState(seed)
    x = rng.uniform(x_range[0], x_range[1], n_samples)
    y = true_function(x) + rng.normal(0, noise_std, n_samples)
    return x, y
```

### Bước 2: Bootstrap Sampling và khớp đa thức

Với mỗi bậc đa thức, ta lấy nhiều bootstrap training set, khớp đa thức, và ghi lại các dự đoán trên một test grid cố định. Điều này cho ta một phân phối các dự đoán tại mỗi điểm test.

```python
def fit_polynomial(x_train, y_train, degree, lam=0.0):
    X = np.column_stack([x_train ** d for d in range(degree + 1)])
    if lam > 0:
        penalty = lam * np.eye(X.shape[1])
        penalty[0, 0] = 0
        w = np.linalg.solve(X.T @ X + penalty, X.T @ y_train)
    else:
        w = np.linalg.lstsq(X, y_train, rcond=None)[0]
    return w
```

Ta khớp trên 200 bootstrap sample khác nhau. Mỗi bootstrap sample được lấy từ cùng một phân phối nền nhưng chứa các điểm khác nhau.

### Bước 3: Tính phân rã Bias^2, Variance

Với 200 tập dự đoán tại mỗi điểm test, ta có thể tính trực tiếp công thức phân rã từ định nghĩa:

```python
mean_pred = predictions.mean(axis=0)
bias_sq = np.mean((mean_pred - y_true) ** 2)
variance = np.mean(predictions.var(axis=0))
total_error = np.mean(np.mean((predictions - y_true) ** 2, axis=1))
```

- `mean_pred` là E[f_hat(x)] ước tính từ các bootstrap sample
- `bias_sq` là bình phương khoảng cách giữa dự đoán trung bình và giá trị thực
- `variance` là độ phân tán trung bình của các dự đoán qua các bootstrap sample
- `total_error` xấp xỉ bằng bias^2 + variance + noise

### Bước 4: Learning Curves

Learning curve quét kích thước training set trong khi giữ nguyên độ phức tạp mô hình. Chúng cho thấy mô hình của bạn đang bị giới hạn bởi dữ liệu (data-limited) hay bị giới hạn bởi capacity (capacity-limited).

```python
def demo_learning_curves():
    sizes = [10, 15, 20, 30, 50, 75, 100, 150, 200, 300]
    degree = 5

    for n in sizes:
        train_errors = []
        test_errors = []
        for seed in range(50):
            x_train, y_train = generate_data(n_samples=n, seed=seed * 100)
            w = fit_polynomial(x_train, y_train, degree)
            train_pred = predict_polynomial(x_train, w)
            train_mse = np.mean((train_pred - y_train) ** 2)
            test_pred = predict_polynomial(x_test, w)
            test_mse = np.mean((test_pred - y_test) ** 2)
            train_errors.append(train_mse)
            test_errors.append(test_mse)
        # Average over runs gives the learning curve point
```

Với một mô hình high-variance (bậc 5 với ít dữ liệu), bạn sẽ thấy:
- Training error bắt đầu thấp và tăng lên khi có thêm dữ liệu khiến việc "học thuộc" (memorization) khó hơn
- Test error bắt đầu cao và giảm dần khi mô hình nhận được nhiều tín hiệu hơn
- Gap thu hẹp lại khi có thêm dữ liệu

Với một mô hình high-bias (bậc 1), cả hai error hội tụ nhanh về cùng một giá trị cao và thêm dữ liệu không giúp ích gì.

### Bước 5: Quét Regularization

Đoạn code cũng bao gồm `demo_regularization_sweep()`, hàm này cố định một đa thức bậc cao (bậc 15) và quét cường độ Ridge regularization từ 0.001 đến 100. Điều này cho thấy bias-variance tradeoff từ một góc nhìn khác: thay vì thay đổi độ phức tạp mô hình, ta thay đổi cường độ ràng buộc.

```python
def demo_regularization_sweep():
    alphas = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    for alpha in alphas:
        results = bias_variance_decomposition([15], lam=alpha)
        r = results[15]
        print(f"alpha={alpha:.3f}  bias={r['bias_sq']:.4f}  var={r['variance']:.4f}")
```

Ở alpha thấp, đa thức bậc 15 gần như không bị ràng buộc. Variance chiếm ưu thế vì mô hình đuổi theo noise trong từng bootstrap sample. Ở alpha cao, hình phạt (penalty) mạnh đến mức mô hình gần như trở thành một hàm hằng số. Bias chiếm ưu thế. Alpha tối ưu nằm giữa hai thái cực này.

Đây chính là đường cong hình chữ U tương tự khi thay đổi bậc đa thức, nhưng được kiểm soát bởi một nút vặn liên tục (continuous knob) thay vì rời rạc (discrete). Trong thực tế, regularization là cách được ưa chuộng hơn để kiểm soát tradeoff vì nó cho phép điều chỉnh tinh vi (fine-grained) mà không cần thay đổi tập feature.

## Sử dụng nó

sklearn cung cấp `learning_curve` và `validation_curve` để tự động hóa các chẩn đoán này mà không cần viết bootstrap loop.

### Validation Curve: Quét độ phức tạp mô hình

```python
from sklearn.model_selection import validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge

degrees = list(range(1, 16))
train_scores_all = []
val_scores_all = []

for d in degrees:
    pipe = make_pipeline(PolynomialFeatures(d), Ridge(alpha=0.01))
    train_scores, val_scores = validation_curve(
        pipe, X, y, param_name="polynomialfeatures__degree",
        param_range=[d], cv=5, scoring="neg_mean_squared_error"
    )
    train_scores_all.append(-train_scores.mean())
    val_scores_all.append(-val_scores.mean())
```

Cách này cho bạn trực tiếp đường cong bias-variance tradeoff. Nơi validation score tệ nhất so với train score, variance chiếm ưu thế. Nơi cả hai đều tệ, bias chiếm ưu thế.

### Learning Curve: Quét kích thước Training Set

```python
from sklearn.model_selection import learning_curve

pipe = make_pipeline(PolynomialFeatures(5), Ridge(alpha=0.01))
train_sizes, train_scores, val_scores = learning_curve(
    pipe, X, y, train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="neg_mean_squared_error"
)
train_mse = -train_scores.mean(axis=1)
val_mse = -val_scores.mean(axis=1)
```

Vẽ `train_mse` và `val_mse` theo `train_sizes`. Hình dạng đồ thị cho bạn biết mọi thứ về mô hình của mình.

### Cross-Validation với quét Regularization

```python
from sklearn.model_selection import cross_val_score

alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
for alpha in alphas:
    pipe = make_pipeline(PolynomialFeatures(10), Ridge(alpha=alpha))
    scores = cross_val_score(pipe, X, y, cv=5, scoring="neg_mean_squared_error")
    print(f"alpha={alpha:>7.3f}  MSE={-scores.mean():.4f} +/- {scores.std():.4f}")
```

Đoạn này quét cường độ regularization với một độ phức tạp mô hình cố định. Bạn sẽ thấy cùng một bias-variance tradeoff: alpha thấp nghĩa là high variance, alpha cao nghĩa là high bias.

### Tổng hợp lại: Một quy trình chẩn đoán hoàn chỉnh

Trong thực tế, bạn chạy các chẩn đoán này theo trình tự:

1. Huấn luyện mô hình của bạn. Tính train error và test error.
2. Nếu cả hai đều cao: bạn có vấn đề về bias. Chuyển thẳng sang bước 4.
3. Nếu train thấp nhưng test cao: bạn có vấn đề về variance. Tạo learning curve để xem thêm dữ liệu có giúp ích không. Nếu không, hãy regularize.
4. Tạo validation curve quét tham số độ phức tạp chính. Tìm sweet spot.
5. Tại sweet spot, tạo learning curve. Nếu gap vẫn còn lớn, bạn cần thêm dữ liệu hoặc regularization.
6. Thử Ridge/Lasso với các giá trị alpha khác nhau bằng `cross_val_score`. Chọn alpha có error cross-validated thấp nhất.

Việc này tốn 10-15 phút thời gian tính toán cho hầu hết các tabular dataset và tiết kiệm hàng giờ đoán mò.

## Triển khai nó

Bài học này tạo ra: `outputs/prompt-model-diagnostics.md`

## Bài tập

1. Chạy phép phân rã với `noise_std=0` (không có noise). Điều gì xảy ra với thành phần irreducible error? Độ phức tạp tối ưu có thay đổi không?

2. Tăng kích thước training set từ 30 lên 300. Điều này ảnh hưởng thế nào đến thành phần variance? Bậc đa thức tối ưu có dịch chuyển không?

3. Thêm L2 regularization (Ridge regression) vào thí nghiệm. Với một đa thức bậc cao cố định (bậc 15), quét lambda từ 0 đến 100. Vẽ đồ thị bias^2 và variance theo lambda.

4. Đổi hàm thực từ một đa thức sang `sin(x)`. Phép phân rã bias-variance thay đổi thế nào? Có còn một bậc tối ưu rõ ràng không?

5. Triển khai một bagging (bootstrap aggregating) wrapper đơn giản: huấn luyện 10 mô hình trên các bootstrap sample và lấy trung bình dự đoán. Chứng minh rằng điều này giảm variance mà không tăng bias nhiều.

## Thuật ngữ chính

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Bias | "Mô hình quá đơn giản" | Sai số hệ thống do các giả định sai. Khoảng cách giữa dự đoán trung bình của mô hình và giá trị thực. |
| Variance | "Mô hình đang overfitting" | Sai số do độ nhạy với training data. Mức độ thay đổi của dự đoán qua các training set khác nhau. |
| Irreducible error | "Noise trong dữ liệu" | Sai số do tính ngẫu nhiên trong quá trình sinh dữ liệu thực. Không mô hình nào có thể loại bỏ nó. |
| Underfitting | "Học chưa đủ" | Mô hình có high bias. Nó bỏ lỡ pattern thực ngay cả trên training data. |
| Overfitting | "Học thuộc dữ liệu" | Mô hình có high variance. Nó khớp với noise trong training data mà không generalize được. |
| Regularization | "Ràng buộc mô hình" | Thêm một hình phạt (penalty) để giảm độ phức tạp mô hình, đánh đổi bias lấy variance thấp hơn. |
| Double descent | "Thêm tham số có thể giúp ích" | Test error giảm trở lại khi model capacity vượt xa interpolation threshold. |
| Model complexity | "Mức độ linh hoạt của mô hình" | Khả năng của một mô hình khớp với các pattern bất kỳ. Được kiểm soát bởi architecture, feature, hoặc regularization. |

## Đọc thêm

- [Hastie, Tibshirani, Friedman: Elements of Statistical Learning, Ch. 7](https://hastie.su.domains/ElemStatLearn/) -- tài liệu tham khảo chính thống nhất về phân rã bias-variance
- [Belkin et al., Reconciling modern machine learning practice and the bias-variance trade-off (2019)](https://arxiv.org/abs/1812.11118) -- bài báo về double descent
- [Nakkiran et al., Deep Double Descent (2019)](https://arxiv.org/abs/1912.02292) -- double descent theo epoch và theo sample
- [Scott Fortmann-Roe: Understanding the Bias-Variance Tradeoff](http://scott.fortmann-roe.com/docs/BiasVariance.html) -- giải thích trực quan rõ ràng
