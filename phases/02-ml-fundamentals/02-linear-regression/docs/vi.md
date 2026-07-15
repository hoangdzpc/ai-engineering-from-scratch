# Linear Regression

> Linear regression vẽ đường thẳng phù hợp nhất xuyên qua dữ liệu của bạn. Đây là bài "hello world" của machine learning.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 1 (Linear Algebra, Calculus, Optimization), Phase 2 Lesson 1
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Suy ra các quy tắc cập nhật gradient descent cho mean squared error và cài đặt linear regression từ đầu
- So sánh gradient descent và normal equation về độ phức tạp tính toán và khi nào nên dùng cái nào
- Xây dựng mô hình multiple linear regression với feature standardization và diễn giải các trọng số (weight) đã học được
- Giải thích cách Ridge regression (L2 regularization) ngăn overfitting bằng cách phạt các trọng số lớn

## Bài toán

Bạn có dữ liệu: diện tích nhà và giá bán của chúng. Bạn muốn dự đoán giá của một căn nhà mới dựa trên diện tích. Bạn có thể ước lượng bằng mắt trên biểu đồ scatter, nhưng bạn cần một công thức. Bạn cần một đường thẳng khớp tốt nhất với dữ liệu để có thể thay vào bất kỳ diện tích nào và nhận được dự đoán giá.

Linear regression cho bạn đường thẳng đó. Quan trọng hơn, nó giới thiệu toàn bộ vòng lặp huấn luyện của ML: định nghĩa một model, định nghĩa một cost function, tối ưu các tham số (parameter). Mọi thuật toán ML đều tuân theo cùng một khuôn mẫu này. Hãy nắm vững nó ở đây với trường hợp đơn giản nhất, và bạn sẽ nhận ra nó ở khắp mọi nơi sau này.

Đây không chỉ là bài toán đơn giản. Linear regression được dùng trong các hệ thống production thực tế cho demand forecasting, phân tích A/B test, financial modeling, và làm baseline cho mọi bài toán regression.

## Khái niệm

### Model

Linear regression giả định có một quan hệ tuyến tính giữa đầu vào (x) và đầu ra (y):

```
y = wx + b
```

- `w` (weight/slope): y thay đổi bao nhiêu khi x tăng thêm 1
- `b` (bias/intercept): giá trị của y khi x = 0

Với nhiều đầu vào (feature), công thức mở rộng thành:

```
y = w1*x1 + w2*x2 + ... + wn*xn + b
```

Hoặc viết dưới dạng vector: `y = w^T * x + b`

Mục tiêu: tìm các giá trị w và b sao cho y dự đoán càng gần với y thực tế càng tốt, trên tất cả các mẫu huấn luyện.

### Cost Function (Mean Squared Error)

Làm sao đo được mức độ "càng gần càng tốt"? Bạn cần một con số duy nhất phản ánh dự đoán của bạn sai lệch bao nhiêu. Lựa chọn phổ biến nhất là Mean Squared Error (MSE):

```
MSE = (1/n) * sum((y_predicted - y_actual)^2)
```

Tại sao lại bình phương? Có hai lý do. Thứ nhất, nó phạt các sai số lớn nặng hơn các sai số nhỏ (một sai số 10 tệ hơn gấp 100 lần sai số 1, chứ không phải chỉ 10 lần). Thứ hai, hàm bình phương trơn (smooth) và khả vi (differentiable) ở mọi điểm, giúp việc tối ưu trở nên đơn giản.

Cost function tạo ra một bề mặt (surface). Với một weight w và bias b duy nhất, bề mặt MSE trông giống như một cái bát (một convex paraboloid). Đáy của cái bát là nơi MSE đạt giá trị nhỏ nhất. Huấn luyện nghĩa là tìm đáy đó.

### Gradient Descent

Gradient descent tìm đáy của cái bát bằng cách đi từng bước xuống dốc.

```mermaid
flowchart TD
    A[Initialize w and b randomly] --> B[Compute predictions: y_hat = wx + b]
    B --> C[Compute cost: MSE]
    C --> D[Compute gradients: dMSE/dw, dMSE/db]
    D --> E[Update parameters]
    E --> F{Cost low enough?}
    F -->|No| B
    F -->|Yes| G[Done: optimal w and b found]
```

Các gradient cho bạn biết hai điều: nên di chuyển mỗi tham số theo hướng nào, và di chuyển bao nhiêu.

Với MSE khi y_hat = wx + b:

```
dMSE/dw = (2/n) * sum((y_hat - y) * x)
dMSE/db = (2/n) * sum(y_hat - y)
```

Quy tắc cập nhật:

```
w = w - learning_rate * dMSE/dw
b = b - learning_rate * dMSE/db
```

Learning rate kiểm soát kích thước bước đi. Quá lớn: bạn vượt qua điểm cực tiểu (overshoot) và phân kỳ (diverge). Quá nhỏ: huấn luyện mất rất nhiều thời gian. Các giá trị khởi đầu điển hình: 0.01, 0.001, hoặc 0.0001.

### Normal Equation (Nghiệm dạng đóng)

Riêng với linear regression, tồn tại một công thức trực tiếp cho ra các trọng số tối ưu mà không cần lặp:

```
w = (X^T * X)^(-1) * X^T * y
```

Công thức này nghịch đảo một ma trận để giải ra w chỉ trong một bước. Nó hoạt động hoàn hảo với các tập dữ liệu nhỏ. Với các tập dữ liệu lớn (hàng triệu dòng hoặc hàng nghìn feature), gradient descent được ưu tiên hơn vì việc nghịch đảo ma trận có độ phức tạp O(n^3) theo số lượng feature.

### Multiple Linear Regression

Với nhiều feature, model trở thành:

```
y = w1*x1 + w2*x2 + ... + wn*xn + b
```

Mọi thứ vẫn hoạt động như cũ: MSE vẫn là cost function, gradient descent cập nhật đồng thời tất cả các weight. Điểm khác biệt duy nhất là bạn đang khớp một hyperplane thay vì một đường thẳng.

Feature scaling rất quan trọng ở đây. Nếu một feature nằm trong khoảng 0 đến 1 còn feature khác nằm trong khoảng 0 đến 1,000,000, gradient descent sẽ gặp khó khăn vì bề mặt cost trở nên bị kéo dài (elongated). Hãy standardize các feature (trừ đi mean, chia cho standard deviation) trước khi huấn luyện.

### Polynomial Regression

Nếu quan hệ không phải tuyến tính thì sao? Bạn vẫn có thể dùng linear regression bằng cách tạo ra các polynomial feature:

```
y = w1*x + w2*x^2 + w3*x^3 + b
```

Đây vẫn được gọi là "linear" regression vì model là tuyến tính theo các weight (w1, w2, w3). Bạn chỉ đang dùng các feature phi tuyến (nonlinear) của x.

Các đa thức (polynomial) bậc cao hơn có thể khớp các đường cong phức tạp hơn nhưng có nguy cơ overfitting. Một đa thức bậc 10 sẽ đi qua chính xác mọi điểm trong một tập dữ liệu 10 điểm nhưng dự đoán kém trên dữ liệu mới.

### R-Squared Score

MSE cho bạn biết bạn sai bao nhiêu, nhưng con số này phụ thuộc vào thang đo (scale) của y. R-squared (R^2) cho một thước đo độc lập với thang đo:

```
R^2 = 1 - (sum of squared residuals) / (sum of squared deviations from mean)
    = 1 - SS_res / SS_tot
```

- R^2 = 1.0: dự đoán hoàn hảo
- R^2 = 0.0: model không tốt hơn việc luôn dự đoán giá trị mean
- R^2 < 0.0: model còn tệ hơn việc dự đoán giá trị mean

### Xem trước Regularization (Ridge Regression)

Khi bạn có nhiều feature, model có thể overfit bằng cách gán các weight lớn. Ridge regression (L2 regularization) thêm vào một số hạng phạt (penalty):

```
Cost = MSE + lambda * sum(w_i^2)
```

Số hạng phạt này ngăn cản các weight lớn. Hyperparameter lambda kiểm soát sự đánh đổi (tradeoff): lambda càng cao thì weight càng nhỏ và regularization càng mạnh. Nội dung này sẽ được trình bày sâu hơn ở một bài học sau. Còn bây giờ, chỉ cần biết nó tồn tại và tại sao nó hữu ích.

```figure
linear-regression-fit
```

## Xây dựng

### Bước 1: Tạo dữ liệu mẫu

```python
import random
import math

random.seed(42)

TRUE_W = 3.0
TRUE_B = 7.0
N_SAMPLES = 100

X = [random.uniform(0, 10) for _ in range(N_SAMPLES)]
y = [TRUE_W * x + TRUE_B + random.gauss(0, 2.0) for x in X]

print(f"Generated {N_SAMPLES} samples")
print(f"True relationship: y = {TRUE_W}x + {TRUE_B} (+ noise)")
print(f"First 5 points: {[(round(X[i], 2), round(y[i], 2)) for i in range(5)]}")
```

### Bước 2: Linear regression từ đầu với gradient descent

```python
class LinearRegression:
    def __init__(self, learning_rate=0.01):
        self.w = 0.0
        self.b = 0.0
        self.lr = learning_rate
        self.cost_history = []

    def predict(self, X):
        return [self.w * x + self.b for x in X]

    def compute_cost(self, X, y):
        predictions = self.predict(X)
        n = len(y)
        cost = sum((pred - actual) ** 2 for pred, actual in zip(predictions, y)) / n
        return cost

    def compute_gradients(self, X, y):
        predictions = self.predict(X)
        n = len(y)
        dw = (2 / n) * sum((pred - actual) * x for pred, actual, x in zip(predictions, y, X))
        db = (2 / n) * sum(pred - actual for pred, actual in zip(predictions, y))
        return dw, db

    def fit(self, X, y, epochs=1000, print_every=200):
        for epoch in range(epochs):
            dw, db = self.compute_gradients(X, y)
            self.w -= self.lr * dw
            self.b -= self.lr * db
            cost = self.compute_cost(X, y)
            self.cost_history.append(cost)
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Cost: {cost:.4f} | w: {self.w:.4f} | b: {self.b:.4f}")
        return self

    def r_squared(self, X, y):
        predictions = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y, predictions))
        ss_tot = sum((actual - y_mean) ** 2 for actual in y)
        return 1 - (ss_res / ss_tot)


print("=== Training Linear Regression (Gradient Descent) ===")
model = LinearRegression(learning_rate=0.005)
model.fit(X, y, epochs=1000, print_every=200)
print(f"\nLearned: y = {model.w:.4f}x + {model.b:.4f}")
print(f"True:    y = {TRUE_W}x + {TRUE_B}")
print(f"R-squared: {model.r_squared(X, y):.4f}")
```

### Bước 3: Normal equation (nghiệm dạng đóng)

```python
class LinearRegressionNormal:
    def __init__(self):
        self.w = 0.0
        self.b = 0.0

    def fit(self, X, y):
        n = len(X)
        x_mean = sum(X) / n
        y_mean = sum(y) / n
        numerator = sum((X[i] - x_mean) * (y[i] - y_mean) for i in range(n))
        denominator = sum((X[i] - x_mean) ** 2 for i in range(n))
        self.w = numerator / denominator
        self.b = y_mean - self.w * x_mean
        return self

    def predict(self, X):
        return [self.w * x + self.b for x in X]

    def r_squared(self, X, y):
        predictions = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y, predictions))
        ss_tot = sum((actual - y_mean) ** 2 for actual in y)
        return 1 - (ss_res / ss_tot)


print("\n=== Normal Equation (Closed-Form) ===")
model_normal = LinearRegressionNormal()
model_normal.fit(X, y)
print(f"Learned: y = {model_normal.w:.4f}x + {model_normal.b:.4f}")
print(f"R-squared: {model_normal.r_squared(X, y):.4f}")
```

### Bước 4: Multiple linear regression

```python
class MultipleLinearRegression:
    def __init__(self, n_features, learning_rate=0.01):
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.lr = learning_rate
        self.cost_history = []

    def predict_single(self, x):
        return sum(w * xi for w, xi in zip(self.weights, x)) + self.bias

    def predict(self, X):
        return [self.predict_single(x) for x in X]

    def compute_cost(self, X, y):
        predictions = self.predict(X)
        n = len(y)
        return sum((pred - actual) ** 2 for pred, actual in zip(predictions, y)) / n

    def fit(self, X, y, epochs=1000, print_every=200):
        n = len(y)
        n_features = len(X[0])
        for epoch in range(epochs):
            predictions = self.predict(X)
            errors = [pred - actual for pred, actual in zip(predictions, y)]
            for j in range(n_features):
                grad = (2 / n) * sum(errors[i] * X[i][j] for i in range(n))
                self.weights[j] -= self.lr * grad
            grad_b = (2 / n) * sum(errors)
            self.bias -= self.lr * grad_b
            cost = self.compute_cost(X, y)
            self.cost_history.append(cost)
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Cost: {cost:.4f}")
        return self

    def r_squared(self, X, y):
        predictions = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y, predictions))
        ss_tot = sum((actual - y_mean) ** 2 for actual in y)
        return 1 - (ss_res / ss_tot)


random.seed(42)
N = 100
X_multi = []
y_multi = []
for _ in range(N):
    size = random.uniform(500, 3000)
    bedrooms = random.randint(1, 5)
    age = random.uniform(0, 50)
    price = 50 * size + 10000 * bedrooms - 1000 * age + 50000 + random.gauss(0, 20000)
    X_multi.append([size, bedrooms, age])
    y_multi.append(price)


def standardize(X):
    n_features = len(X[0])
    means = [sum(X[i][j] for i in range(len(X))) / len(X) for j in range(n_features)]
    stds = []
    for j in range(n_features):
        variance = sum((X[i][j] - means[j]) ** 2 for i in range(len(X))) / len(X)
        stds.append(variance ** 0.5)
    X_scaled = []
    for i in range(len(X)):
        row = [(X[i][j] - means[j]) / stds[j] if stds[j] > 0 else 0 for j in range(n_features)]
        X_scaled.append(row)
    return X_scaled, means, stds


y_mean_val = sum(y_multi) / len(y_multi)
y_std_val = (sum((yi - y_mean_val) ** 2 for yi in y_multi) / len(y_multi)) ** 0.5
y_scaled = [(yi - y_mean_val) / y_std_val for yi in y_multi]

X_scaled, x_means, x_stds = standardize(X_multi)

print("\n=== Multiple Linear Regression (3 features) ===")
print("Features: house size, bedrooms, age")
multi_model = MultipleLinearRegression(n_features=3, learning_rate=0.01)
multi_model.fit(X_scaled, y_scaled, epochs=1000, print_every=200)

print(f"\nWeights (standardized): {[round(w, 4) for w in multi_model.weights]}")
print(f"Bias (standardized): {multi_model.bias:.4f}")
print(f"R-squared: {multi_model.r_squared(X_scaled, y_scaled):.4f}")
```

### Bước 5: Polynomial regression

```python
class PolynomialRegression:
    def __init__(self, degree, learning_rate=0.01):
        self.degree = degree
        self.weights = [0.0] * degree
        self.bias = 0.0
        self.lr = learning_rate

    def make_features(self, X):
        return [[x ** (d + 1) for d in range(self.degree)] for x in X]

    def predict(self, X):
        features = self.make_features(X)
        return [sum(w * f for w, f in zip(self.weights, row)) + self.bias for row in features]

    def fit(self, X, y, epochs=1000, print_every=200):
        features = self.make_features(X)
        n = len(y)
        for epoch in range(epochs):
            predictions = [sum(w * f for w, f in zip(self.weights, row)) + self.bias for row in features]
            errors = [pred - actual for pred, actual in zip(predictions, y)]
            for j in range(self.degree):
                grad = (2 / n) * sum(errors[i] * features[i][j] for i in range(n))
                self.weights[j] -= self.lr * grad
            grad_b = (2 / n) * sum(errors)
            self.bias -= self.lr * grad_b
            if epoch % print_every == 0:
                cost = sum(e ** 2 for e in errors) / n
                print(f"  Epoch {epoch:4d} | Cost: {cost:.6f}")
        return self

    def r_squared(self, X, y):
        predictions = self.predict(X)
        y_mean = sum(y) / len(y)
        ss_res = sum((actual - pred) ** 2 for actual, pred in zip(y, predictions))
        ss_tot = sum((actual - y_mean) ** 2 for actual in y)
        return 1 - (ss_res / ss_tot)


random.seed(42)
X_poly = [x / 10.0 for x in range(0, 50)]
y_poly = [0.5 * x ** 2 - 2 * x + 3 + random.gauss(0, 1.0) for x in X_poly]

x_max = max(abs(x) for x in X_poly)
X_poly_norm = [x / x_max for x in X_poly]
y_poly_mean = sum(y_poly) / len(y_poly)
y_poly_std = (sum((yi - y_poly_mean) ** 2 for yi in y_poly) / len(y_poly)) ** 0.5
y_poly_norm = [(yi - y_poly_mean) / y_poly_std for yi in y_poly]

print("\n=== Polynomial Regression (degree 2 vs degree 5) ===")
print("True relationship: y = 0.5x^2 - 2x + 3")

print("\nDegree 2:")
poly2 = PolynomialRegression(degree=2, learning_rate=0.1)
poly2.fit(X_poly_norm, y_poly_norm, epochs=2000, print_every=500)
print(f"  R-squared: {poly2.r_squared(X_poly_norm, y_poly_norm):.4f}")

print("\nDegree 5:")
poly5 = PolynomialRegression(degree=5, learning_rate=0.1)
poly5.fit(X_poly_norm, y_poly_norm, epochs=2000, print_every=500)
print(f"  R-squared: {poly5.r_squared(X_poly_norm, y_poly_norm):.4f}")

print("\nDegree 2 fits the true curve well. Degree 5 fits training data slightly better")
print("but risks overfitting on new data.")
```

### Bước 6: Ridge regression (L2 regularization)

```python
class RidgeRegression:
    def __init__(self, n_features, learning_rate=0.01, alpha=1.0):
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.lr = learning_rate
        self.alpha = alpha

    def predict_single(self, x):
        return sum(w * xi for w, xi in zip(self.weights, x)) + self.bias

    def predict(self, X):
        return [self.predict_single(x) for x in X]

    def fit(self, X, y, epochs=1000, print_every=200):
        n = len(y)
        n_features = len(X[0])
        for epoch in range(epochs):
            predictions = self.predict(X)
            errors = [pred - actual for pred, actual in zip(predictions, y)]
            mse = sum(e ** 2 for e in errors) / n
            reg_term = self.alpha * sum(w ** 2 for w in self.weights)
            cost = mse + reg_term
            for j in range(n_features):
                grad = (2 / n) * sum(errors[i] * X[i][j] for i in range(n))
                grad += 2 * self.alpha * self.weights[j]
                self.weights[j] -= self.lr * grad
            grad_b = (2 / n) * sum(errors)
            self.bias -= self.lr * grad_b
            if epoch % print_every == 0:
                print(f"  Epoch {epoch:4d} | Cost: {cost:.4f} | L2 penalty: {reg_term:.4f}")
        return self


print("\n=== Ridge Regression (L2 Regularization) ===")
print("Same data as multiple regression, with alpha=0.1")
ridge = RidgeRegression(n_features=3, learning_rate=0.01, alpha=0.1)
ridge.fit(X_scaled, y_scaled, epochs=1000, print_every=200)
print(f"\nRidge weights: {[round(w, 4) for w in ridge.weights]}")
print(f"Plain weights: {[round(w, 4) for w in multi_model.weights]}")
print("Ridge weights are smaller (shrunk toward zero) due to the L2 penalty.")
```

## Áp dụng

Bây giờ hãy làm lại đúng những việc trên bằng scikit-learn, thứ mà bạn sẽ thực sự dùng trong production.

```python
from sklearn.linear_model import LinearRegression as SklearnLR
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

np.random.seed(42)
X_sk = np.random.uniform(0, 10, (100, 1))
y_sk = 3.0 * X_sk.squeeze() + 7.0 + np.random.normal(0, 2.0, 100)

X_train, X_test, y_train, y_test = train_test_split(X_sk, y_sk, test_size=0.2, random_state=42)

lr = SklearnLR()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

print("=== Scikit-learn Linear Regression ===")
print(f"Coefficient (w): {lr.coef_[0]:.4f}")
print(f"Intercept (b): {lr.intercept_:.4f}")
print(f"R-squared (test): {r2_score(y_test, y_pred):.4f}")
print(f"MSE (test): {mean_squared_error(y_test, y_pred):.4f}")

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly_sk = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

lr_poly = SklearnLR()
lr_poly.fit(X_poly_sk, y_train)
print(f"\nPolynomial degree 2 R-squared: {r2_score(y_test, lr_poly.predict(X_poly_test)):.4f}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
print(f"Ridge R-squared: {r2_score(y_test, ridge.predict(X_test_scaled)):.4f}")
print(f"Ridge coefficient: {ridge.coef_[0]:.4f}")
```

Bản cài đặt từ đầu của bạn và scikit-learn cho ra cùng một kết quả. Điểm khác biệt: scikit-learn xử lý các trường hợp biên (edge case), tính ổn định số học (numerical stability), và các tối ưu hiệu năng. Hãy dùng thư viện cho production. Dùng bản cài đặt từ đầu để hiểu điều gì đang thực sự diễn ra.

## Kết quả bàn giao

Bài học này tạo ra:
- `outputs/skill-regression.md` - một skill để chọn đúng phương pháp regression phù hợp với bài toán

## Bài tập

1. Cài đặt batch gradient descent, stochastic gradient descent (SGD), và mini-batch gradient descent. So sánh tốc độ hội tụ (convergence) trên cùng một tập dữ liệu. Cách nào hội tụ nhanh nhất? Cách nào có đường cong cost mượt nhất?
2. Sinh dữ liệu từ một hàm bậc ba (y = ax^3 + bx^2 + cx + d + noise). Khớp các đa thức bậc 1, 3, và 10. So sánh R^2 trên tập huấn luyện và R^2 trên tập kiểm tra (test). Ở bậc nào thì overfitting trở nên rõ ràng?
3. Cài đặt Lasso regression (L1 regularization: penalty = alpha * sum(|w_i|)). Huấn luyện trên dữ liệu housing nhiều feature. So sánh xem những weight nào tiến về 0 so với Ridge. Tại sao L1 tạo ra các nghiệm thưa (sparse) trong khi L2 thì không?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Linear regression | "Vẽ một đường thẳng qua dữ liệu" | Tìm weight w và bias b sao cho tổng bình phương chênh lệch giữa wx+b và giá trị y thực tế là nhỏ nhất |
| Cost function | "Model đang tệ đến mức nào" | Một hàm ánh xạ các tham số của model thành một con số duy nhất đo lường sai số dự đoán, và việc tối ưu sẽ tìm cách giảm thiểu con số này |
| Mean squared error | "Trung bình của các sai số bình phương" | (1/n) * tổng của (predicted - actual)^2, phạt nặng các sai số lớn một cách không cân xứng |
| Gradient descent | "Đi xuống dốc" | Điều chỉnh dần dần các tham số theo hướng làm giảm cost function, dựa trên đạo hàm riêng (partial derivative) |
| Learning rate | "Kích thước bước đi" | Một số vô hướng kiểm soát mức độ thay đổi của các tham số ở mỗi bước gradient descent |
| Normal equation | "Giải trực tiếp" | Nghiệm dạng đóng w = (X^T X)^-1 X^T y cho ra weight tối ưu mà không cần lặp |
| R-squared | "Độ khớp tốt đến mức nào" | Tỷ lệ phương sai (variance) của y được model giải thích, nằm trong khoảng từ âm vô cực đến 1.0 |
| Feature scaling | "Làm cho các feature có thể so sánh được" | Biến đổi các feature về các khoảng giá trị tương tự nhau (ví dụ: mean bằng 0, variance bằng 1) để gradient descent hội tụ nhanh hơn |
| Regularization | "Phạt độ phức tạp" | Thêm một số hạng vào cost function để thu nhỏ các weight, nhằm ngăn overfitting |
| Ridge regression | "L2 regularization" | Linear regression với một số hạng phạt lambda * sum(w_i^2) được cộng thêm vào MSE |
| Polynomial regression | "Khớp đường cong bằng toán tuyến tính" | Linear regression trên các polynomial feature (x, x^2, x^3, ...), vẫn tuyến tính theo weight |
| Overfitting | "Học thuộc lòng dữ liệu huấn luyện" | Dùng một model quá phức tạp đến mức nó khớp cả nhiễu (noise) trong dữ liệu huấn luyện và thất bại trên dữ liệu mới |

## Đọc thêm

- [An Introduction to Statistical Learning (ISLR)](https://www.statlearning.com/) -- PDF miễn phí, chương 3 và 6 trình bày linear regression và regularization với các ví dụ R thực tế
- [The Elements of Statistical Learning (ESL)](https://hastie.su.domains/ElemStatLearn/) -- PDF miễn phí, phiên bản nặng về toán học hơn đi kèm với ISLR, trình bày sâu hơn về ridge và lasso
- [Stanford CS229 Lecture Notes on Linear Regression](https://cs229.stanford.edu/main_notes.pdf) -- ghi chú của Andrew Ng suy ra normal equation và gradient descent từ các nguyên lý cơ bản
- [scikit-learn LinearRegression documentation](https://scikit-learn.org/stable/modules/linear_model.html) -- tài liệu tham khảo thực tế cho LinearRegression, Ridge, Lasso, và ElasticNet với các ví dụ code
