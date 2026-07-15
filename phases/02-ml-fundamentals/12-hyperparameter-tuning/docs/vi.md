# Hyperparameter Tuning

> Hyperparameter là những nút vặn bạn chỉnh trước khi training bắt đầu. Vặn đúng cách chính là ranh giới giữa một model tầm thường và một model xuất sắc.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 2, Lesson 11 (Ensemble Methods)
**Time:** ~90 phút

## Mục tiêu học tập

- Tự tay implement grid search, random search và Bayesian optimization từ đầu, rồi so sánh hiệu quả sử dụng mẫu (sample efficiency) của chúng
- Giải thích vì sao random search vượt trội hơn grid search khi phần lớn hyperparameter có effective dimensionality thấp
- Xây dựng một vòng lặp Bayesian optimization dùng surrogate model và acquisition function để dẫn dắt quá trình tìm kiếm
- Thiết kế một chiến lược tuning hyperparameter tránh overfit lên tập validation thông qua cross-validation đúng cách

## Vấn đề

Model gradient boosting của bạn có learning rate, số lượng tree, max depth, min samples per leaf, subsample ratio, và column sample ratio. Vậy là sáu hyperparameter. Nếu mỗi cái có 5 giá trị hợp lý, grid sẽ có 5^6 = 15,625 tổ hợp. Train mỗi tổ hợp mất 10 giây. Vậy là 43 giờ tính toán để thử hết tất cả.

Grid search là cách tiếp cận hiển nhiên nhất và cũng tệ nhất khi scale lớn. Random search làm tốt hơn với ít compute hơn. Bayesian optimization còn tốt hơn nữa nhờ học từ các lần đánh giá trước đó. Biết chiến lược nào nên dùng, và hyperparameter nào thực sự quan trọng, giúp tiết kiệm nhiều ngày GPU time bị lãng phí.

## Khái niệm

### Parameter và Hyperparameter

Parameter được học trong quá trình training (weight, bias, split threshold). Hyperparameter được thiết lập trước khi training bắt đầu và điều khiển cách việc học diễn ra.

| Hyperparameter | Nó điều khiển cái gì | Khoảng giá trị điển hình |
|---------------|-----------------|---------------|
| Learning rate | Kích thước bước mỗi lần update | 0.001 đến 1.0 |
| Số lượng tree/epoch | Train trong bao lâu | 10 đến 10,000 |
| Max depth | Độ phức tạp của model | 1 đến 30 |
| Regularization (lambda) | Ngăn overfitting | 0.0001 đến 100 |
| Batch size | Nhiễu trong ước lượng gradient | 16 đến 512 |
| Dropout rate | Tỉ lệ neuron bị loại bỏ | 0.0 đến 0.5 |

### Grid Search

Grid search đánh giá mọi tổ hợp giá trị đã chỉ định. Cách này exhaustive (vét cạn) và dễ hiểu, nhưng scale theo hàm mũ với số lượng hyperparameter.

```
Grid for 2 hyperparameters:

  learning_rate: [0.01, 0.1, 1.0]
  max_depth:     [3, 5, 7]

  Evaluations: 3 x 3 = 9 combinations

  (0.01, 3)  (0.01, 5)  (0.01, 7)
  (0.1,  3)  (0.1,  5)  (0.1,  7)
  (1.0,  3)  (1.0,  5)  (1.0,  7)
```

Grid search có một nhược điểm nền tảng: nếu một hyperparameter quan trọng còn cái kia thì không, phần lớn các lần đánh giá bị lãng phí. Bạn chỉ có được 3 giá trị duy nhất của tham số quan trọng từ 9 lần đánh giá.

### Random Search

Random search lấy mẫu hyperparameter từ các phân phối thay vì từ một grid. Với cùng budget 9 lần đánh giá, bạn có được 9 giá trị duy nhất cho mỗi hyperparameter.

```mermaid
flowchart LR
    subgraph Grid Search
        G1[3 unique learning rates]
        G2[3 unique max depths]
        G3[9 total evaluations]
    end

    subgraph Random Search
        R1[9 unique learning rates]
        R2[9 unique max depths]
        R3[9 total evaluations]
    end
```

Vì sao random thắng grid (Bergstra & Bengio, 2012):

- Phần lớn hyperparameter có effective dimensionality thấp. Thường chỉ 1-2 trong số 6 hyperparameter là thực sự quan trọng cho một bài toán cụ thể.
- Grid search lãng phí các lần đánh giá vào những chiều (dimension) không quan trọng.
- Random search bao phủ các chiều quan trọng dày đặc hơn với cùng một budget.
- Ở 60 lần thử ngẫu nhiên, bạn có 95% cơ hội tìm được một điểm nằm trong phạm vi 5% so với optimum (nếu điểm đó tồn tại trong search space).

### Bayesian Optimization

Random search bỏ qua kết quả. Nó không học được rằng learning rate cao gây ra divergence hay depth 3 luôn tốt hơn depth 10. Bayesian optimization dùng các lần đánh giá trước để quyết định nên tìm kiếm ở đâu tiếp theo.

```mermaid
flowchart TD
    A[Define search space] --> B[Evaluate initial random points]
    B --> C[Fit surrogate model to results]
    C --> D[Use acquisition function to pick next point]
    D --> E[Evaluate the model at that point]
    E --> F{Budget exhausted?}
    F -->|No| C
    F -->|Yes| G[Return best hyperparameters found]
```

Hai thành phần then chốt:

**Surrogate model:** Một model rẻ để đánh giá (thường là Gaussian process) xấp xỉ hàm mục tiêu (objective function) vốn tốn kém để tính. Nó cho ra cả một dự đoán lẫn một ước lượng độ bất định (uncertainty) tại bất kỳ điểm nào trong search space.

**Acquisition function:** Quyết định nơi đánh giá tiếp theo bằng cách cân bằng giữa exploitation (tìm gần các điểm đã biết là tốt) và exploration (tìm nơi độ bất định cao). Các lựa chọn phổ biến:

- **Expected Improvement (EI):** Ta kỳ vọng cải thiện bao nhiêu so với kết quả tốt nhất hiện tại tại điểm này?
- **Upper Confidence Bound (UCB):** Dự đoán cộng thêm một bội số của độ bất định. UCB càng cao nghĩa là điểm đó hoặc rất tiềm năng hoặc chưa được khám phá.
- **Probability of Improvement (PI):** Xác suất điểm này vượt qua kết quả tốt nhất hiện tại là bao nhiêu?

Bayesian optimization thường tìm được hyperparameter tốt hơn random search với số lần đánh giá ít hơn 2-5 lần. Chi phí phụ trội của việc fit surrogate model là không đáng kể so với việc train model thực tế.

### Early Stopping

Không phải run training nào cũng cần chạy đến hết. Nếu một cấu hình rõ ràng là tệ sau 10 epoch, hãy dừng nó lại và chuyển sang cái khác. Đây chính là early stopping trong bối cảnh hyperparameter search.

Các chiến lược:
- **Patience-based:** Dừng nếu validation loss không cải thiện sau N epoch liên tiếp
- **Median pruning:** Dừng nếu kết quả trung gian của trial tệ hơn median của các trial đã hoàn thành tại cùng bước (step)
- **Hyperband:** Cấp budget nhỏ cho nhiều cấu hình, sau đó tăng dần budget cho những cấu hình tốt nhất

Hyperband đặc biệt hiệu quả. Nó bắt đầu 81 cấu hình mỗi cái chỉ với 1 epoch, giữ lại top 1/3, cấp cho chúng 3 epoch, giữ lại top 1/3, và cứ thế tiếp tục. Cách này tìm được cấu hình tốt nhanh hơn 10-50 lần so với việc đánh giá tất cả cấu hình với đầy đủ budget.

### Learning Rate Scheduler

Learning rate hầu như luôn là hyperparameter quan trọng nhất. Thay vì giữ cố định, scheduler sẽ điều chỉnh nó trong suốt quá trình training.

| Scheduler | Công thức | Khi nào dùng |
|-----------|---------|-------------|
| Step decay | Nhân với 0.1 sau mỗi N epoch | Training CNN kiểu cổ điển |
| Cosine annealing | lr * 0.5 * (1 + cos(pi * t / T)) | Lựa chọn mặc định hiện đại |
| Warmup + decay | Tăng tuyến tính rồi giảm theo cosine | Transformer |
| One-cycle | Tăng rồi giảm trong một chu kỳ | Hội tụ nhanh |
| Reduce on plateau | Giảm theo hệ số khi metric chững lại | Lựa chọn an toàn mặc định |

### Tầm quan trọng của Hyperparameter

Không phải hyperparameter nào cũng quan trọng như nhau. Nghiên cứu về random forest (Probst et al., 2019) và gradient boosting cho thấy các mẫu hình nhất quán:

**Mức độ quan trọng cao:**
- Learning rate (luôn tune đầu tiên)
- Số lượng estimator / epoch (dùng early stopping thay vì tune)
- Regularization strength

**Mức độ quan trọng trung bình:**
- Max depth / số lượng layer
- Min samples per leaf / weight decay
- Subsample ratio

**Mức độ quan trọng thấp:**
- Max features (cho random forest)
- Lựa chọn cụ thể của activation function
- Batch size (trong khoảng hợp lý)

Tune những cái quan trọng trước, để những cái còn lại ở giá trị mặc định.

### Chiến lược thực tế

```mermaid
flowchart TD
    A[Start with defaults] --> B[Coarse random search: 20-50 trials]
    B --> C[Identify important hyperparameters]
    C --> D[Fine random or Bayesian search: 50-100 trials in narrowed space]
    D --> E[Final model with best hyperparameters]
    E --> F[Retrain on full training data]
```

Quy trình cụ thể:

1. **Bắt đầu với giá trị mặc định của thư viện.** Chúng được chọn bởi các chuyên gia có kinh nghiệm và thường đã đạt 80% chặng đường.
2. **Random search thô.** Khoảng giá trị rộng, 20-50 trial. Dùng early stopping để loại bỏ nhanh các run tệ.
3. **Phân tích kết quả.** Hyperparameter nào tương quan với hiệu năng? Thu hẹp search space lại.
4. **Search tinh.** Bayesian optimization hoặc random search tập trung trong search space đã thu hẹp. 50-100 trial.
5. **Retrain trên toàn bộ dữ liệu training** với hyperparameter tốt nhất tìm được.

### Tích hợp Cross-Validation

Tune hyperparameter trên một validation split duy nhất khá rủi ro. Hyperparameter tốt nhất có thể overfit vào chính fold validation đó. Nested cross-validation giải quyết vấn đề này bằng cách dùng hai vòng lặp:

- **Vòng ngoài** (evaluation): chia dữ liệu thành train+val và test. Báo cáo hiệu năng không thiên lệch (unbiased).
- **Vòng trong** (tuning): chia train+val thành train và val. Tìm hyperparameter tốt nhất.

```mermaid
flowchart TD
    D[Full Dataset] --> O1[Outer Fold 1: Test]
    D --> O2[Outer Fold 2: Test]
    D --> O3[Outer Fold 3: Test]
    D --> O4[Outer Fold 4: Test]
    D --> O5[Outer Fold 5: Test]

    O1 --> I1[Inner 5-fold CV on remaining data]
    I1 --> T1[Best hyperparams for fold 1]
    T1 --> E1[Evaluate on outer test fold 1]

    O2 --> I2[Inner 5-fold CV on remaining data]
    I2 --> T2[Best hyperparams for fold 2]
    T2 --> E2[Evaluate on outer test fold 2]
```

Mỗi outer fold tìm ra hyperparameter tốt nhất của riêng nó một cách độc lập. Các điểm số outer là một ước lượng không thiên lệch của hiệu năng generalization.

Với sklearn:

```python
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor

inner_cv = GridSearchCV(
    GradientBoostingRegressor(),
    param_grid={
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [2, 3, 5],
        "n_estimators": [50, 100, 200],
    },
    cv=5,
    scoring="neg_mean_squared_error",
)

outer_scores = cross_val_score(
    inner_cv, X, y, cv=5, scoring="neg_mean_squared_error"
)

print(f"Nested CV MSE: {-outer_scores.mean():.4f} +/- {outer_scores.std():.4f}")
```

Cách này tốn kém (5 outer fold x 5 inner fold x 27 grid point = 675 lần fit model), nhưng cho bạn một ước lượng hiệu năng đáng tin cậy. Dùng nó khi báo cáo kết quả cuối cùng trong paper hoặc khi mức độ quan trọng của quyết định là cao.

### Mẹo thực tế

**Bắt đầu với learning rate.** Đây luôn là hyperparameter quan trọng nhất với các phương pháp dựa trên gradient. Một learning rate tệ khiến mọi thứ khác trở nên vô nghĩa. Cố định các hyperparameter khác ở giá trị mặc định và sweep learning rate trước.

**Dùng phân phối log-uniform cho learning rate và regularization.** Sự khác biệt giữa 0.001 và 0.01 quan trọng ngang với sự khác biệt giữa 0.1 và 1.0. Search theo kiểu tuyến tính sẽ lãng phí budget vào phía đầu lớn.

**Dùng early stopping thay vì tune n_estimators.** Với boosting và neural network, đặt n_estimators hoặc epoch ở mức cao và để early stopping quyết định khi nào dừng. Cách này loại bỏ một hyperparameter khỏi search.

**Phân bổ budget.** Dành 60% budget tuning cho 2 hyperparameter quan trọng nhất. Dành 40% còn lại cho tất cả những cái khác. 2 hyperparameter hàng đầu quyết định phần lớn sự biến thiên về hiệu năng.

**Thang đo quan trọng.** Không bao giờ search batch size theo thang log (16, 32, 64 là ổn). Luôn search learning rate theo thang log. Khớp phân phối search với cách hyperparameter đó ảnh hưởng đến model.

| Loại Model | Hyperparameter hàng đầu | Search được khuyến nghị | Budget |
|-----------|--------------------|--------------------|--------|
| Random Forest | n_estimators, max_depth, min_samples_leaf | Random search, 50 trial | Thấp (train nhanh) |
| Gradient Boosting | learning_rate, n_estimators, max_depth | Bayesian, 100 trial + early stopping | Trung bình |
| Neural Network | learning_rate, weight_decay, batch_size | Bayesian hoặc random, 100+ trial | Cao (train chậm) |
| SVM | C, gamma (RBF kernel) | Grid theo thang log, 25-50 trial | Thấp (2 tham số) |
| Lasso/Ridge | alpha | Search 1 chiều theo thang log, 20 trial | Rất thấp |
| XGBoost | learning_rate, max_depth, subsample, colsample | Bayesian, 100-200 trial + early stopping | Trung bình |

**Khi không chắc chắn:** dùng random search với số trial gấp 2 lần số hyperparameter (ví dụ: 6 hyperparameter = tối thiểu 12+ trial). Bạn sẽ ngạc nhiên vì random search với 50 trial thường xuyên vượt qua grid search được thiết kế cẩn thận đến mức nào.

```figure
k-fold-cv
```

## Build It

### Bước 1: Grid Search từ đầu

Code trong `code/tuning.py` implement grid search, random search, và một Bayesian optimizer đơn giản từ đầu.

```python
def grid_search(model_fn, param_grid, X_train, y_train, X_val, y_val):
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    best_score = -float("inf")
    best_params = None
    n_evals = 0

    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        model = model_fn(**params)
        model.fit(X_train, y_train)
        score = evaluate(model, X_val, y_val)
        n_evals += 1

        if score > best_score:
            best_score = score
            best_params = params

    return best_params, best_score, n_evals
```

### Bước 2: Random Search từ đầu

```python
def random_search(model_fn, param_distributions, X_train, y_train,
                  X_val, y_val, n_iter=50, seed=42):
    rng = np.random.RandomState(seed)
    best_score = -float("inf")
    best_params = None

    for _ in range(n_iter):
        params = {k: sample(v, rng) for k, v in param_distributions.items()}
        model = model_fn(**params)
        model.fit(X_train, y_train)
        score = evaluate(model, X_val, y_val)

        if score > best_score:
            best_score = score
            best_params = params

    return best_params, best_score, n_iter
```

### Bước 3: Bayesian Optimization (Đơn giản hóa)

Ý tưởng cốt lõi: fit một Gaussian process lên các cặp (hyperparameter, score) đã quan sát được, sau đó dùng một acquisition function để quyết định nên tìm ở đâu tiếp theo.

```python
class SimpleBayesianOptimizer:
    def __init__(self, search_space, n_initial=5):
        self.search_space = search_space
        self.n_initial = n_initial
        self.X_observed = []
        self.y_observed = []

    def _kernel(self, x1, x2, length_scale=1.0):
        dists = np.sum((x1[:, None, :] - x2[None, :, :]) ** 2, axis=2)
        return np.exp(-0.5 * dists / length_scale ** 2)

    def _fit_gp(self, X_new):
        X_obs = np.array(self.X_observed)
        y_obs = np.array(self.y_observed)
        y_mean = y_obs.mean()
        y_centered = y_obs - y_mean

        K = self._kernel(X_obs, X_obs) + 1e-4 * np.eye(len(X_obs))
        K_star = self._kernel(X_new, X_obs)

        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_centered))
        mu = K_star @ alpha + y_mean

        v = np.linalg.solve(L, K_star.T)
        var = 1.0 - np.sum(v ** 2, axis=0)
        var = np.maximum(var, 1e-6)

        return mu, var

    def _expected_improvement(self, mu, var, best_y):
        sigma = np.sqrt(var)
        z = (mu - best_y) / (sigma + 1e-10)
        ei = sigma * (z * norm_cdf(z) + norm_pdf(z))
        return ei

    def suggest(self):
        if len(self.X_observed) < self.n_initial:
            return sample_random(self.search_space)

        candidates = [sample_random(self.search_space) for _ in range(500)]
        X_cand = np.array([to_vector(c) for c in candidates])
        mu, var = self._fit_gp(X_cand)
        ei = self._expected_improvement(mu, var, max(self.y_observed))
        return candidates[np.argmax(ei)]

    def observe(self, params, score):
        self.X_observed.append(to_vector(params))
        self.y_observed.append(score)
```

Surrogate GP cho ra hai thứ tại mỗi điểm ứng viên: một điểm số dự đoán (mu) và một độ bất định (var). Expected Improvement cân bằng hai yếu tố này: nó ưu tiên những điểm mà model dự đoán điểm số cao, HOẶC những điểm có độ bất định cao. Ở giai đoạn đầu, phần lớn điểm có độ bất định cao nên optimizer sẽ exploration (khám phá). Về sau, nó tập trung vào vùng tiềm năng nhất.

### Bước 4: So sánh tất cả các phương pháp

Chạy cả ba phương pháp trên cùng một hàm mục tiêu (objective) tổng hợp và so sánh. Phần so sánh này dùng một wrapper đơn giản hóa, gọi mỗi optimizer với một hàm objective trực tiếp (không train model), nên API khác với các implementation dựa trên model ở trên:

```python
def synthetic_objective(params):
    lr = params["learning_rate"]
    depth = params["max_depth"]
    return -(np.log10(lr) + 2) ** 2 - (depth - 4) ** 2 + 10

param_grid = {
    "learning_rate": [0.001, 0.01, 0.1, 1.0],
    "max_depth": [2, 3, 4, 5, 6, 7, 8],
}

grid_best = None
grid_score = -float("inf")
grid_history = []
for combo in itertools.product(*param_grid.values()):
    params = dict(zip(param_grid.keys(), combo))
    score = synthetic_objective(params)
    grid_history.append((params, score))
    if score > grid_score:
        grid_score = score
        grid_best = params

param_dist = {
    "learning_rate": ("log_float", 0.001, 1.0),
    "max_depth": ("int", 2, 8),
}

rand_best = None
rand_score = -float("inf")
rand_history = []
rng = np.random.RandomState(42)
for _ in range(28):
    params = {k: sample(v, rng) for k, v in param_dist.items()}
    score = synthetic_objective(params)
    rand_history.append((params, score))
    if score > rand_score:
        rand_score = score
        rand_best = params

optimizer = SimpleBayesianOptimizer(param_dist, n_initial=5)
bayes_history = []
for _ in range(28):
    params = optimizer.suggest()
    score = synthetic_objective(params)
    optimizer.observe(params, score)
    bayes_history.append((params, score))
bayes_score = max(s for _, s in bayes_history)

print(f"{'Method':<20} {'Best Score':>12} {'Evaluations':>12}")
print("-" * 50)
print(f"{'Grid Search':<20} {grid_score:>12.4f} {len(grid_history):>12}")
print(f"{'Random Search':<20} {rand_score:>12.4f} {len(rand_history):>12}")
print(f"{'Bayesian Opt':<20} {bayes_score:>12.4f} {len(bayes_history):>12}")
```

Với cùng một budget, Bayesian optimization thường tìm được điểm số tốt nhất nhanh nhất vì nó không lãng phí các lần đánh giá vào những vùng rõ ràng là tệ. Random search bao phủ nhiều hơn grid search. Grid search chỉ thắng khi bạn có rất ít hyperparameter và có thể chấp nhận được việc exhaustive (vét cạn).

## Use It

### Optuna trong thực tế

Optuna là thư viện được khuyến nghị cho việc tuning hyperparameter một cách nghiêm túc. Nó hỗ trợ pruning, search phân tán, và visualization ngay khi cài đặt.

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True)
    n_est = trial.suggest_int("n_estimators", 50, 500)
    max_depth = trial.suggest_int("max_depth", 2, 10)

    model = GradientBoostingRegressor(
        learning_rate=lr,
        n_estimators=n_est,
        max_depth=max_depth,
    )
    model.fit(X_train, y_train)
    return mean_squared_error(y_val, model.predict(X_val))

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)

print(f"Best params: {study.best_params}")
print(f"Best MSE: {study.best_value:.4f}")
```

Các tính năng chính của Optuna:
- `suggest_float(..., log=True)` cho các tham số nên search theo thang log (learning rate, regularization)
- `suggest_int` cho tham số kiểu số nguyên
- `suggest_categorical` cho các lựa chọn rời rạc
- MedianPruner tích hợp sẵn để early stopping các trial tệ
- `study.trials_dataframe()` để phân tích

### Optuna với Pruning

Pruning dừng các trial không tiềm năng sớm, tiết kiệm rất nhiều compute. Đây là pattern:

```python
import optuna
from sklearn.model_selection import cross_val_score

def objective(trial):
    params = {
        "learning_rate": trial.suggest_float("lr", 1e-4, 0.5, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
    }

    model = GradientBoostingRegressor(**params)
    scores = cross_val_score(model, X_train, y_train, cv=3,
                             scoring="neg_mean_squared_error")
    mean_score = -scores.mean()

    trial.report(mean_score, step=0)
    if trial.should_prune():
        raise optuna.TrialPruned()

    return mean_score

pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5)
study = optuna.create_study(direction="minimize", pruner=pruner)
study.optimize(objective, n_trials=200)
```

`MedianPruner` dừng một trial nếu giá trị trung gian của nó tệ hơn median của tất cả các trial đã hoàn thành tại cùng bước (step). Pruning yêu cầu gọi `trial.report()` để báo cáo các metric trung gian và `trial.should_prune()` để kiểm tra xem trial có nên bị dừng hay không. `n_startup_trials=10` đảm bảo có ít nhất 10 trial hoàn thành đầy đủ trước khi pruning bắt đầu hoạt động. Cách này thường tiết kiệm 40-60% tổng compute.

### Các Tuner tích hợp sẵn của sklearn

Với các thí nghiệm nhanh, sklearn cung cấp `GridSearchCV`, `RandomizedSearchCV`, và `HalvingRandomSearchCV`:

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform, randint

param_dist = {
    "learning_rate": loguniform(1e-4, 0.5),
    "max_depth": randint(2, 10),
    "n_estimators": randint(50, 500),
}

search = RandomizedSearchCV(
    GradientBoostingRegressor(),
    param_dist,
    n_iter=100,
    cv=5,
    scoring="neg_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)
search.fit(X_train, y_train)
print(f"Best params: {search.best_params_}")
print(f"Best CV MSE: {-search.best_score_:.4f}")
```

Dùng `loguniform` từ scipy cho learning rate và regularization. Dùng `randint` cho các hyperparameter kiểu số nguyên. Cờ `n_jobs=-1` sẽ song song hóa trên toàn bộ CPU core.

### Các lỗi thường gặp trong Hyperparameter Tuning

**Rò rỉ dữ liệu (data leakage) qua preprocessing.** Nếu bạn fit một scaler trên toàn bộ dataset trước khi cross-validation, thông tin từ validation fold sẽ rò rỉ vào training. Luôn đặt preprocessing bên trong một `Pipeline` để nó chỉ được fit trên training fold.

**Overfit lên tập validation.** Chạy hàng nghìn trial thực chất là đang train trên tập validation. Dùng nested cross-validation cho các ước lượng hiệu năng cuối cùng, hoặc giữ lại một test set riêng biệt mà bạn không bao giờ đụng đến trong quá trình tuning.

**Search trong khoảng quá hẹp.** Nếu giá trị tốt nhất của bạn nằm ở biên của search space, nghĩa là bạn chưa search đủ rộng. Giá trị tối ưu có thể nằm ngoài khoảng đó. Luôn kiểm tra xem tham số tốt nhất có nằm ở rìa không.

**Bỏ qua hiệu ứng tương tác (interaction effects).** Learning rate và số lượng estimator tương tác mạnh với nhau trong boosting. Learning rate thấp cần nhiều estimator hơn. Tune riêng lẻ từng cái sẽ cho kết quả tệ hơn so với tune chúng cùng nhau.

**Không dùng early stopping cho các model iterative.** Với gradient boosting và neural network, đặt n_estimators hoặc epoch ở mức cao và dùng early stopping. Cách này luôn tốt hơn việc tune số lượng iteration như một hyperparameter.

## Bài tập

1. Chạy grid search và random search với cùng tổng budget (ví dụ: 50 lần đánh giá). So sánh điểm số tốt nhất tìm được. Chạy thí nghiệm 10 lần với các seed khác nhau. Random search thắng bao nhiêu lần?

2. Implement Hyperband từ đầu. Bắt đầu với 81 cấu hình, mỗi cái train 1 epoch. Giữ lại top 1/3 ở mỗi vòng và nhân ba budget của chúng. So sánh tổng compute (tổng tất cả epoch trên tất cả cấu hình) với việc chạy 81 cấu hình với đầy đủ budget.

3. Thêm một learning rate scheduler (cosine annealing) vào implementation gradient boosting từ Lesson 11. Nó có giúp ích gì so với learning rate cố định không?

4. Dùng Optuna để tune một RandomForestClassifier trên một dataset thực (ví dụ: breast cancer dataset của sklearn). Dùng `optuna.visualization.plot_param_importances(study)` để xem hyperparameter nào quan trọng nhất. Kết quả có khớp với thứ hạng quan trọng trong bài học này không?

5. Implement một acquisition function đơn giản (Expected Improvement) và minh họa exploration so với exploitation. Vẽ mean và độ bất định của surrogate model, và cho thấy EI chọn đánh giá ở đâu tiếp theo.

## Thuật ngữ chính

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Hyperparameter | "Một setting bạn tự chọn" | Một giá trị được thiết lập trước khi training, điều khiển quá trình học, không được học từ dữ liệu |
| Grid search | "Thử mọi tổ hợp" | Search exhaustive (vét cạn) trên một grid tham số đã chỉ định. Chi phí theo hàm mũ |
| Random search | "Cứ lấy mẫu ngẫu nhiên" | Lấy mẫu hyperparameter từ các phân phối. Bao phủ các chiều quan trọng tốt hơn grid search |
| Bayesian optimization | "Search thông minh" | Dùng một surrogate model của objective để quyết định nơi đánh giá tiếp theo, cân bằng giữa exploration và exploitation |
| Surrogate model | "Một xấp xỉ rẻ tiền" | Một model (thường là Gaussian process) xấp xỉ hàm objective tốn kém dựa trên các lần đánh giá đã quan sát |
| Acquisition function | "Tìm ở đâu tiếp theo" | Chấm điểm các điểm ứng viên bằng cách cân bằng giữa expected improvement và độ bất định. EI và UCB là các lựa chọn phổ biến |
| Early stopping | "Dừng lãng phí thời gian" | Kết thúc training sớm khi hiệu năng validation ngừng cải thiện |
| Hyperband | "Vòng đấu giải cho các cấu hình" | Phân bổ tài nguyên thích ứng: bắt đầu nhiều cấu hình với budget nhỏ, giữ lại cái tốt nhất và tăng budget cho chúng |
| Learning rate scheduler | "Đổi lr trong lúc training" | Một hàm điều chỉnh learning rate xuyên suốt quá trình training để hội tụ tốt hơn |

## Đọc thêm

- [Bergstra & Bengio: Random Search for Hyper-Parameter Optimization (2012)](https://jmlr.org/papers/v13/bergstra12a.html) - bài báo chứng minh random thắng grid
- [Snoek et al., Practical Bayesian Optimization of Machine Learning Algorithms (2012)](https://arxiv.org/abs/1206.2944) - Bayesian optimization cho ML
- [Li et al., Hyperband: A Novel Bandit-Based Approach (2018)](https://jmlr.org/papers/v18/16-558.html) - bài báo gốc về Hyperband
- [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902) - bài báo về Optuna
- [Probst et al., Tunability: Importance of Hyperparameters (2019)](https://jmlr.org/papers/v20/18-444.html) - hyperparameter nào thực sự quan trọng
