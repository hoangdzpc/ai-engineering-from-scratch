# ML Pipelines

> Model không phải là sản phẩm. Pipeline mới là sản phẩm. Pipeline là toàn bộ quá trình từ dữ liệu thô đến prediction được deploy, và mọi bước đều phải reproducible (tái tạo được).

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 2, Lesson 12 (Hyperparameter Tuning)
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Xây dựng một ML pipeline từ đầu, xâu chuỗi các bước imputation, scaling, encoding và training model thành một object reproducible duy nhất
- Nhận diện các tình huống data leakage và giải thích cách pipeline ngăn chặn chúng bằng việc chỉ fit transformer trên dữ liệu training
- Xây dựng một ColumnTransformer áp dụng preprocessing khác nhau cho feature dạng numeric và categorical
- Triển khai serialization cho pipeline và chứng minh rằng cùng một fitted pipeline cho ra kết quả giống hệt nhau ở cả training lẫn production

## Vấn đề

Bạn có một notebook load dữ liệu, điền giá trị thiếu bằng median, scale feature, train model, rồi in ra accuracy. Nó chạy được. Bạn ship nó.

Một tháng sau, ai đó retrain model và nhận được kết quả khác. Median được tính trên toàn bộ dataset kể cả dữ liệu test (data leakage). Các tham số scaling không được lưu lại, nên inference dùng thống kê khác. Code feature engineering bị copy paste giữa training và serving, rồi hai bản copy đó lệch nhau. Một cột categorical trong production xuất hiện giá trị mới mà encoder chưa từng thấy.

Đây không phải là những tình huống giả định. Đây là những lý do phổ biến nhất khiến hệ thống ML thất bại khi chạy production. Pipeline giải quyết tất cả những vấn đề này bằng cách đóng gói mọi bước biến đổi thành một object duy nhất, có thứ tự, và reproducible.

## Khái niệm

### Pipeline là gì

Pipeline là một chuỗi có thứ tự các phép biến đổi dữ liệu, theo sau bởi một model. Mỗi bước nhận output của bước trước làm input. Toàn bộ pipeline được fit một lần trên dữ liệu training. Ở thời điểm inference, cùng một fitted pipeline đó biến đổi dữ liệu mới và tạo ra prediction.

```mermaid
flowchart LR
    A[Raw Data] --> B[Impute Missing Values]
    B --> C[Scale Numeric Features]
    C --> D[Encode Categoricals]
    D --> E[Train Model]
    E --> F[Prediction]
```

Pipeline đảm bảo:
- Các phép biến đổi chỉ được fit trên dữ liệu training (không có leakage)
- Cùng những phép biến đổi đó được áp dụng ở thời điểm inference
- Toàn bộ object có thể được serialize và deploy như một artifact duy nhất
- Cross-validation áp dụng pipeline cho từng fold, ngăn ngừa leakage tinh vi

### Data Leakage: Kẻ giết người thầm lặng

Data leakage xảy ra khi thông tin từ tập test hoặc dữ liệu tương lai làm nhiễm bẩn quá trình training. Pipeline ngăn chặn những dạng phổ biến nhất của vấn đề này.

**Bị leak (sai):**
```python
X = df.drop("target", axis=1)
y = df["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test = X_scaled[:800], X_scaled[800:]
y_train, y_test = y[:800], y[800:]
```

Scaler đã nhìn thấy dữ liệu test. Mean và standard deviation bao gồm cả các mẫu test. Điều này làm accuracy ước tính bị thổi phồng.

**Đúng:**
```python
X_train, X_test = X[:800], X[800:]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Với một pipeline, bạn không cần phải lo nghĩ về việc này. Pipeline tự động xử lý nó.

### sklearn Pipeline

`Pipeline` của sklearn xâu chuỗi các transformer và một estimator. Nó cung cấp `.fit()`, `.predict()`, và `.score()` để áp dụng tất cả các bước theo đúng thứ tự.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression()),
])

pipe.fit(X_train, y_train)
predictions = pipe.predict(X_test)
```

Khi bạn gọi `pipe.fit(X_train, y_train)`:
1. Scaler gọi `fit_transform` trên X_train
2. Model gọi `fit` trên X_train đã được scale

Khi bạn gọi `pipe.predict(X_test)`:
1. Scaler gọi `transform` (không phải fit_transform) trên X_test
2. Model gọi `predict` trên X_test đã được scale

Scaler không bao giờ nhìn thấy dữ liệu test trong quá trình fitting. Đây chính là điểm mấu chốt.

### ColumnTransformer: Pipeline khác nhau cho cột khác nhau

Dataset thực tế có cả cột numeric lẫn categorical, cần preprocessing khác nhau. `ColumnTransformer` xử lý việc này.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

numeric_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, ["age", "income", "score"]),
    ("cat", categorical_pipe, ["city", "gender", "plan"]),
])

full_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", GradientBoostingClassifier()),
])
```

`handle_unknown="ignore"` trong OneHotEncoder rất quan trọng đối với production. Khi một category mới xuất hiện (một thành phố mà model chưa từng thấy), nó sẽ tạo ra vector zero thay vì bị crash.

### Experiment Tracking

Pipeline giúp việc training reproducible, nhưng bạn cũng cần theo dõi những gì đã xảy ra qua các experiment: hyperparameter nào đã được dùng, phiên bản dataset nào, metrics ra sao, code nào đang chạy.

**MLflow** là giải pháp mã nguồn mở phổ biến nhất:

```python
import mlflow

with mlflow.start_run():
    mlflow.log_param("max_depth", 5)
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("learning_rate", 0.1)

    pipe.fit(X_train, y_train)
    accuracy = pipe.score(X_test, y_test)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(pipe, "model")
```

Mỗi run đều được ghi lại với parameter, metric, artifact và toàn bộ model. Bạn có thể so sánh các run, tái tạo lại bất kỳ experiment nào, và deploy bất kỳ phiên bản model nào.

**Weights & Biases (wandb)** cung cấp chức năng tương tự với một dashboard được host sẵn:

```python
import wandb

wandb.init(project="my-pipeline")
wandb.config.update({"max_depth": 5, "n_estimators": 100})

pipe.fit(X_train, y_train)
accuracy = pipe.score(X_test, y_test)

wandb.log({"accuracy": accuracy})
```

### Model Versioning

Sau experiment tracking, bạn cần quản lý các phiên bản model. Model nào đang chạy production? Model nào đang ở staging? Model nào là của tuần trước?

MLflow's Model Registry cung cấp:
- **Version tracking:** Mỗi model được lưu sẽ nhận một số version
- **Stage transitions:** "Staging", "Production", "Archived"
- **Approval workflow:** Model phải được thăng cấp (promote) một cách tường minh lên production
- **Rollback:** Chuyển ngay lập tức về một phiên bản trước đó

### Data Versioning với DVC

Code được version bằng git. Dữ liệu cũng nên được version, nhưng git không xử lý được file lớn. DVC (Data Version Control) giải quyết vấn đề này.

```
dvc init
dvc add data/training.csv
git add data/training.csv.dvc data/.gitignore
git commit -m "Track training data"
dvc push
```

DVC lưu dữ liệu thực tế trong remote storage (S3, GCS, Azure) và giữ một file `.dvc` nhỏ trong git ghi lại hash. Khi bạn checkout một git commit, `dvc checkout` sẽ khôi phục lại chính xác dữ liệu đã được dùng.

Điều này có nghĩa mỗi git commit đều ghim (pin) cả code lẫn dữ liệu. Reproducibility hoàn chỉnh.

### Reproducible Experiments (Thí nghiệm có thể tái tạo)

Một experiment reproducible cần bốn yếu tố:

1. **Fixed random seeds:** Đặt seed cho numpy, random, và framework (torch, sklearn)
2. **Pinned dependencies:** requirements.txt hoặc poetry.lock với phiên bản chính xác
3. **Versioned data:** DVC hoặc tương đương
4. **Config files:** Tất cả hyperparameter nằm trong config, không hardcode

```python
import numpy as np
import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass
```

### Từ Notebook đến Production Pipeline

```mermaid
flowchart TD
    A[Jupyter Notebook] --> B[Extract functions]
    B --> C[Build Pipeline object]
    C --> D[Add config file for hyperparameters]
    D --> E[Add experiment tracking]
    E --> F[Add data validation]
    F --> G[Add tests]
    G --> H[Package for deployment]

    style A fill:#fdd,stroke:#333
    style H fill:#dfd,stroke:#333
```

Tiến trình điển hình:

1. **Notebook exploration:** Thử nghiệm nhanh, visualization, ý tưởng feature
2. **Extract functions:** Chuyển preprocessing, feature engineering, evaluation vào các module
3. **Build Pipeline:** Xâu chuỗi các phép biến đổi thành một sklearn Pipeline hoặc custom class
4. **Config management:** Chuyển toàn bộ hyperparameter vào một config YAML/JSON
5. **Experiment tracking:** Thêm logging bằng MLflow hoặc wandb
6. **Data validation:** Kiểm tra schema, phân phối dữ liệu, và các pattern giá trị thiếu trước khi training
7. **Tests:** Unit test cho các transformer, integration test cho toàn bộ pipeline
8. **Deployment:** Serialize pipeline, bọc trong một API (FastAPI, Flask), đóng container

### Các lỗi Pipeline thường gặp

| Lỗi | Vì sao nó tệ | Cách khắc phục |
|---------|-------------|-----|
| Fit trên toàn bộ dữ liệu trước khi split | Data leakage | Dùng Pipeline với cross_val_score |
| Feature engineering nằm ngoài pipeline | Phép biến đổi khác nhau giữa train và serve | Đưa tất cả phép biến đổi vào Pipeline |
| Không xử lý category chưa từng thấy | Crash production khi có giá trị mới | OneHotEncoder(handle_unknown="ignore") |
| Hardcode tên cột | Bị lỗi khi schema thay đổi | Dùng danh sách tên cột lấy từ config |
| Không có data validation | Prediction sai lặng lẽ khi dữ liệu xấu | Thêm kiểm tra schema trước khi predict |
| Training/serving skew | Model thấy feature khác nhau khi ở production | Dùng chung một Pipeline object cho cả hai |

## Xây dựng

Code trong `code/pipeline.py` xây dựng một ML pipeline hoàn chỉnh từ đầu:

### Bước 1: Custom Transformer

```python
class CustomTransformer:
    def __init__(self):
        self.means = None
        self.stds = None

    def fit(self, X):
        self.means = np.mean(X, axis=0)
        self.stds = np.std(X, axis=0)
        self.stds[self.stds == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.means) / self.stds

    def fit_transform(self, X):
        return self.fit(X).transform(X)
```

### Bước 2: Pipeline From Scratch

```python
class PipelineFromScratch:
    def __init__(self, steps):
        self.steps = steps

    def fit(self, X, y=None):
        X_current = X.copy()
        for name, step in self.steps[:-1]:
            X_current = step.fit_transform(X_current)
        name, model = self.steps[-1]
        model.fit(X_current, y)
        return self

    def predict(self, X):
        X_current = X.copy()
        for name, step in self.steps[:-1]:
            X_current = step.transform(X_current)
        name, model = self.steps[-1]
        return model.predict(X_current)
```

### Bước 3: Cross-Validation với Pipeline

Đoạn code này minh họa cách cross-validation với một pipeline ngăn chặn data leakage: scaler được fit riêng biệt trên dữ liệu training của từng fold.

### Bước 4: Full Production Pipeline với sklearn

Một pipeline hoàn chỉnh với `ColumnTransformer`, nhiều đường xử lý preprocessing khác nhau, và một model, được train với cross-validation đúng cách và có experiment logging.

## Đưa vào sản phẩm

Bài học này tạo ra:
- `outputs/prompt-ml-pipeline.md` -- một skill để xây dựng và debug ML pipeline
- `code/pipeline.py` -- một pipeline hoàn chỉnh, từ scratch cho đến sklearn

## Bài tập

1. Xây dựng một pipeline xử lý dataset có 3 cột numeric và 2 cột categorical. Dùng `ColumnTransformer` để áp dụng median imputation + scaling cho numeric và most-frequent imputation + one-hot encoding cho categorical. Train với 5-fold cross-validation.

2. Cố tình tạo ra data leakage: fit scaler trên toàn bộ dataset trước khi split. So sánh cross-validation score (bị leak) với cross-validation score của pipeline (sạch). Sự khác biệt lớn đến mức nào?

3. Serialize pipeline của bạn bằng `joblib.dump`. Load nó trong một script riêng biệt và chạy prediction. Xác nhận các prediction giống hệt nhau.

4. Thêm một custom transformer vào pipeline để tạo polynomial feature (bậc 2) cho hai cột numeric quan trọng nhất. Nó nên được đặt ở đâu trong pipeline?

5. Thiết lập MLflow tracking cho pipeline. Chạy 5 experiment với các hyperparameter khác nhau. Dùng MLflow UI (`mlflow ui`) để so sánh các run và chọn ra model tốt nhất.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Pipeline | "Chuỗi các phép biến đổi + model" | Một chuỗi có thứ tự các transformer đã fit và một model, được áp dụng như một khối duy nhất để ngăn leakage |
| Data leakage | "Thông tin test bị lọt vào training" | Sử dụng thông tin nằm ngoài tập training để xây dựng model, làm thổi phồng ước tính hiệu năng |
| ColumnTransformer | "Preprocessing khác nhau cho từng cột" | Áp dụng các pipeline khác nhau cho các tập con cột khác nhau, rồi gộp kết quả lại |
| Experiment tracking | "Ghi log các run" | Ghi lại parameter, metric, artifact và phiên bản code cho mỗi run training |
| MLflow | "Track và deploy model" | Nền tảng mã nguồn mở cho experiment tracking, model registry, và deployment |
| DVC | "Git cho dữ liệu" | Hệ thống version control cho file dữ liệu lớn, lưu hash trong git và dữ liệu trong remote storage |
| Model registry | "Danh mục phiên bản model" | Một hệ thống theo dõi các phiên bản model kèm nhãn stage (staging, production, archived) |
| Training/serving skew | "Nó chạy được trong notebook mà" | Sự khác biệt giữa cách dữ liệu được xử lý khi training so với khi inference, gây ra lỗi âm thầm |
| Reproducibility | "Cùng code, cùng kết quả" | Khả năng nhận được kết quả giống hệt nhau từ cùng một đoạn code, dữ liệu, và cấu hình |

## Đọc thêm

- [scikit-learn Pipeline docs](https://scikit-learn.org/stable/modules/compose.html) -- tài liệu tham khảo chính thức về pipeline
- [MLflow documentation](https://mlflow.org/docs/latest/index.html) -- experiment tracking và model registry
- [DVC documentation](https://dvc.org/doc) -- data versioning
- [Sculley et al., Hidden Technical Debt in Machine Learning Systems (2015)](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) -- bài báo kinh điển về độ phức tạp của hệ thống ML
- [Google ML Best Practices: Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) -- lời khuyên thực tiễn cho ML production
