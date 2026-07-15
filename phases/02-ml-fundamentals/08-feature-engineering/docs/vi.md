# Feature Engineering & Selection

> Một feature tốt đáng giá bằng cả ngàn data points.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 1 (Statistics for ML, Linear Algebra), Phase 2 Lessons 1-7
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Triển khai các phép biến đổi numerical (standardization, min-max scaling, log transform, binning) và giải thích khi nào nên dùng phép nào
- Xây dựng one-hot, label, và target encoding cho categorical features, đồng thời nhận diện rủi ro data leakage trong target encoding
- Xây dựng một TF-IDF vectorizer from scratch và giải thích tại sao nó vượt trội hơn so với đếm từ thô (raw word counts) trong bài toán text classification
- Áp dụng feature selection dựa trên filter (variance threshold, correlation, mutual information) để giảm chiều dữ liệu

## Vấn đề

Bạn có một dataset. Bạn chọn một algorithm. Bạn train nó. Kết quả tầm thường. Bạn thử một algorithm cầu kỳ hơn. Vẫn tầm thường. Bạn dành cả tuần tune hyperparameters. Cải thiện không đáng kể.

Rồi ai đó biến đổi raw data thành các features tốt hơn, và một logistic regression đơn giản đánh bại luôn ensemble gradient-boosted mà bạn đã tune kỹ lưỡng.

Chuyện này xảy ra liên tục. Trong classical ML, cách biểu diễn dữ liệu (representation) quan trọng hơn việc chọn algorithm. Một model dự đoán giá nhà với "diện tích" và "số phòng ngủ" sẽ đánh bại một model chỉ có "địa chỉ dưới dạng raw string", bất kể learner có tinh vi đến đâu. Algorithm chỉ có thể làm việc với những gì bạn cung cấp cho nó.

Feature engineering là quá trình biến đổi raw data thành các representation giúp model dễ dàng tìm ra pattern hơn. Feature selection là quá trình loại bỏ những features chỉ thêm noise mà không thêm signal. Kết hợp lại, đây là hoạt động có leverage cao nhất trong classical ML.

## Khái niệm

### Feature Pipeline

```mermaid
flowchart LR
    A[Raw Data] --> B[Handle Missing Values]
    B --> C[Numerical Transforms]
    B --> D[Categorical Encoding]
    B --> E[Text Features]
    C --> F[Feature Interactions]
    D --> F
    E --> F
    F --> G[Feature Selection]
    G --> H[Model-Ready Data]
```

### Numerical Features

Số thô hiếm khi sẵn sàng để đưa vào model. Các phép biến đổi phổ biến:

**Scaling:** Đưa các features về cùng một range để các algorithm dựa trên khoảng cách (K-Means, KNN, SVM) đối xử công bằng với tất cả features. Min-max scaling ánh xạ về [0, 1]. Standardization (z-score) ánh xạ về mean=0, std=1.

**Log transform:** Nén các phân phối lệch phải (right-skewed) như income, population, word counts. Biến các mối quan hệ nhân (multiplicative) thành mối quan hệ cộng (additive).

**Binning:** Chuyển giá trị liên tục thành các category. Hữu ích khi mối quan hệ giữa feature và target là phi tuyến nhưng theo dạng bậc thang (ví dụ: nhóm tuổi).

**Polynomial features:** Tạo các term x^2, x^3, x1*x2. Cho phép linear models nắm bắt các mối quan hệ phi tuyến, đánh đổi bằng việc tăng số lượng features.

### Categorical Features

Model cần số. Category cần được encode.

**One-hot encoding:** Tạo một cột nhị phân cho mỗi category. "color = red/blue/green" trở thành ba cột: is_red, is_blue, is_green. Hoạt động tốt với features có cardinality thấp nhưng bùng nổ số chiều khi có nhiều category.

**Label encoding:** Ánh xạ mỗi category thành một số nguyên: red=0, blue=1, green=2. Tạo ra thứ tự giả (false ordering, model có thể nghĩ green > blue > red). Chỉ phù hợp với các model dạng tree, vốn split trên từng giá trị riêng lẻ.

**Target encoding:** Thay mỗi category bằng giá trị trung bình của biến target ứng với category đó. Mạnh mẽ nhưng nguy hiểm: rủi ro data leakage cao. Phải được tính toán chỉ trên training data rồi mới áp dụng lên test data.

### Text Features

**Count vectorizer:** Đếm số lần mỗi từ xuất hiện trong một document. "the cat sat on the mat" trở thành {the: 2, cat: 1, sat: 1, on: 1, mat: 1}.

**TF-IDF:** Term Frequency-Inverse Document Frequency. Gán trọng số cho từ dựa trên mức độ độc đáo của nó trên toàn bộ documents. Các từ phổ biến như "the" nhận trọng số thấp. Các từ hiếm, đặc trưng nhận trọng số cao.

```
TF(word, doc) = count(word in doc) / total words in doc
IDF(word) = log(total docs / docs containing word)
TF-IDF = TF * IDF
```

### Missing Values

Dữ liệu thực tế luôn có lỗ hổng. Các chiến lược xử lý:

- **Drop rows:** Chỉ khi missing data hiếm và ngẫu nhiên
- **Mean/median imputation:** Đơn giản, giữ nguyên hình dạng phân phối (median bền vững hơn trước outliers)
- **Mode imputation:** Dành cho categorical features
- **Indicator column:** Thêm một cột nhị phân "was_this_missing" trước khi impute. Bản thân việc dữ liệu bị thiếu cũng có thể mang tính thông tin
- **Forward/backward fill:** Dành cho dữ liệu time series

### Feature Interaction

Đôi khi mối quan hệ nằm ở sự kết hợp. "Height" và "weight" riêng lẻ ít dự đoán được bằng "BMI = weight / height^2". Feature interactions nhân số chiều feature lên nhiều lần, vì vậy hãy dùng domain knowledge để chọn đúng những interaction cần thiết.

### Feature Selection

Nhiều features hơn không phải lúc nào cũng tốt hơn. Các features không liên quan sẽ thêm noise, tăng thời gian training, và có thể gây overfitting.

**Filter methods (pre-model):**
- Correlation: loại bỏ các features có tương quan cao với nhau (dư thừa)
- Mutual information: đo lường mức độ hiểu biết về một feature giúp giảm sự bất định về target
- Variance threshold: loại bỏ các features gần như không biến thiên

**Wrapper methods (model-based):**
- L1 regularization (Lasso): đẩy trọng số của các features không liên quan về đúng bằng 0
- Recursive feature elimination: train, loại bỏ feature ít quan trọng nhất, lặp lại

**Tại sao selection quan trọng:** Một model với 10 features tốt thường sẽ vượt trội hơn một model với 10 features tốt cộng thêm 90 features nhiễu. Các features nhiễu tạo cơ hội cho model overfit trên những pattern trong training data mà không generalize được.

```figure
feature-scaling
```

## Thực hành xây dựng

### Bước 1: Numerical transforms from scratch

```python
import math


def min_max_scale(values):
    min_val = min(values)
    max_val = max(values)
    if max_val == min_val:
        return [0.0] * len(values)
    return [(v - min_val) / (max_val - min_val) for v in values]


def standardize(values):
    n = len(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / n
    std = math.sqrt(variance) if variance > 0 else 1.0
    return [(v - mean) / std for v in values]


def log_transform(values):
    return [math.log(v + 1) for v in values]


def bin_values(values, n_bins=5):
    min_val = min(values)
    max_val = max(values)
    bin_width = (max_val - min_val) / n_bins
    if bin_width == 0:
        return [0] * len(values)
    result = []
    for v in values:
        bin_idx = int((v - min_val) / bin_width)
        bin_idx = min(bin_idx, n_bins - 1)
        result.append(bin_idx)
    return result


def polynomial_features(row, degree=2):
    n = len(row)
    result = list(row)
    if degree >= 2:
        for i in range(n):
            result.append(row[i] ** 2)
        for i in range(n):
            for j in range(i + 1, n):
                result.append(row[i] * row[j])
    return result
```

### Bước 2: Categorical encoding from scratch

```python
def one_hot_encode(values):
    categories = sorted(set(values))
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    n_cats = len(categories)

    encoded = []
    for v in values:
        row = [0] * n_cats
        row[cat_to_idx[v]] = 1
        encoded.append(row)

    return encoded, categories


def label_encode(values):
    categories = sorted(set(values))
    cat_to_int = {cat: i for i, cat in enumerate(categories)}
    return [cat_to_int[v] for v in values], cat_to_int


def target_encode(feature_values, target_values, smoothing=10):
    global_mean = sum(target_values) / len(target_values)

    category_stats = {}
    for feat, target in zip(feature_values, target_values):
        if feat not in category_stats:
            category_stats[feat] = {"sum": 0.0, "count": 0}
        category_stats[feat]["sum"] += target
        category_stats[feat]["count"] += 1

    encoding = {}
    for cat, stats in category_stats.items():
        cat_mean = stats["sum"] / stats["count"]
        weight = stats["count"] / (stats["count"] + smoothing)
        encoding[cat] = weight * cat_mean + (1 - weight) * global_mean

    return [encoding[v] for v in feature_values], encoding
```

### Bước 3: Text features from scratch

```python
def count_vectorize(documents):
    vocab = {}
    idx = 0
    for doc in documents:
        for word in doc.lower().split():
            if word not in vocab:
                vocab[word] = idx
                idx += 1

    vectors = []
    for doc in documents:
        vec = [0] * len(vocab)
        for word in doc.lower().split():
            vec[vocab[word]] += 1
        vectors.append(vec)

    return vectors, vocab


def tfidf(documents):
    n_docs = len(documents)

    vocab = {}
    idx = 0
    for doc in documents:
        for word in doc.lower().split():
            if word not in vocab:
                vocab[word] = idx
                idx += 1

    doc_freq = {}
    for doc in documents:
        seen = set()
        for word in doc.lower().split():
            if word not in seen:
                doc_freq[word] = doc_freq.get(word, 0) + 1
                seen.add(word)

    vectors = []
    for doc in documents:
        words = doc.lower().split()
        word_count = len(words)
        tf_map = {}
        for word in words:
            tf_map[word] = tf_map.get(word, 0) + 1

        vec = [0.0] * len(vocab)
        for word, count in tf_map.items():
            tf = count / word_count
            idf = math.log(n_docs / doc_freq[word])
            vec[vocab[word]] = tf * idf
        vectors.append(vec)

    return vectors, vocab
```

### Bước 4: Missing value imputation from scratch

```python
def impute_mean(values):
    present = [v for v in values if v is not None]
    if not present:
        return [0.0] * len(values), 0.0
    mean = sum(present) / len(present)
    return [v if v is not None else mean for v in values], mean


def impute_median(values):
    present = sorted(v for v in values if v is not None)
    if not present:
        return [0.0] * len(values), 0.0
    n = len(present)
    if n % 2 == 0:
        median = (present[n // 2 - 1] + present[n // 2]) / 2
    else:
        median = present[n // 2]
    return [v if v is not None else median for v in values], median


def impute_mode(values):
    present = [v for v in values if v is not None]
    if not present:
        return values, None
    counts = {}
    for v in present:
        counts[v] = counts.get(v, 0) + 1
    mode = max(counts, key=counts.get)
    return [v if v is not None else mode for v in values], mode


def add_missing_indicator(values):
    return [0 if v is not None else 1 for v in values]
```

### Bước 5: Feature selection from scratch

```python
def correlation(x, y):
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / n
    std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x) / n)
    std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y) / n)
    if std_x == 0 or std_y == 0:
        return 0.0
    return cov / (std_x * std_y)


def mutual_information(feature, target, n_bins=10):
    feat_min = min(feature)
    feat_max = max(feature)
    bin_width = (feat_max - feat_min) / n_bins if feat_max != feat_min else 1.0
    feat_binned = [
        min(int((f - feat_min) / bin_width), n_bins - 1) for f in feature
    ]

    n = len(feature)
    target_classes = sorted(set(target))

    feat_bins = sorted(set(feat_binned))
    p_feat = {}
    for b in feat_bins:
        p_feat[b] = feat_binned.count(b) / n

    p_target = {}
    for t in target_classes:
        p_target[t] = target.count(t) / n

    mi = 0.0
    for b in feat_bins:
        for t in target_classes:
            joint_count = sum(
                1 for fb, tv in zip(feat_binned, target) if fb == b and tv == t
            )
            p_joint = joint_count / n
            if p_joint > 0:
                mi += p_joint * math.log(p_joint / (p_feat[b] * p_target[t]))

    return mi


def variance_threshold(features, threshold=0.01):
    n_features = len(features[0])
    n_samples = len(features)
    selected = []

    for j in range(n_features):
        col = [features[i][j] for i in range(n_samples)]
        mean = sum(col) / n_samples
        var = sum((v - mean) ** 2 for v in col) / n_samples
        if var >= threshold:
            selected.append(j)

    return selected


def remove_correlated(features, threshold=0.9):
    n_features = len(features[0])
    n_samples = len(features)

    to_remove = set()
    for i in range(n_features):
        if i in to_remove:
            continue
        col_i = [features[r][i] for r in range(n_samples)]
        for j in range(i + 1, n_features):
            if j in to_remove:
                continue
            col_j = [features[r][j] for r in range(n_samples)]
            corr = abs(correlation(col_i, col_j))
            if corr >= threshold:
                to_remove.add(j)

    return [i for i in range(n_features) if i not in to_remove]
```

### Bước 6: Pipeline đầy đủ và demo

```python
import random


def make_housing_data(n=200, seed=42):
    random.seed(seed)
    data = []
    for _ in range(n):
        sqft = random.uniform(500, 5000)
        bedrooms = random.choice([1, 2, 3, 4, 5])
        age = random.uniform(0, 50)
        neighborhood = random.choice(["downtown", "suburbs", "rural"])
        has_pool = random.choice([True, False])

        sqft_with_missing = sqft if random.random() > 0.05 else None
        age_with_missing = age if random.random() > 0.08 else None

        price = (
            50 * sqft
            + 20000 * bedrooms
            - 1000 * age
            + (50000 if neighborhood == "downtown" else 10000 if neighborhood == "suburbs" else 0)
            + (15000 if has_pool else 0)
            + random.gauss(0, 20000)
        )

        data.append({
            "sqft": sqft_with_missing,
            "bedrooms": bedrooms,
            "age": age_with_missing,
            "neighborhood": neighborhood,
            "has_pool": has_pool,
            "price": price,
        })
    return data


if __name__ == "__main__":
    data = make_housing_data(200)

    print("=== Raw Data Sample ===")
    for row in data[:3]:
        print(f"  {row}")

    sqft_raw = [d["sqft"] for d in data]
    age_raw = [d["age"] for d in data]
    prices = [d["price"] for d in data]

    print("\n=== Missing Value Handling ===")
    sqft_missing = sum(1 for v in sqft_raw if v is None)
    age_missing = sum(1 for v in age_raw if v is None)
    print(f"  sqft missing: {sqft_missing}/{len(sqft_raw)}")
    print(f"  age missing: {age_missing}/{len(age_raw)}")

    sqft_indicator = add_missing_indicator(sqft_raw)
    age_indicator = add_missing_indicator(age_raw)
    sqft_imputed, sqft_fill = impute_median(sqft_raw)
    age_imputed, age_fill = impute_mean(age_raw)
    print(f"  sqft filled with median: {sqft_fill:.0f}")
    print(f"  age filled with mean: {age_fill:.1f}")

    print("\n=== Numerical Transforms ===")
    sqft_scaled = standardize(sqft_imputed)
    age_scaled = min_max_scale(age_imputed)
    sqft_log = log_transform(sqft_imputed)
    age_binned = bin_values(age_imputed, n_bins=5)
    print(f"  sqft standardized: mean={sum(sqft_scaled)/len(sqft_scaled):.4f}, std={math.sqrt(sum(v**2 for v in sqft_scaled)/len(sqft_scaled)):.4f}")
    print(f"  age min-max: [{min(age_scaled):.2f}, {max(age_scaled):.2f}]")
    print(f"  age bins: {sorted(set(age_binned))}")

    print("\n=== Categorical Encoding ===")
    neighborhoods = [d["neighborhood"] for d in data]

    ohe, ohe_cats = one_hot_encode(neighborhoods)
    print(f"  One-hot categories: {ohe_cats}")
    print(f"  Sample encoding: {neighborhoods[0]} -> {ohe[0]}")

    le, le_map = label_encode(neighborhoods)
    print(f"  Label encoding map: {le_map}")

    te, te_map = target_encode(neighborhoods, prices, smoothing=10)
    print(f"  Target encoding: {({k: round(v) for k, v in te_map.items()})}")

    print("\n=== Text Features ===")
    descriptions = [
        "large modern house with pool",
        "small cozy cottage near downtown",
        "spacious family home with large yard",
        "modern apartment downtown with view",
        "rustic cabin in rural area",
    ]
    cv, cv_vocab = count_vectorize(descriptions)
    print(f"  Vocabulary size: {len(cv_vocab)}")
    print(f"  Doc 0 non-zero features: {sum(1 for v in cv[0] if v > 0)}")

    tf, tf_vocab = tfidf(descriptions)
    print(f"  TF-IDF vocabulary size: {len(tf_vocab)}")
    top_words = sorted(tf_vocab.keys(), key=lambda w: tf[0][tf_vocab[w]], reverse=True)[:3]
    print(f"  Doc 0 top TF-IDF words: {top_words}")

    print("\n=== Polynomial Features ===")
    sample_row = [sqft_scaled[0], age_scaled[0]]
    poly = polynomial_features(sample_row, degree=2)
    print(f"  Input: {[round(v, 4) for v in sample_row]}")
    print(f"  Polynomial: {[round(v, 4) for v in poly]}")
    print(f"  Features: [x1, x2, x1^2, x2^2, x1*x2]")

    print("\n=== Feature Selection ===")
    feature_matrix = [
        [sqft_scaled[i], age_scaled[i], float(sqft_indicator[i]), float(age_indicator[i])]
        + ohe[i]
        for i in range(len(data))
    ]

    print(f"  Total features: {len(feature_matrix[0])}")

    surviving_var = variance_threshold(feature_matrix, threshold=0.01)
    print(f"  After variance threshold (0.01): {len(surviving_var)} features kept")

    surviving_corr = remove_correlated(feature_matrix, threshold=0.9)
    print(f"  After correlation filter (0.9): {len(surviving_corr)} features kept")

    binary_prices = [1 if p > sum(prices) / len(prices) else 0 for p in prices]
    print("\n  Mutual information with target:")
    feature_names = ["sqft", "age", "sqft_missing", "age_missing"] + [f"neigh_{c}" for c in ohe_cats]
    for j in range(len(feature_matrix[0])):
        col = [feature_matrix[i][j] for i in range(len(feature_matrix))]
        mi = mutual_information(col, binary_prices, n_bins=10)
        print(f"    {feature_names[j]}: MI={mi:.4f}")

    print("\n  Correlation with price:")
    for j in range(len(feature_matrix[0])):
        col = [feature_matrix[i][j] for i in range(len(feature_matrix))]
        corr = correlation(col, prices)
        print(f"    {feature_names[j]}: r={corr:.4f}")
```

## Ứng dụng thực tế

Với scikit-learn, các phép biến đổi này trở thành các pipeline có thể ghép nối (composable):

```python
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif, VarianceThreshold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("encoder", OneHotEncoder(sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, ["sqft", "age"]),
    ("cat", categorical_pipe, ["neighborhood"]),
])
```

Các phiên bản from-scratch cho thấy chính xác điều gì diễn ra bên trong mỗi phép biến đổi. Các phiên bản thư viện bổ sung xử lý edge-case, hỗ trợ sparse matrix, và khả năng ghép pipeline, nhưng phần toán học thì vẫn giống nhau.

## Sản phẩm bàn giao

Bài học này tạo ra:
- `outputs/prompt-feature-engineer.md` - một prompt để engineer features từ raw data một cách có hệ thống

## Bài tập

1. Thêm robust scaling (dùng median và interquartile range thay vì mean và standard deviation) vào các phép numerical transforms. So sánh với standard scaling trên dữ liệu có outliers cực đoan.
2. Triển khai leave-one-out target encoding: với mỗi row, tính target mean loại trừ chính giá trị target của row đó. Chỉ ra cách này giảm overfitting so với naive target encoding.
3. Xây dựng một pipeline feature selection tự động, kết hợp variance threshold, correlation filtering, và mutual information ranking. Áp dụng lên housing dataset và so sánh hiệu năng model (dùng linear regression đơn giản) khi dùng tất cả features so với khi dùng features đã chọn lọc.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Feature engineering | "Tạo thêm cột mới" | Biến đổi raw data thành các representation làm lộ ra pattern cho model |
| Standardization | "Làm cho nó chuẩn" | Trừ đi mean rồi chia cho standard deviation để feature có mean=0 và std=1 |
| One-hot encoding | "Tạo dummy variables" | Tạo một cột nhị phân cho mỗi category, trong đó đúng một cột bằng 1 ở mỗi row |
| Target encoding | "Dùng đáp án để encode" | Thay mỗi category bằng giá trị target trung bình của category đó, có smoothing để tránh overfitting |
| TF-IDF | "Đếm từ kiểu cầu kỳ" | Term Frequency nhân Inverse Document Frequency: từ được gán trọng số dựa trên mức độ đặc trưng của nó trên toàn corpus |
| Imputation | "Điền vào chỗ trống" | Thay thế giá trị thiếu bằng giá trị ước lượng (mean, median, mode, hoặc do model dự đoán) |
| Feature selection | "Loại bỏ các cột xấu" | Loại bỏ các features gây nhiễu hoặc dư thừa, chỉ giữ lại những features có signal về target |
| Mutual information | "Một thứ cho ta biết bao nhiêu về thứ khác" | Thước đo mức giảm sự bất định về biến Y khi quan sát biến X |
| Data leakage | "Vô tình gian lận" | Sử dụng thông tin trong lúc training mà sẽ không có sẵn tại thời điểm predict, khiến kết quả trông lạc quan giả tạo |

## Đọc thêm

- [Feature Engineering and Selection (Max Kuhn & Kjell Johnson)](http://www.feat.engineering/) - sách online miễn phí bao quát toàn bộ bức tranh về feature engineering
- [scikit-learn Preprocessing Guide](https://scikit-learn.org/stable/modules/preprocessing.html) - tài liệu tham khảo thực tiễn cho mọi phép biến đổi tiêu chuẩn
- [Target Encoding Done Right (Micci-Barreca, 2001)](https://dl.acm.org/doi/10.1145/507533.507538) - bài báo gốc về target encoding kèm smoothing
