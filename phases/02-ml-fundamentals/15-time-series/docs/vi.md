# Time Series Fundamentals

> Hiệu suất quá khứ có dự đoán được kết quả tương lai, nếu bạn kiểm tra stationarity trước.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 2, Lessons 01-09
**Thời gian:** ~90 phút

## Learning Objectives

- Decompose một time series thành các thành phần trend, seasonality, và residual, đồng thời kiểm tra stationarity
- Implement lag features và rolling statistics để chuyển một time series thành một bài toán supervised learning
- Xây dựng một framework walk-forward validation ngăn future data rò rỉ vào training
- Giải thích tại sao random train/test split là không hợp lệ đối với time series và minh họa khoảng cách hiệu suất so với temporal split đúng cách

## The Problem

Bạn có dữ liệu được sắp xếp theo thời gian. Doanh số hàng ngày, nhiệt độ hàng giờ, mức sử dụng CPU theo phút, giá cổ phiếu hàng tuần. Bạn muốn dự đoán giá trị tiếp theo, tuần tiếp theo, quý tiếp theo.

Bạn dùng đến bộ công cụ ML tiêu chuẩn: random train/test split, cross-validation, feature matrix đưa vào, prediction lấy ra. Mọi bước đều sai.

Time series phá vỡ các giả định mà standard ML dựa vào. Các samples không độc lập, nhiệt độ hôm nay phụ thuộc vào hôm qua. Random splits làm rò rỉ thông tin tương lai vào quá khứ. Các features trông rất tốt trong backtest lại thất bại trong production vì chúng dựa vào các pattern thay đổi theo thời gian.

Một model đạt 95% accuracy với random cross-validation có thể chỉ đạt 55% với đánh giá dựa trên thời gian đúng cách. Sự khác biệt này không phải là chi tiết kỹ thuật vặt vãnh. Đó là sự khác biệt giữa một model chỉ hoạt động trên giấy và một model hoạt động thực sự trong production.

Bài học này bao gồm các nền tảng: điều gì làm time data khác biệt, cách đánh giá model một cách trung thực, và cách biến một time series thành các features mà các model ML tiêu chuẩn có thể sử dụng.

## The Concept

### What Makes Time Series Different

Standard ML giả định i.i.d., independent and identically distributed. Mỗi sample được lấy từ cùng một distribution, độc lập với các samples khác. Time series vi phạm cả hai:

- **Không độc lập.** Giá cổ phiếu hôm nay phụ thuộc vào hôm qua. Doanh số tuần này tương quan với tuần trước.
- **Không cùng distribution.** Distribution thay đổi theo thời gian. Doanh số tháng 12 trông khác doanh số tháng 3.

Những vi phạm này không hề nhỏ. Chúng thay đổi cách bạn xây dựng features, cách bạn đánh giá model, và những algorithm nào sẽ hoạt động.

```mermaid
flowchart LR
    subgraph IID["Standard ML (i.i.d.)"]
        direction TB
        S1[Sample 1] ~~~ S2[Sample 2]
        S2 ~~~ S3[Sample 3]
    end
    subgraph TS["Time Series (not i.i.d.)"]
        direction LR
        T1[t=1] --> T2[t=2]
        T2 --> T3[t=3]
        T3 --> T4[t=4]
    end

    style S1 fill:#dfd
    style S2 fill:#dfd
    style S3 fill:#dfd
    style T1 fill:#ffd
    style T2 fill:#ffd
    style T3 fill:#ffd
    style T4 fill:#ffd
```

Trong standard ML, các samples có thể hoán đổi cho nhau. Xáo trộn chúng không thay đổi gì cả. Trong time series, thứ tự là tất cả. Xáo trộn sẽ phá hủy signal.

### Components of a Time Series

Mỗi time series là một sự kết hợp của:

```mermaid
flowchart TD
    A[Observed Time Series] --> B[Trend]
    A --> C[Seasonality]
    A --> D[Residual/Noise]

    B --> E[Long-term direction: up, down, flat]
    C --> F[Repeating patterns: daily, weekly, yearly]
    D --> G[Random variation after removing trend and seasonality]
```

- **Trend**: Hướng đi dài hạn. Revenue tăng trưởng 10% mỗi năm. Nhiệt độ toàn cầu đang tăng.
- **Seasonality**: Các pattern lặp lại theo các khoảng thời gian cố định. Doanh số retail tăng vọt vào tháng 12. Sử dụng điều hòa không khí đạt đỉnh vào tháng 7.
- **Residual**: Phần còn lại sau khi loại bỏ trend và seasonality. Nếu residual trông giống white noise, decomposition đã nắm bắt được signal.

### Stationarity

Một time series là stationary nếu các thuộc tính thống kê của nó (mean, variance, autocorrelation) không thay đổi theo thời gian. Hầu hết các phương pháp forecasting đều giả định stationarity.

**Tại sao điều này quan trọng:** Một series non-stationary có mean bị trôi dạt. Một model được train trên dữ liệu tháng 1 đã học một mean khác với những gì tháng 2 sẽ thể hiện. Nó sẽ sai một cách có hệ thống.

**Cách kiểm tra:** Tính rolling mean và rolling standard deviation trên các windows. Nếu chúng trôi dạt, series là non-stationary.

**Cách khắc phục:** Differencing. Thay vì model các giá trị thô, hãy model sự thay đổi giữa các giá trị liên tiếp:

```
diff[t] = value[t] - value[t-1]
```

Nếu một vòng differencing không làm cho series trở nên stationary, hãy áp dụng lại lần nữa (second-order differencing). Hầu hết các series trong thực tế cần nhiều nhất là hai vòng.

**Ví dụ:**

Series gốc: [100, 102, 106, 112, 120]
First difference:  [2, 4, 6, 8] (vẫn có xu hướng tăng)
Second difference:  [2, 2, 2] (không đổi, stationary)

Series gốc có một trend bậc hai (quadratic). First differencing biến nó thành một trend tuyến tính. Second differencing làm nó phẳng. Trong thực tế, bạn hiếm khi cần nhiều hơn hai vòng.

**Formal test:** Augmented Dickey-Fuller (ADF) test là bài kiểm tra thống kê tiêu chuẩn cho stationarity. Null hypothesis là "series là non-stationary." Một p-value dưới 0.05 nghĩa là bạn có thể bác bỏ null và kết luận stationarity. Chúng ta sẽ không implement ADF from scratch (nó đòi hỏi các bảng asymptotic distribution), nhưng cách tiếp cận rolling statistics trong code của chúng ta đưa ra một cách kiểm tra trực quan thực tế.

### Autocorrelation

Autocorrelation đo lường mức độ một giá trị tại thời điểm t tương quan với giá trị tại thời điểm t-k (k bước trong quá khứ). Autocorrelation function (ACF) vẽ đồ thị tương quan này cho mỗi lag k.

**ACF cho bạn biết:**
- Series nhớ được bao xa về quá khứ. Nếu ACF giảm về 0 sau lag 5, các giá trị hơn 5 bước trước không còn liên quan.
- Liệu seasonality có tồn tại hay không. Nếu ACF tăng vọt tại lag 12 (dữ liệu theo tháng), có seasonality theo năm.
- Nên tạo bao nhiêu lag features. Sử dụng các lag cho đến khi ACF trở nên không đáng kể.

**PACF (Partial Autocorrelation Function)** loại bỏ các tương quan gián tiếp. Nếu hôm nay tương quan với 3 ngày trước chỉ vì cả hai đều tương quan với hôm qua, PACF tại lag 3 sẽ bằng 0 trong khi ACF tại lag 3 thì không.

### Lag Features: Turning Time Series into Supervised Learning

Các model ML tiêu chuẩn cần một feature matrix X và một target y. Time series cho bạn một cột giá trị duy nhất. Cầu nối là lag features.

Lấy series [10, 12, 14, 13, 15] và tạo các features lag-1 và lag-2:

| lag_2 | lag_1 | target |
|-------|-------|--------|
| 10    | 12    | 14     |
| 12    | 14    | 13     |
| 14    | 13    | 15     |

Bây giờ bạn có một bài toán regression tiêu chuẩn. Bất kỳ model ML nào (linear regression, random forest, gradient boosting) đều có thể dự đoán target từ các lags.

Các features bổ sung bạn có thể engineer:
- **Rolling statistics:** mean, std, min, max trên k giá trị gần nhất
- **Calendar features:** day of week, month, is_holiday, is_weekend
- **Differenced values:** thay đổi so với bước trước
- **Expanding statistics:** cumulative mean, cumulative sum
- **Ratio features:** giá trị hiện tại / rolling mean (cách xa bao nhiêu so với average gần đây)
- **Interaction features:** lag_1 * day_of_week (hiệu ứng weekday lên momentum)

**Cần bao nhiêu lags?** Sử dụng autocorrelation function. Nếu ACF có ý nghĩa cho đến lag 10, hãy dùng ít nhất 10 lags. Nếu có seasonality theo tuần, hãy bao gồm lag 7 (và có thể cả lag 14). Nhiều lags hơn cho model nhiều lịch sử hơn nhưng cũng nhiều features hơn để fit, làm tăng nguy cơ overfitting.

**Cái bẫy target alignment.** Khi tạo lag features, target phải là giá trị tại thời điểm t, và tất cả các features phải sử dụng các giá trị tại thời điểm t-1 hoặc sớm hơn. Nếu bạn vô tình đưa giá trị tại thời điểm t vào như một feature, bạn sẽ có một predictor hoàn hảo, và một model hoàn toàn vô dụng. Đây là bug phổ biến nhất trong time series feature engineering.

### Walk-Forward Validation

Đây là khái niệm quan trọng nhất trong bài học này. Standard k-fold cross-validation gán ngẫu nhiên các samples vào train và test. Đối với time series, điều này làm rò rỉ thông tin tương lai.

```mermaid
flowchart TD
    subgraph WRONG["Random Split (WRONG)"]
        direction LR
        W1[Jan] --> W2[Mar]
        W2 --> W3[Feb]
        W3 --> W4[May]
        W4 --> W5[Apr]
        style W1 fill:#fdd
        style W3 fill:#fdd
        style W5 fill:#fdd
        style W2 fill:#dfd
        style W4 fill:#dfd
    end

    subgraph RIGHT["Walk-Forward (CORRECT)"]
        direction LR
        R1["Train: Jan-Mar"] --> R2["Test: Apr"]
        R3["Train: Jan-Apr"] --> R4["Test: May"]
        R5["Train: Jan-May"] --> R6["Test: Jun"]
        style R1 fill:#dfd
        style R2 fill:#fdd
        style R3 fill:#dfd
        style R4 fill:#fdd
        style R5 fill:#dfd
        style R6 fill:#fdd
    end
```

Walk-forward validation:
1. Train trên dữ liệu cho đến thời điểm t
2. Predict tại thời điểm t+1 (hoặc t+1 đến t+k cho multi-step)
3. Trượt window về phía trước
4. Lặp lại

Mỗi test fold chỉ chứa dữ liệu đến sau tất cả dữ liệu training. Không có future leakage. Điều này cho bạn một ước tính trung thực về việc model sẽ hoạt động ra sao khi được deploy.

**Expanding window** sử dụng toàn bộ dữ liệu lịch sử để training (window mở rộng). **Sliding window** sử dụng một training window có kích thước cố định (window trượt). Dùng expanding khi bạn tin rằng dữ liệu cũ vẫn còn liên quan. Dùng sliding khi thế giới thay đổi và dữ liệu cũ gây hại.

### ARIMA Intuition

ARIMA là model time series cổ điển. Nó có ba thành phần:

- **AR (Autoregressive):** Dự đoán từ các giá trị quá khứ. AR(p) sử dụng p giá trị gần nhất.
- **I (Integrated):** Differencing để đạt được stationarity. I(d) áp dụng d vòng differencing.
- **MA (Moving Average):** Dự đoán từ các lỗi forecast quá khứ. MA(q) sử dụng q lỗi gần nhất.

ARIMA(p, d, q) kết hợp cả ba. Bạn chọn p, d, q dựa trên phân tích ACF/PACF hoặc automated search (auto-ARIMA).

Chúng ta sẽ không implement ARIMA from scratch, nó đòi hỏi numerical optimization vượt quá phạm vi của bài học này. Insight quan trọng là hiểu mỗi thành phần làm gì để bạn có thể diễn giải kết quả ARIMA và biết khi nào nên sử dụng nó.

### When to Use What

| Approach | Best For | Handles Seasonality | Handles External Features |
|----------|---------|-------------------|------------------------|
| Lag features + ML | Tabular với nhiều external features | Với calendar features | Có |
| ARIMA | Series đơn biến duy nhất, ngắn hạn | SARIMA variant | Không (ARIMAX cho trường hợp giới hạn) |
| Exponential smoothing | Trend + seasonality đơn giản | Có (Holt-Winters) | Không |
| Prophet | Business forecasting, holidays | Có (Fourier terms) | Giới hạn |
| Neural networks (LSTM, Transformer) | Long sequences, nhiều series | Learned | Có |

Đối với hầu hết các bài toán thực tế, lag features + gradient boosting là điểm khởi đầu mạnh nhất. Nó xử lý external features một cách tự nhiên, không yêu cầu stationarity, và dễ debug.

### Forecasting Horizons and Strategies

Single-step forecasting dự đoán một time step tiếp theo. Multi-step forecasting dự đoán nhiều steps. Có ba strategies:

**Recursive (iterated):** Dự đoán một step tiếp theo, dùng prediction đó làm input cho step tiếp theo. Đơn giản nhưng errors tích lũy, mỗi prediction sử dụng prediction trước đó, vì vậy các sai số chồng chất lên nhau.

**Direct:** Train một model riêng cho mỗi horizon. Model-1 dự đoán t+1, Model-5 dự đoán t+5. Không có error accumulation, nhưng mỗi model có ít training samples hơn và chúng không chia sẻ thông tin với nhau.

**Multi-output:** Train một model duy nhất xuất ra tất cả các horizons cùng lúc. Chia sẻ thông tin giữa các horizons nhưng đòi hỏi một model hỗ trợ nhiều outputs (hoặc một custom loss function).

Đối với hầu hết các bài toán thực tế, hãy bắt đầu với recursive cho các horizons ngắn (1-5 steps) và direct cho các horizons dài hơn.

### Common Mistakes in Time Series

| Mistake | Why it happens | How to fix |
|---------|---------------|-----------|
| Random train/test split | Thói quen từ standard ML | Dùng walk-forward hoặc temporal split |
| Using future features | Feature tại thời điểm t bị đưa vào nhầm | Kiểm tra lại từng feature xem có đúng temporal alignment |
| Overfitting to seasonality | Model ghi nhớ các calendar pattern | Giữ lại một full seasonal cycle trong test set |
| Ignoring scale changes | Revenue tăng gấp đôi nhưng pattern vẫn giữ nguyên | Model percentage change thay vì absolute |
| Too many lag features | "Càng nhiều lịch sử càng tốt" | Dùng ACF để xác định các lag liên quan |
| Not differencing | "Model sẽ tự tìm ra" | Tree models xử lý được trends; linear models cần stationarity |

## Build It

Code trong `code/time_series.py` implement các building block cốt lõi from scratch.

### Lag Feature Creator

```python
def make_lag_features(series, n_lags):
    n = len(series)
    X = np.full((n, n_lags), np.nan)
    for lag in range(1, n_lags + 1):
        X[lag:, lag - 1] = series[:-lag]
    valid = ~np.isnan(X).any(axis=1)
    return X[valid], series[valid]
```

Hàm này chuyển một series 1D thành một feature matrix, trong đó mỗi hàng có `n_lags` giá trị gần nhất làm features, và giá trị hiện tại làm target.

### Walk-Forward Cross-Validation

```python
def walk_forward_split(n_samples, n_splits=5, min_train=50):
    assert min_train < n_samples, "min_train must be less than n_samples"
    step = max(1, (n_samples - min_train) // n_splits)
    for i in range(n_splits):
        train_end = min_train + i * step
        test_end = min(train_end + step, n_samples)
        if train_end >= n_samples:
            break
        yield slice(0, train_end), slice(train_end, test_end)
```

Mỗi split đảm bảo dữ liệu training luôn đến trước dữ liệu test. Training window mở rộng qua mỗi fold.

### Simple Autoregressive Model

Một AR model thuần túy chỉ là linear regression trên lag features:

```python
class SimpleAR:
    def __init__(self, n_lags=5):
        self.n_lags = n_lags
        self.weights = None
        self.bias = None

    def fit(self, series):
        X, y = make_lag_features(series, self.n_lags)
        # Solve via normal equations
        X_b = np.column_stack([np.ones(len(X)), X])
        theta = np.linalg.lstsq(X_b, y, rcond=None)[0]
        self.bias = theta[0]
        self.weights = theta[1:]
        return self
```

Về mặt khái niệm, cái này giống hệt linear regression từ Lesson 02, nhưng được áp dụng cho các phiên bản time-lagged của cùng một biến.

### Stationarity Check

Code tính rolling statistics để đánh giá stationarity một cách trực quan và định lượng:

```python
def check_stationarity(series, window=50):
    rolling_mean = np.array([
        series[max(0, i - window):i].mean()
        for i in range(1, len(series) + 1)
    ])
    rolling_std = np.array([
        series[max(0, i - window):i].std()
        for i in range(1, len(series) + 1)
    ])
    return rolling_mean, rolling_std
```

Nếu rolling mean trôi dạt hoặc rolling std thay đổi, series là non-stationary. Áp dụng differencing rồi kiểm tra lại.

Code cũng kiểm tra stationarity bằng cách so sánh nửa đầu và nửa sau của series. Nếu các means khác nhau hơn nửa standard deviation hoặc variance ratio vượt quá 2 lần, series bị đánh dấu là non-stationary.

### Autocorrelation

```python
def autocorrelation(series, max_lag=20):
    n = len(series)
    mean = series.mean()
    var = series.var()
    acf = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        cov = np.mean((series[:n-k] - mean) * (series[k:] - mean))
        acf[k] = cov / var if var > 0 else 0
    return acf
```

## Use It

Với sklearn, bạn sử dụng lag features trực tiếp với bất kỳ regressor nào:

```python
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor

X, y = make_lag_features(series, n_lags=10)

for train_idx, test_idx in walk_forward_split(len(X)):
    model = Ridge(alpha=1.0)
    model.fit(X[train_idx], y[train_idx])
    predictions = model.predict(X[test_idx])
```

Đối với ARIMA, sử dụng statsmodels:

```python
from statsmodels.tsa.arima.model import ARIMA

model = ARIMA(train_series, order=(5, 1, 2))
fitted = model.fit()
forecast = fitted.forecast(steps=30)
```

Code trong `time_series.py` minh họa cả hai cách tiếp cận và so sánh chúng bằng walk-forward validation.

### sklearn TimeSeriesSplit

sklearn cung cấp `TimeSeriesSplit`, thứ implement walk-forward validation:

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_index, test_index in tscv.split(X):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
```

Cái này tương đương với `walk_forward_split` from-scratch của chúng ta nhưng được tích hợp vào framework cross-validation của sklearn. Bạn có thể dùng nó với `cross_val_score`:

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=TimeSeriesSplit(n_splits=5))
print(f"Mean score: {scores.mean():.4f} +/- {scores.std():.4f}")
```

### Evaluation Metrics

Time series forecasting sử dụng các regression metrics, nhưng với bối cảnh time-aware:

- **MAE (Mean Absolute Error):** Trung bình của |y_true - y_pred|. Dễ diễn giải theo đơn vị gốc. "Trung bình, predictions lệch 3.2 độ."
- **RMSE (Root Mean Squared Error):** Căn bậc hai của mean squared error. Phạt nặng các lỗi lớn hơn so với MAE. Dùng khi các lỗi lớn tệ hơn nhiều lỗi nhỏ.
- **MAPE (Mean Absolute Percentage Error):** Trung bình của |error / true_value| * 100. Độc lập với scale, hữu ích khi so sánh giữa các series khác nhau. Nhưng không xác định được khi giá trị thực bằng 0.
- **Naive baseline comparison:** Luôn so sánh với các baseline đơn giản. Seasonal naive baseline dự đoán giá trị từ một chu kỳ trước (hôm qua, tuần trước). Nếu model của bạn không thể vượt qua naive, có điều gì đó sai.

### Rolling Features

Code minh họa việc thêm rolling statistics (mean, std, min, max trên các windows 7 và 14 ngày) vào lag features. Những cái này cho model thông tin về các trend và volatility gần đây mà lag features một mình không nắm bắt được.

Ví dụ, nếu rolling mean đang tăng, nó gợi ý một xu hướng đi lên. Nếu rolling std đang tăng, nó gợi ý volatility đang tăng lên. Đây là những kiểu pattern mà tree-based models có thể học được nhưng linear models thì không.

## Ship It

Bài học này tạo ra:
- `outputs/prompt-time-series-advisor.md`, một prompt để đặt khung các bài toán time series
- `code/time_series.py`, lag features, walk-forward validation, AR model, stationarity checks

### Baselines You Must Beat

Trước khi xây dựng bất kỳ model nào, hãy thiết lập các baselines:

1. **Last value (persistence).** Dự đoán rằng ngày mai sẽ giống hôm nay. Với nhiều series, cái này khó vượt qua một cách đáng ngạc nhiên.
2. **Seasonal naive.** Dự đoán rằng hôm nay sẽ giống ngày tương ứng tuần trước (hoặc năm trước). Nếu model của bạn không thể vượt qua cái này, nó chưa học được pattern hữu ích nào ngoài seasonality.
3. **Moving average.** Dự đoán average của k giá trị gần nhất. Làm mượt noise nhưng không thể nắm bắt các thay đổi đột ngột.

Nếu model ML "xịn" của bạn thua seasonal naive baseline, bạn có một bug. Phổ biến nhất là: future leakage trong features, evaluation method sai, hoặc series thực sự ngẫu nhiên và không thể dự đoán được.

### Practical Tips

1. **Bắt đầu bằng việc plot.** Trước khi modeling, hãy plot series thô. Tìm các trends, seasonality, outliers, structural breaks (những thay đổi đột ngột về hành vi). Một lần kiểm tra trực quan 30 giây thường cho bạn biết nhiều hơn một giờ automated analysis.

2. **Difference trước, model sau.** Nếu series có một trend rõ ràng, hãy difference nó trước khi tạo lag features. Tree-based models có thể xử lý được trends, nhưng linear models thì không, và differencing không bao giờ gây hại.

3. **Giữ lại ít nhất một full seasonal cycle.** Nếu bạn có weekly seasonality, test set của bạn cần ít nhất một tuần đầy đủ. Nếu là monthly, cần ít nhất một tháng đầy đủ. Nếu không bạn không thể đánh giá liệu model có nắm bắt được seasonal pattern hay không.

4. **Giám sát trong production.** Các model time series suy giảm theo thời gian khi thế giới thay đổi. Theo dõi prediction errors trên cơ sở rolling. Khi errors bắt đầu tăng, retrain model trên dữ liệu gần đây.

5. **Cẩn thận với regime changes.** Một model được train trên dữ liệu pre-pandemic sẽ không dự đoán được hành vi post-pandemic. Bao gồm các chỉ báo về các regime changes đã biết như features, hoặc dùng một sliding window quên đi dữ liệu cũ.

6. **Log-transform các series bị lệch (skewed).** Revenue, prices, và counts thường bị right-skewed. Lấy log ổn định variance và biến các pattern nhân (multiplicative) thành cộng (additive), thứ mà linear models có thể xử lý. Forecast trong log space, sau đó exponentiate để đưa về lại đơn vị gốc.

## Exercises

1. **Stationarity experiment.** Tạo một series với một linear trend. Kiểm tra stationarity bằng rolling statistics. Áp dụng first differencing. Kiểm tra lại. Cần bao nhiêu vòng differencing để xử lý một quadratic trend?

2. **Lag selection.** Tính ACF trên một series có seasonal (period=7). Các lags nào có autocorrelation cao nhất? Tạo lag features chỉ sử dụng những lags đó (không phải các lags liên tiếp). Accuracy có cải thiện so với việc dùng lags 1 đến 7 không?

3. **Walk-forward vs random split.** Train một Ridge regression trên lag features. Đánh giá với random 80/20 split và với walk-forward validation. Random split overestimate hiệu suất bao nhiêu?

4. **Feature engineering.** Thêm rolling mean (window=7), rolling std (window=7), và day-of-week features vào lag features. So sánh accuracy có và không có những phần bổ sung này bằng walk-forward validation.

5. **Multi-step forecasting.** Sửa AR model để dự đoán 5 steps tiếp theo thay vì 1. So sánh hai strategies: (a) dự đoán một step, dùng prediction đó làm input cho step tiếp theo (recursive), và (b) train các models riêng cho mỗi horizon (direct). Cái nào chính xác hơn?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Stationarity | "Các thống kê không thay đổi theo thời gian" | Một series có mean, variance, và cấu trúc autocorrelation không đổi theo thời gian |
| Differencing | "Trừ các giá trị liên tiếp" | Tính y[t] - y[t-1] để loại bỏ trends và đạt stationarity |
| Autocorrelation (ACF) | "Cách một series tương quan với chính nó" | Tương quan giữa một time series và một bản sao bị lag của chính nó, theo hàm của lag |
| Partial autocorrelation (PACF) | "Chỉ tương quan trực tiếp" | Autocorrelation tại lag k sau khi loại bỏ hiệu ứng của tất cả các lags ngắn hơn |
| Lag features | "Các giá trị quá khứ làm inputs" | Sử dụng y[t-1], y[t-2], ..., y[t-k] làm features để dự đoán y[t] |
| Walk-forward validation | "Cross-validation tôn trọng thời gian" | Đánh giá trong đó dữ liệu training luôn đến trước dữ liệu test theo thứ tự thời gian |
| ARIMA | "Model time series cổ điển" | AutoRegressive Integrated Moving Average: kết hợp các giá trị quá khứ (AR), differencing (I), và các lỗi quá khứ (MA) |
| Seasonality | "Các pattern lịch lặp lại" | Các chu kỳ đều đặn, có thể dự đoán được trong một time series gắn với các chu kỳ lịch (daily, weekly, yearly) |
| Trend | "Hướng đi dài hạn" | Một sự tăng hoặc giảm liên tục của mức series theo thời gian |
| Expanding window | "Dùng toàn bộ lịch sử" | Walk-forward validation trong đó training set mở rộng qua mỗi fold |
| Sliding window | "Lịch sử kích thước cố định" | Walk-forward validation trong đó training set là một window có độ dài cố định trượt về phía trước |

## Further Reading

- [Hyndman and Athanasopoulos, Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/), giáo trình miễn phí hay nhất về time series forecasting
- [scikit-learn Time Series Split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html), splitter walk-forward của sklearn
- [statsmodels ARIMA docs](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html), implementation ARIMA cùng các diagnostics
- [Makridakis et al., The M5 Competition (2022)](https://www.sciencedirect.com/science/article/pii/S0169207021001874), cuộc thi forecasting quy mô lớn cho thấy các phương pháp ML so với các phương pháp thống kê
