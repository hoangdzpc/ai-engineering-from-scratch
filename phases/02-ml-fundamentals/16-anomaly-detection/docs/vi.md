# Anomaly Detection

> Bình thường thì dễ định nghĩa. Bất thường là bất cứ thứ gì không khớp.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 2, Lesson 01-09
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Cài đặt các phương pháp phát hiện anomaly Z-score, IQR, và Isolation Forest từ đầu
- Phân biệt giữa point anomaly, contextual anomaly, và collective anomaly, đồng thời chọn phương pháp phát hiện phù hợp cho từng loại
- Giải thích tại sao anomaly detection được đóng khung như việc modeling dữ liệu bình thường thay vì phân loại anomaly
- So sánh unsupervised anomaly detection với supervised classification và đánh giá đánh đổi giữa độ bao phủ anomaly mới (novel anomaly) và precision

## Vấn Đề

Một thẻ tín dụng được dùng ở New York lúc 2 giờ chiều, rồi ở Tokyo lúc 2 giờ 5 phút chiều. Một cảm biến nhà máy đọc 150 độ trong khi khoảng bình thường là 80-120. Một server gửi 50.000 request mỗi giây trong khi trung bình hằng ngày chỉ là 200.

Đây là các anomaly. Việc tìm ra chúng rất quan trọng. Fraud gây thiệt hại hàng tỷ đô la. Thiết bị hỏng gây tốn kém downtime. Xâm nhập mạng gây mất dữ liệu.

Thách thức nằm ở chỗ: bạn hiếm khi có sẵn ví dụ được gán nhãn cho anomaly. Fraud chỉ chiếm 0.1% giao dịch. Thiết bị hỏng xảy ra vài lần một năm. Bạn không thể huấn luyện một classifier tiêu chuẩn vì gần như không có gì trong class "anomaly" để học. Ngay cả khi bạn có một vài nhãn, các anomaly bạn đã thấy không phải là loại duy nhất bạn sẽ gặp. Chiêu trò fraud của ngày mai trông khác với hôm nay.

Anomaly detection lật ngược bài toán. Thay vì học cái gì là bất thường, hãy học cái gì là bình thường. Bất cứ điều gì lệch khỏi bình thường đều đáng ngờ. Cách tiếp cận này hoạt động mà không cần nhãn, thích nghi với các loại anomaly mới, và scale tốt với dữ liệu khổng lồ.

## Khái Niệm

### Các Loại Anomaly

Không phải anomaly nào cũng giống nhau:

- **Point anomaly.** Một điểm dữ liệu đơn lẻ bất thường bất kể ngữ cảnh. Một chỉ số nhiệt độ 500 độ. Một giao dịch 50.000 đô la từ một tài khoản thường chỉ chi tiêu 50 đô la.
- **Contextual anomaly.** Một điểm dữ liệu bất thường khi xét trong ngữ cảnh của nó. Nhiệt độ 90 độ là bình thường vào mùa hè, nhưng bất thường vào mùa đông. Cùng một giá trị, khác ngữ cảnh.
- **Collective anomaly.** Một chuỗi điểm dữ liệu bất thường khi xét như một nhóm, mặc dù từng điểm riêng lẻ có thể bình thường. Năm lần đăng nhập thất bại là bình thường. Năm mươi lần liên tiếp là một cuộc tấn công brute-force.

Hầu hết các phương pháp phát hiện point anomaly. Contextual anomaly cần các feature về thời gian hoặc vị trí. Collective anomaly cần các phương pháp nhận biết chuỗi (sequence-aware).

```mermaid
flowchart TD
    A[Anomaly Types] --> B[Point Anomaly]
    A --> C[Contextual Anomaly]
    A --> D[Collective Anomaly]

    B --> B1["Single unusual value<br/>Temperature: 500F"]
    C --> C1["Unusual in context<br/>90F in January"]
    D --> D1["Unusual sequence<br/>50 failed logins"]

    style B fill:#fdd,stroke:#333
    style C fill:#ffd,stroke:#333
    style D fill:#fdf,stroke:#333
```

### Cách Đóng Khung Unsupervised

Trong classification tiêu chuẩn, bạn có nhãn cho cả hai class. Trong anomaly detection, bạn thường gặp một trong ba tình huống sau:

1. **Fully unsupervised.** Không có nhãn nào cả. Bạn fit detector trên toàn bộ dữ liệu và hy vọng anomaly đủ hiếm để không làm hỏng model "bình thường".
2. **Semi-supervised.** Bạn có một tập dữ liệu sạch chỉ gồm dữ liệu bình thường. Bạn fit trên tập sạch này rồi score mọi thứ còn lại. Đây là thiết lập mạnh nhất khi khả thi.
3. **Weakly supervised.** Bạn có một vài anomaly đã gán nhãn. Dùng chúng để đánh giá, không phải để huấn luyện. Huấn luyện unsupervised, sau đó đo precision/recall trên tập con đã gán nhãn.

Insight then chốt: anomaly detection về bản chất khác với classification. Bạn đang modeling phân phối của dữ liệu bình thường, không phải decision boundary giữa hai class.

### Supervised vs Unsupervised: Đánh Đổi

Nếu bạn thực sự có anomaly đã gán nhãn, bạn nên dùng chúng để huấn luyện (supervised classification) hay chỉ để đánh giá (unsupervised detection)?

**Supervised (xem như classification):**
- Bắt được chính xác các loại anomaly bạn đã thấy trước đây
- Precision cao hơn trên các loại anomaly đã biết
- Bỏ lỡ hoàn toàn các loại anomaly mới
- Cần huấn luyện lại khi xuất hiện loại anomaly mới
- Cần đủ ví dụ anomaly (thường là quá ít)

**Unsupervised (modeling bình thường, gắn cờ độ lệch):**
- Bắt được bất kỳ độ lệch nào so với bình thường, kể cả các loại mới
- Không cần anomaly được gán nhãn
- Tỷ lệ false positive cao hơn (không phải mọi thứ bất thường đều xấu)
- Bền vững hơn trước distribution shift

Trong thực tế, các hệ thống tốt nhất kết hợp cả hai: unsupervised detection để bao phủ rộng, supervised model cho các loại anomaly ưu tiên cao đã biết, và con người review cho các trường hợp mơ hồ.

### Phương Pháp Z-Score

Cách tiếp cận đơn giản nhất. Tính mean và standard deviation của mỗi feature. Gắn cờ bất kỳ điểm nào cách mean hơn k standard deviation.

```text
z_score = (x - mean) / std
anomaly if |z_score| > threshold
```

Threshold mặc định là 3.0 (99.7% dữ liệu bình thường nằm trong 3 standard deviation đối với phân phối Gaussian).

**Điểm mạnh:** Đơn giản. Nhanh. Dễ diễn giải ("giá trị này cách bình thường 4.5 standard deviation").

**Điểm yếu:** Giả định dữ liệu có phân phối chuẩn (normally distributed). Nhạy cảm với outlier trong dữ liệu huấn luyện (outlier làm lệch mean và làm phồng std, khiến chúng khó bị phát hiện hơn). Thất bại trên các phân phối đa phương thức (multimodal).

**Khi nào hoạt động tốt:** Giám sát một feature duy nhất khi dữ liệu có dạng gần giống hình chuông. Thời gian phản hồi của server, dung sai sản xuất, chỉ số cảm biến với baseline ổn định.

**Khi nào thất bại:** Dữ liệu nhiều cụm (hai địa điểm văn phòng với baseline nhiệt độ khác nhau), dữ liệu lệch (skewed) (số tiền giao dịch mà 1000 đô la là hiếm nhưng không phải anomaly), dữ liệu có outlier trong tập huấn luyện.

### Phương Pháp IQR

Bền vững hơn Z-score. Dùng khoảng tứ phân vị (interquartile range) thay vì mean và standard deviation.

```
Q1 = 25th percentile
Q3 = 75th percentile
IQR = Q3 - Q1
lower_bound = Q1 - factor * IQR
upper_bound = Q3 + factor * IQR
anomaly if x < lower_bound or x > upper_bound
```

Factor mặc định là 1.5.

**Điểm mạnh:** Bền vững trước outlier (percentile không bị ảnh hưởng bởi các giá trị cực đoan). Hoạt động trên các phân phối lệch. Không giả định tính chuẩn.

**Điểm yếu:** Chỉ đơn biến (univariate) (áp dụng riêng cho từng feature). Không thể phát hiện các anomaly chỉ bất thường khi các feature được xét cùng nhau (một điểm có thể bình thường ở từng feature riêng lẻ nhưng bất thường trong không gian kết hợp).

**Lưu ý thực tế:** Factor 1.5 trong IQR tương ứng với các "râu" (whisker) trong box plot. Các điểm nằm ngoài whisker là outlier tiềm năng. Dùng 3.0 thay vì 1.5 khiến detector thận trọng hơn (ít gắn cờ hơn, ít false positive hơn). Factor phù hợp phụ thuộc vào mức độ chấp nhận false alarm của bạn.

### Isolation Forest

Insight then chốt: anomaly thì ít và khác biệt. Trong một phép phân vùng ngẫu nhiên của dữ liệu, anomaly dễ bị cô lập (isolate) hơn, chúng cần ít lần split ngẫu nhiên hơn để tách khỏi phần còn lại.

```mermaid
flowchart TD
    A[All Data Points] --> B{Random Feature + Random Split}
    B --> C[Left Partition]
    B --> D[Right Partition]
    C --> E{Random Feature + Random Split}
    E --> F[Normal Point - deep in tree]
    E --> G[More splits needed...]
    D --> H["Anomaly - isolated quickly (short path)"]

    style H fill:#fdd,stroke:#333
    style F fill:#dfd,stroke:#333
```

**Cách hoạt động:**
1. Xây dựng nhiều tree ngẫu nhiên (một isolation forest)
2. Tại mỗi node, chọn một feature ngẫu nhiên và một giá trị split ngẫu nhiên nằm giữa min và max của feature đó
3. Tiếp tục split cho đến khi mọi điểm bị cô lập (nằm trong leaf riêng của nó)
4. Anomaly có độ dài đường đi (path length) trung bình ngắn hơn trên tất cả các tree

**Tại sao nó hoạt động:** Các điểm bình thường sống trong vùng dày đặc (dense). Cần nhiều lần split ngẫu nhiên để cô lập một điểm khỏi các điểm lân cận. Anomaly sống trong vùng thưa (sparse). Một hoặc hai lần split ngẫu nhiên là đủ để cô lập chúng.

Anomaly score dựa trên độ dài đường đi trung bình trên tất cả các tree, được chuẩn hoá theo độ dài đường đi kỳ vọng của một binary search tree ngẫu nhiên:

```
score(x) = 2^(-average_path_length(x) / c(n))
```

Trong đó `c(n)` là độ dài đường đi kỳ vọng cho n mẫu. Score gần 1 nghĩa là anomaly. Score gần 0.5 nghĩa là bình thường. Score gần 0 nghĩa là rất bình thường (nằm sâu trong các cụm dày đặc).

**Điểm mạnh:** Không giả định về phân phối. Hoạt động trong không gian nhiều chiều (high dimensions). Scale tốt (sublinear theo kích thước mẫu vì mỗi tree chỉ dùng một subsample). Xử lý được các loại feature hỗn hợp (mixed feature types).

**Điểm yếu:** Gặp khó khăn với anomaly nằm trong vùng dày đặc (hiệu ứng masking). Việc split ngẫu nhiên kém hiệu quả hơn khi có nhiều feature không liên quan.

**Hyperparameter then chốt:**
- `n_estimators`: Số lượng tree. 100 thường là đủ. Nhiều tree hơn cho score ổn định hơn nhưng tính toán chậm hơn.
- `max_samples`: Số lượng mẫu mỗi tree. 256 là giá trị mặc định trong bài báo gốc. Giá trị nhỏ hơn khiến từng tree kém chính xác hơn nhưng tăng tính đa dạng. Việc subsampling chính là điều làm cho Isolation Forest nhanh, mỗi tree chỉ thấy một phần nhỏ dữ liệu.
- `contamination`: Tỷ lệ anomaly kỳ vọng. Chỉ dùng để thiết lập threshold. Không ảnh hưởng đến bản thân các score.

### Local Outlier Factor (LOF)

LOF so sánh mật độ cục bộ (local density) xung quanh một điểm với mật độ xung quanh các điểm lân cận của nó. Một điểm nằm trong vùng thưa được bao quanh bởi các vùng dày đặc là bất thường.

**Cách hoạt động:**
1. Với mỗi điểm, tìm k điểm lân cận gần nhất (k nearest neighbors)
2. Tính local reachability density (mật độ của vùng lân cận dày đặc như thế nào)
3. So sánh mật độ của mỗi điểm với mật độ của các điểm lân cận
4. Nếu một điểm có mật độ thấp hơn nhiều so với các điểm lân cận, nó là outlier

**LOF score:**
- LOF gần 1.0 nghĩa là mật độ tương tự các điểm lân cận (bình thường)
- LOF lớn hơn 1.0 nghĩa là mật độ thấp hơn các điểm lân cận (có khả năng bất thường)
- LOF lớn hơn nhiều so với 1.0 (ví dụ 2.0+) nghĩa là mật độ thấp hơn đáng kể (khả năng cao là anomaly)

Phần "local" rất quan trọng. Xét một tập dữ liệu có hai cụm: một cụm dày đặc gồm 1000 điểm và một cụm thưa gồm 50 điểm. Một điểm ở rìa của cụm thưa không bất thường ở mức toàn cục (global), nó có 50 điểm lân cận. Nhưng nó bất thường ở mức cục bộ (local) nếu các điểm lân cận trực tiếp của nó dày đặc hơn nó. LOF nắm bắt được sắc thái này mà các phương pháp toàn cục bỏ lỡ.

**Điểm mạnh:** Phát hiện anomaly cục bộ (các điểm bất thường trong vùng lân cận của chúng, ngay cả khi không bất thường ở mức toàn cục). Hoạt động tốt trên các cụm có mật độ khác nhau.

**Điểm yếu:** Chậm trên tập dữ liệu lớn (O(n^2) cho cài đặt naive). Nhạy cảm với lựa chọn k. Không hoạt động tốt trong không gian rất nhiều chiều (curse of dimensionality ảnh hưởng đến các phép tính khoảng cách).

### So Sánh

| Method | Assumptions | Speed | Handles High Dims | Detects Local Anomalies |
|--------|------------|-------|-------------------|------------------------|
| Z-score | Normal distribution | Very fast | Yes (per feature) | No |
| IQR | None (per feature) | Very fast | Yes (per feature) | No |
| Isolation Forest | None | Fast | Yes | Partially |
| LOF | Distance is meaningful | Slow | Poorly | Yes |

### Thách Thức Đánh Giá

Đánh giá anomaly detector khó hơn đánh giá classifier:

- **Mất cân bằng class cực độ (extreme class imbalance).** Với 0.1% anomaly, dự đoán "bình thường" cho mọi thứ vẫn cho accuracy 99.9%. Accuracy vô dụng.
- **AUROC gây hiểu lầm.** Với mất cân bằng nặng, AUROC có thể trông tốt ngay cả khi model bỏ lỡ hầu hết anomaly ở các threshold thực tế.
- **Các metric tốt hơn:** Precision@k (trong top k item bị gắn cờ, bao nhiêu là anomaly thật), AUPRC (diện tích dưới đường cong precision-recall), và recall tại một tỷ lệ false positive cố định.

```mermaid
flowchart LR
    A[Raw Data] --> B[Train on Normal Data Only]
    B --> C[Score All Test Data]
    C --> D[Rank by Anomaly Score]
    D --> E[Evaluate Top-K Flagged Items]
    E --> F[Precision at K / AUPRC]

    style A fill:#f9f,stroke:#333
    style F fill:#9f9,stroke:#333
```

### Pipeline Anomaly Detection

Trong thực tế, anomaly detection theo quy trình sau:

1. **Thu thập dữ liệu baseline.** Lý tưởng là một khoảng thời gian mà bạn biết không có (hoặc rất ít) anomaly.
2. **Feature engineering.** Feature gốc cộng thêm các feature dẫn xuất (rolling statistics, feature thời gian, tỷ lệ).
3. **Huấn luyện detector.** Fit trên dữ liệu baseline. Model học được "bình thường" trông như thế nào.
4. **Score dữ liệu mới.** Mỗi quan sát mới nhận một anomaly score.
5. **Chọn threshold.** Chọn ngưỡng cắt score. Đây là quyết định kinh doanh: threshold cao hơn nghĩa là ít false alarm hơn nhưng bỏ lỡ nhiều anomaly hơn.
6. **Cảnh báo và điều tra.** Các điểm bị gắn cờ được chuyển cho con người review hoặc phản hồi tự động.
7. **Thu thập feedback.** Ghi lại xem các item bị gắn cờ có phải anomaly thật hay false alarm. Dùng dữ liệu này để đánh giá detector và tinh chỉnh threshold theo thời gian.

Pipeline không bao giờ "hoàn thành". Phân phối dữ liệu thay đổi, các loại anomaly mới xuất hiện, và threshold cần được điều chỉnh. Hãy xem anomaly detection như một hệ thống sống, không phải một model làm một lần.

## Xây Dựng

Code trong `code/anomaly_detection.py` cài đặt Z-score, IQR, và Isolation Forest từ đầu.

### Z-Score Detector

```python
def zscore_detect(X, threshold=3.0):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    z = np.abs((X - mean) / std)
    return z.max(axis=1) > threshold
```

Đơn giản và vectorized. Gắn cờ một điểm nếu bất kỳ feature nào vượt threshold.

### IQR Detector

```python
def iqr_detect(X, factor=1.5):
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    iqr = q3 - q1
    iqr[iqr == 0] = 1.0
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    outside = (X < lower) | (X > upper)
    return outside.any(axis=1)
```

### Isolation Forest Từ Đầu

Cài đặt from-scratch xây dựng các isolation tree phân vùng không gian feature một cách ngẫu nhiên:

```python
class IsolationTree:
    def __init__(self, max_depth):
        self.max_depth = max_depth

    def fit(self, X, depth=0):
        n, p = X.shape
        if depth >= self.max_depth or n <= 1:
            self.is_leaf = True
            self.size = n
            return self
        self.is_leaf = False
        self.feature = np.random.randint(p)
        x_min = X[:, self.feature].min()
        x_max = X[:, self.feature].max()
        if x_min == x_max:
            self.is_leaf = True
            self.size = n
            return self
        self.threshold = np.random.uniform(x_min, x_max)
        left_mask = X[:, self.feature] < self.threshold
        self.left = IsolationTree(self.max_depth).fit(X[left_mask], depth + 1)
        self.right = IsolationTree(self.max_depth).fit(X[~left_mask], depth + 1)
        return self
```

Độ dài đường đi để cô lập một điểm quyết định anomaly score của nó. Đường đi ngắn hơn nghĩa là bất thường hơn.

Class `IsolationForest` bọc nhiều tree lại:

```python
class IsolationForest:
    def __init__(self, n_estimators=100, max_samples=256, seed=42):
        self.n_estimators = n_estimators
        self.max_samples = max_samples

    def fit(self, X):
        sample_size = min(self.max_samples, X.shape[0])
        max_depth = int(np.ceil(np.log2(sample_size)))
        for _ in range(self.n_estimators):
            idx = rng.choice(X.shape[0], size=sample_size, replace=False)
            tree = IsolationTree(max_depth=max_depth)
            tree.fit(X[idx])
            self.trees.append(tree)

    def anomaly_score(self, X):
        avg_path = average path length across all trees
        scores = 2.0 ** (-avg_path / c(max_samples))
        return scores
```

Hệ số chuẩn hoá `c(n)` là độ dài đường đi kỳ vọng của một tìm kiếm thất bại (unsuccessful search) trong một binary search tree với n phần tử. Nó bằng `2 * H(n-1) - 2*(n-1)/n` trong đó `H` là số điều hoà (harmonic number). Việc chuẩn hoá này đảm bảo score có thể so sánh được giữa các tập dữ liệu với kích thước khác nhau.

### Các Kịch Bản Demo

Code tạo ra nhiều kịch bản kiểm thử:

1. **Cụm đơn với outlier.** Một cụm Gaussian 2D với anomaly được chèn vào ở xa tâm. Tất cả các phương pháp đều nên hoạt động tốt ở đây.
2. **Dữ liệu đa phương thức (multimodal).** Ba cụm với kích thước và mật độ khác nhau. Các điểm giữa các cụm là anomaly. Z-score gặp khó khăn vì khoảng giá trị theo từng feature quá rộng.
3. **Dữ liệu nhiều chiều (high-dimensional).** 50 feature, nhưng anomaly chỉ khác biệt ở 5 feature trong số đó. Kiểm tra xem các phương pháp có thể tìm anomaly trong một tập con feature hay không.

Mỗi demo so sánh tất cả các phương pháp bằng precision, recall, F1, và Precision@k.

## Sử Dụng

Với sklearn (dùng cài đặt thư viện, không phải from-scratch):

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
iso.fit(X_train)
predictions = iso.predict(X_test)

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True)
lof.fit(X_train)
predictions = lof.predict(X_test)
```

Lưu ý `contamination` thiết lập tỷ lệ anomaly kỳ vọng. Đặt đúng giá trị này rất quan trọng, quá thấp sẽ bỏ lỡ anomaly, quá cao sẽ tạo ra false alarm.

Code trong `anomaly_detection.py` so sánh các cài đặt from-scratch với sklearn trên cùng dữ liệu.

### Tham Số Contamination Của sklearn

Tham số `contamination` trong sklearn quyết định threshold để chuyển đổi anomaly score liên tục thành dự đoán nhị phân (binary). Nó không thay đổi các score bên dưới.

```python
iso_5 = IsolationForest(contamination=0.05)
iso_10 = IsolationForest(contamination=0.10)
```

Cả hai đều cho ra cùng anomaly score. Nhưng `iso_5` gắn cờ top 5% trong khi `iso_10` gắn cờ top 10%. Nếu bạn không biết tỷ lệ anomaly thật (thường là bạn không biết), đặt contamination thành "auto" và làm việc trực tiếp với score thô. Tự đặt threshold của riêng bạn dựa trên đánh đổi chi phí giữa false positive và false negative.

### One-Class SVM

Một anomaly detector unsupervised khác đáng để biết. One-Class SVM fit một boundary quanh dữ liệu bình thường trong một không gian feature nhiều chiều (dùng kernel trick).

```python
from sklearn.svm import OneClassSVM

oc_svm = OneClassSVM(kernel="rbf", gamma="auto", nu=0.05)
oc_svm.fit(X_train)
predictions = oc_svm.predict(X_test)
```

Tham số `nu` xấp xỉ tỷ lệ anomaly. One-Class SVM hoạt động tốt trên tập dữ liệu nhỏ đến trung bình nhưng không scale tốt với dữ liệu rất lớn (ma trận kernel tăng theo bậc hai).

### Cách Tiếp Cận Autoencoder (Xem Trước)

Autoencoder là các neural network học cách nén và tái tạo (reconstruct) dữ liệu. Huấn luyện trên dữ liệu bình thường. Tại thời điểm test, anomaly có lỗi tái tạo (reconstruction error) cao vì mạng chỉ học cách tái tạo các pattern bình thường.

Nội dung này được đề cập ở Phase 3 (Deep Learning), nhưng nguyên lý vẫn giống nhau: modeling cái gì là bình thường, gắn cờ cái gì lệch khỏi đó.

### Ensemble Anomaly Detection

Cũng giống như ensemble method cải thiện classification (Lesson 11), việc kết hợp nhiều anomaly detector cải thiện việc phát hiện. Cách tiếp cận đơn giản nhất:

1. Chạy nhiều detector (Z-score, IQR, Isolation Forest, LOF)
2. Chuẩn hoá score của mỗi detector về [0, 1]
3. Lấy trung bình các score đã chuẩn hoá
4. Gắn cờ các điểm vượt threshold trên score trung bình

Cách này giảm false positive vì các phương pháp khác nhau có các failure mode khác nhau. Một điểm bị gắn cờ bởi cả bốn phương pháp gần như chắc chắn là anomaly. Một điểm chỉ bị gắn cờ bởi một phương pháp có thể chỉ là đặc thù (quirk) của phương pháp đó.

Các ensemble tinh vi hơn gán trọng số cho mỗi detector theo độ tin cậy ước tính của nó (đo trên một validation set có anomaly đã biết, nếu có).

### Cân Nhắc Khi Đưa Vào Production

1. **Threshold drift.** Khi phân phối dữ liệu thay đổi, một threshold cố định trở nên lỗi thời. Theo dõi phân phối của anomaly score và điều chỉnh định kỳ.
2. **Alert fatigue (mệt mỏi vì cảnh báo).** Quá nhiều false alarm khiến người vận hành ngừng chú ý. Bắt đầu với threshold cao (ít cảnh báo hơn, đáng tin cậy hơn) và hạ dần khi niềm tin được xây dựng.
3. **Cách tiếp cận ensemble.** Trong production, kết hợp nhiều detector. Chỉ gắn cờ một điểm nếu nhiều phương pháp đồng thuận rằng nó bất thường. Cách này giảm false positive đáng kể.
4. **Feature engineering.** Feature thô hiếm khi đủ. Thêm rolling statistics, tỷ lệ, thời gian kể từ sự kiện gần nhất (time-since-last-event), và các feature đặc thù theo domain. Một tập feature tốt quan trọng hơn việc chọn detector nào.
5. **Vòng lặp feedback.** Khi người vận hành điều tra các item bị gắn cờ và xác nhận hoặc bác bỏ chúng, hãy đưa thông tin đó ngược trở lại hệ thống. Tích luỹ dữ liệu đã gán nhãn theo thời gian để đánh giá và cải thiện detector.

## Triển Khai

Bài học này tạo ra:
- `outputs/skill-anomaly-detector.md`, một skill quyết định để chọn detector phù hợp
- `code/anomaly_detection.py`, Z-score, IQR, và Isolation Forest từ đầu, kèm so sánh với sklearn

### Chọn Threshold

Anomaly score là liên tục. Bạn cần một threshold để đưa ra quyết định nhị phân. Đây là quyết định kinh doanh, không phải kỹ thuật.

Xét hai kịch bản:
- **Phát hiện gian lận (fraud detection).** Bỏ lỡ fraud rất tốn kém (chargeback, mất lòng tin khách hàng). False alarm tốn 5 phút của một analyst con người để điều tra. Đặt threshold thấp để bắt được nhiều fraud hơn, chấp nhận nhiều false alarm hơn.
- **Bảo trì thiết bị.** Một false alarm nghĩa là một lần shutdown không cần thiết tốn 50.000 đô la. Một lần bỏ lỡ hỏng hóc nghĩa là sửa chữa tốn 500.000 đô la. Đặt threshold để cân bằng các chi phí này.

Trong cả hai trường hợp, threshold tối ưu phụ thuộc vào tỷ lệ chi phí giữa false positive và false negative. Vẽ biểu đồ precision và recall tại các threshold khác nhau, chồng lên hàm chi phí (cost function), và chọn điểm chi phí thấp nhất.

### Scale Lên Production

Đối với anomaly detection thời gian thực trong production:

1. **Huấn luyện theo batch, score online.** Huấn luyện model định kỳ (hằng ngày, hằng tuần) trên dữ liệu bình thường gần đây. Score mỗi quan sát mới khi nó đến.
2. **Tính toán feature phải khớp.** Nếu bạn huấn luyện với rolling statistics trong 30 ngày, bạn cần 30 ngày lịch sử để tính feature cho một quan sát mới. Đệm (buffer) đủ lịch sử cần thiết.
3. **Giám sát phân phối score.** Theo dõi phân phối của anomaly score theo thời gian. Nếu score trung vị (median) dịch chuyển lên, hoặc dữ liệu đang thay đổi hoặc model đã lỗi thời.
4. **Khả năng giải thích (explainability).** Khi bạn gắn cờ một anomaly, hãy nói lý do. Z-score: "Feature X cao hơn bình thường 4.2 standard deviation." Isolation Forest: "Điểm này bị cô lập sau trung bình 3.1 lần split (điểm bình thường cần 8.5 lần)."

## Bài Tập

1. **Tinh chỉnh threshold.** Chạy Z-score detector với threshold từ 1.0 đến 5.0, bước nhảy 0.5. Vẽ biểu đồ precision và recall tại mỗi threshold. Điểm ngọt (sweet spot) nằm ở đâu đối với dữ liệu của bạn?

2. **Anomaly đa biến (multivariate).** Tạo dữ liệu 2D mà mỗi feature riêng lẻ trông bình thường, nhưng kết hợp lại thì bất thường (ví dụ: các điểm xa đường chéo của cụm chính). Chứng minh rằng Z-score theo từng feature bỏ lỡ các điểm này nhưng Isolation Forest bắt được chúng.

3. **LOF từ đầu.** Cài đặt Local Outlier Factor bằng k-nearest neighbors. So sánh với LocalOutlierFactor của sklearn trên cùng dữ liệu. Dùng k=10 và k=50, lựa chọn k ảnh hưởng thế nào đến kết quả?

4. **Anomaly detection dạng streaming.** Chỉnh sửa Z-score detector để hoạt động trong bối cảnh streaming: cập nhật mean và variance đang chạy khi có điểm mới đến (thuật toán online của Welford). So sánh với Z-score theo batch trên cùng dữ liệu.

5. **Đánh giá trên dữ liệu thực tế.** Lấy một tập dữ liệu có anomaly đã biết (ví dụ: credit card fraud từ Kaggle). Đánh giá cả bốn phương pháp bằng precision@100, precision@500, và AUPRC. Phương pháp nào hoạt động tốt nhất? Tại sao?

## Thuật Ngữ Chính

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Anomaly | "Outlier, unusual point" | Một điểm dữ liệu lệch đáng kể khỏi pattern kỳ vọng của dữ liệu bình thường |
| Point anomaly | "A single weird value" | Một quan sát riêng lẻ bất thường bất kể ngữ cảnh |
| Contextual anomaly | "Normal value, wrong context" | Một quan sát bất thường khi xét trong ngữ cảnh của nó (thời gian, vị trí, v.v.) nhưng có thể bình thường trong ngữ cảnh khác |
| Isolation Forest | "Random splits to find outliers" | Một ensemble các tree ngẫu nhiên cô lập anomaly với ít lần split hơn so với các điểm bình thường |
| Local Outlier Factor | "Compare density to neighbors" | Một phương pháp gắn cờ các điểm có mật độ cục bộ thấp hơn nhiều so với mật độ của các điểm lân cận |
| Z-score | "Standard deviations from mean" | (x - mean) / std, đo khoảng cách của một điểm so với tâm theo đơn vị standard deviation |
| IQR | "Interquartile range" | Q3 - Q1, đo độ trải rộng của 50% dữ liệu ở giữa, dùng để phát hiện outlier một cách bền vững |
| Contamination | "Expected fraction of anomalies" | Một hyperparameter cho detector biết tỷ lệ dữ liệu nó nên gắn cờ là anomaly |
| Precision@k | "Of the top k flags, how many are real" | Precision được tính chỉ trên k điểm đáng ngờ nhất, hữu ích cho anomaly detection mất cân bằng |
| AUPRC | "Area under precision-recall curve" | Một metric tổng hợp hiệu năng precision-recall trên tất cả các threshold, tốt hơn AUROC đối với dữ liệu mất cân bằng |

## Đọc Thêm

- [Liu et al., Isolation Forest (2008)](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf), bài báo Isolation Forest gốc
- [Breunig et al., LOF: Identifying Density-Based Local Outliers (2000)](https://dl.acm.org/doi/10.1145/342009.335388), bài báo LOF gốc
- [scikit-learn Outlier Detection docs](https://scikit-learn.org/stable/modules/outlier_detection.html), tổng quan tất cả các anomaly detector của sklearn
- [Chandola et al., Anomaly Detection: A Survey (2009)](https://dl.acm.org/doi/10.1145/1541880.1541882), khảo sát toàn diện về các phương pháp anomaly detection
- [Goldstein and Uchida, A Comparative Evaluation of Unsupervised Anomaly Detection Algorithms (2016)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0152173), so sánh thực nghiệm 10 phương pháp trên dữ liệu thực tế
