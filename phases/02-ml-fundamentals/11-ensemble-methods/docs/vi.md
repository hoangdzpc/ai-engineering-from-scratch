# Ensemble Methods

> Một nhóm weak learner, khi được kết hợp đúng cách, sẽ trở thành một strong learner. Đây không phải là ẩn dụ. Đây là một định lý.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 2, Lesson 10 (Bias-Variance Tradeoff)
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Cài đặt AdaBoost và gradient boosting từ đầu, giải thích cách boosting giảm bias một cách tuần tự
- Xây dựng một bagging ensemble và minh chứng cách việc average các model không tương quan (decorrelated) giúp giảm variance mà không làm tăng bias
- So sánh bagging, boosting, và stacking dựa trên thành phần lỗi mà mỗi phương pháp nhắm tới
- Đánh giá ensemble diversity và giải thích tại sao độ chính xác của majority voting cải thiện khi có nhiều weak learner độc lập hơn

## Vấn Đề

Một decision tree đơn lẻ huấn luyện nhanh và dễ diễn giải, nhưng lại bị overfit. Một linear model đơn lẻ thì underfit trên các decision boundary phức tạp. Bạn có thể dành hàng ngày trời để thiết kế kiến trúc model hoàn hảo. Hoặc bạn có thể kết hợp một loạt model không hoàn hảo lại và có được thứ tốt hơn từng model riêng lẻ.

Ensemble methods làm chính xác điều đó. Đây là kỹ thuật đáng tin cậy nhất để chiến thắng các cuộc thi Kaggle trên dữ liệu dạng bảng (tabular data), chúng vận hành phần lớn các hệ thống ML trong production, và chúng minh hoạ rõ ràng bias-variance tradeoff trong thực tế. Bagging giảm variance. Boosting giảm bias. Stacking học xem nên tin tưởng model nào cho từng loại input.

## Khái Niệm

### Tại Sao Ensemble Hoạt Động

Giả sử bạn có N classifier độc lập, mỗi cái có độ chính xác p > 0.5. Majority vote có độ chính xác:

```
P(majority correct) = sum over k > N/2 of C(N,k) * p^k * (1-p)^(N-k)
```

Với 21 classifier, mỗi cái có độ chính xác 60%, độ chính xác của majority vote là khoảng 74%. Với 101 classifier, con số này tăng lên 84%. Các lỗi triệt tiêu lẫn nhau khi các model mắc những sai lầm khác nhau.

Yêu cầu then chốt là **diversity** (tính đa dạng). Nếu tất cả model đều mắc cùng một loại lỗi, việc kết hợp chúng chẳng giúp ích gì. Ensemble hoạt động vì chúng tạo ra các model đa dạng thông qua:

- Các tập con dữ liệu huấn luyện khác nhau (bagging)
- Các tập con feature khác nhau (random forests)
- Sửa lỗi tuần tự (boosting)
- Các họ model khác nhau (stacking)

### Bagging (Bootstrap Aggregating)

Bagging tạo ra tính đa dạng bằng cách huấn luyện mỗi model trên một bootstrap sample khác nhau của dữ liệu huấn luyện.

```mermaid
flowchart TD
    D[Training Data] --> B1[Bootstrap Sample 1]
    D --> B2[Bootstrap Sample 2]
    D --> B3[Bootstrap Sample 3]
    D --> BN[Bootstrap Sample N]

    B1 --> M1[Model 1]
    B2 --> M2[Model 2]
    B3 --> M3[Model 3]
    BN --> MN[Model N]

    M1 --> V[Average or Majority Vote]
    M2 --> V
    M3 --> V
    MN --> V

    V --> P[Final Prediction]
```

Một bootstrap sample được lấy có hoàn lại (with replacement) từ dữ liệu gốc, với cùng kích thước như dữ liệu gốc. Khoảng 63.2% các mẫu duy nhất xuất hiện trong mỗi bootstrap. 36.8% còn lại (các mẫu out-of-bag) cung cấp một tập validation miễn phí.

Bagging giảm variance mà không làm tăng bias đáng kể. Mỗi tree riêng lẻ overfit trên bootstrap sample của nó, nhưng sự overfit này khác nhau ở mỗi tree, nên việc average sẽ triệt tiêu nhiễu.

**Random Forests** là bagging với một biến thể bổ sung: tại mỗi lần split, chỉ một tập con feature ngẫu nhiên được xem xét. Điều này ép buộc thêm tính đa dạng giữa các tree. Số lượng feature ứng viên điển hình là `sqrt(n_features)` cho classification và `n_features / 3` cho regression.

### Boosting (Sửa Lỗi Tuần Tự)

Boosting huấn luyện các model một cách tuần tự. Mỗi model mới tập trung vào các mẫu mà các model trước đó dự đoán sai.

```mermaid
flowchart LR
    D[Data with weights] --> M1[Model 1]
    M1 --> E1[Find errors]
    E1 --> W1[Increase weights on errors]
    W1 --> M2[Model 2]
    M2 --> E2[Find errors]
    E2 --> W2[Increase weights on errors]
    W2 --> M3[Model 3]
    M3 --> F[Weighted sum of all models]
```

Boosting giảm bias. Mỗi model mới sửa các lỗi có tính hệ thống (systematic errors) của cả ensemble tính đến thời điểm đó. Dự đoán cuối cùng là tổng có trọng số (weighted sum) của tất cả model, trong đó các model tốt hơn nhận trọng số cao hơn.

Đánh đổi ở đây là: boosting có thể bị overfit nếu bạn chạy quá nhiều vòng lặp, vì nó liên tục fit vào các mẫu khó hơn, một số trong đó có thể chỉ là nhiễu.

### AdaBoost

AdaBoost (Adaptive Boosting) là thuật toán boosting thực tế đầu tiên. Nó hoạt động với bất kỳ base learner nào, thường là decision stump (tree có độ sâu 1).

Thuật toán:

```
1. Initialize sample weights: w_i = 1/N for all i

2. For t = 1 to T:
   a. Train weak learner h_t on weighted data
   b. Compute weighted error:
      err_t = sum(w_i * I(h_t(x_i) != y_i)) / sum(w_i)
   c. Compute model weight:
      alpha_t = 0.5 * ln((1 - err_t) / err_t)
   d. Update sample weights:
      w_i = w_i * exp(-alpha_t * y_i * h_t(x_i))
   e. Normalize weights to sum to 1

3. Final prediction: H(x) = sign(sum(alpha_t * h_t(x)))
```

Các model có error thấp hơn nhận alpha cao hơn. Các mẫu bị phân loại sai (misclassified) nhận trọng số cao hơn để model tiếp theo tập trung vào chúng.

### Gradient Boosting

Gradient boosting tổng quát hoá boosting cho các loss function bất kỳ. Thay vì reweighting các mẫu, nó fit mỗi model mới vào phần residual (âm của gradient của loss) của ensemble hiện tại.

```
1. Initialize: F_0(x) = argmin_c sum(L(y_i, c))

2. For t = 1 to T:
   a. Compute pseudo-residuals:
      r_i = -dL(y_i, F_{t-1}(x_i)) / dF_{t-1}(x_i)
   b. Fit a tree h_t to the residuals r_i
   c. Find optimal step size:
      gamma_t = argmin_gamma sum(L(y_i, F_{t-1}(x_i) + gamma * h_t(x_i)))
   d. Update:
      F_t(x) = F_{t-1}(x) + learning_rate * gamma_t * h_t(x)

3. Final prediction: F_T(x)
```

Với squared error loss, các pseudo-residual chính là các residual thực tế: `r_i = y_i - F_{t-1}(x_i)`. Mỗi tree thực sự fit vào lỗi của ensemble trước đó.

Learning rate (shrinkage) kiểm soát mức độ đóng góp của mỗi tree. Learning rate nhỏ hơn cần nhiều tree hơn nhưng generalize tốt hơn. Giá trị điển hình: 0.01 đến 0.3.

### XGBoost: Tại Sao Nó Thống Trị Tabular Data

XGBoost (eXtreme Gradient Boosting) là gradient boosting với các tối ưu hoá kỹ thuật giúp nó nhanh, chính xác, và chống overfitting tốt:

- **Regularized objective:** Các penalty L1 và L2 trên leaf weight ngăn từng tree riêng lẻ trở nên quá tự tin
- **Second-order approximation:** Dùng cả đạo hàm bậc một lẫn bậc hai của loss, cho ra quyết định split tốt hơn
- **Sparsity-aware splits:** Xử lý missing value một cách tự nhiên bằng cách học hướng đi tốt nhất cho dữ liệu thiếu tại mỗi lần split
- **Column subsampling:** Giống random forests, lấy mẫu feature tại mỗi lần split để tăng tính đa dạng
- **Weighted quantile sketch:** Tìm các điểm split một cách hiệu quả cho các feature liên tục trên dữ liệu phân tán
- **Cache-aware block structure:** Bố cục bộ nhớ được tối ưu cho các CPU cache line

Với dữ liệu dạng bảng, XGBoost (và người kế nhiệm LightGBM) luôn vượt trội hơn neural network. Điều này sẽ không thay đổi trong tương lai gần. Nếu dữ liệu của bạn nằm gọn trong một bảng gồm hàng và cột, hãy bắt đầu với gradient boosting.

### Stacking (Meta-Learning)

Stacking dùng các dự đoán của nhiều base model làm feature cho một meta-learner.

```mermaid
flowchart TD
    D[Training Data] --> M1[Model 1: Random Forest]
    D --> M2[Model 2: SVM]
    D --> M3[Model 3: Logistic Regression]

    M1 --> P1[Predictions 1]
    M2 --> P2[Predictions 2]
    M3 --> P3[Predictions 3]

    P1 --> META[Meta-Learner]
    P2 --> META
    P3 --> META

    META --> F[Final Prediction]
```

Meta-learner học xem nên tin tưởng base model nào cho loại input nào. Nếu random forest tốt hơn ở một số vùng nhất định và SVM tốt hơn ở các vùng khác, meta-learner sẽ học cách định tuyến (route) tương ứng.

Để tránh data leakage, các dự đoán của base model phải được tạo ra thông qua cross-validation trên tập huấn luyện. Bạn không bao giờ được huấn luyện base model và tạo meta-feature trên cùng một dữ liệu.

### Voting

Ensemble đơn giản nhất. Chỉ đơn thuần kết hợp các dự đoán trực tiếp.

- **Hard voting:** Bỏ phiếu theo đa số (majority vote) trên các class label.
- **Soft voting:** Average các xác suất dự đoán, chọn class có xác suất trung bình cao nhất. Thường tốt hơn vì nó sử dụng thông tin về độ tự tin (confidence).

## Xây Dựng

### Bước 1: Decision Stump (Base Learner)

Code trong `code/ensembles.py` cài đặt mọi thứ từ đầu. Chúng ta bắt đầu với một decision stump: một tree chỉ có một lần split.

```python
class DecisionStump:
    def __init__(self):
        self.feature_idx = None
        self.threshold = None
        self.polarity = 1
        self.alpha = None

    def fit(self, X, y, weights):
        n_samples, n_features = X.shape
        best_error = float("inf")

        for f in range(n_features):
            thresholds = np.unique(X[:, f])
            for thresh in thresholds:
                for polarity in [1, -1]:
                    pred = np.ones(n_samples)
                    pred[polarity * X[:, f] < polarity * thresh] = -1
                    error = np.sum(weights[pred != y])
                    if error < best_error:
                        best_error = error
                        self.feature_idx = f
                        self.threshold = thresh
                        self.polarity = polarity

    def predict(self, X):
        n = X.shape[0]
        pred = np.ones(n)
        idx = self.polarity * X[:, self.feature_idx] < self.polarity * self.threshold
        pred[idx] = -1
        return pred
```

### Bước 2: AdaBoost Từ Đầu

```python
class AdaBoostScratch:
    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.stumps = []
        self.alphas = []

    def fit(self, X, y):
        n = X.shape[0]
        weights = np.full(n, 1 / n)

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            stump.fit(X, y, weights)
            pred = stump.predict(X)

            err = np.sum(weights[pred != y])
            err = np.clip(err, 1e-10, 1 - 1e-10)

            alpha = 0.5 * np.log((1 - err) / err)
            weights *= np.exp(-alpha * y * pred)
            weights /= weights.sum()

            stump.alpha = alpha
            self.stumps.append(stump)
            self.alphas.append(alpha)

    def predict(self, X):
        total = sum(a * s.predict(X) for a, s in zip(self.alphas, self.stumps))
        return np.sign(total)
```

### Bước 3: Gradient Boosting Từ Đầu

```python
class GradientBoostingScratch:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.lr = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.initial_pred = None

    def fit(self, X, y):
        self.initial_pred = np.mean(y)
        current_pred = np.full(len(y), self.initial_pred)

        for _ in range(self.n_estimators):
            residuals = y - current_pred
            tree = SimpleRegressionTree(max_depth=self.max_depth)
            tree.fit(X, residuals)
            update = tree.predict(X)
            current_pred += self.lr * update
            self.trees.append(tree)

    def predict(self, X):
        pred = np.full(X.shape[0], self.initial_pred)
        for tree in self.trees:
            pred += self.lr * tree.predict(X)
        return pred
```

### Bước 4: So Sánh Với sklearn

Code kiểm chứng rằng các cài đặt from-scratch của chúng ta cho ra độ chính xác tương tự như `AdaBoostClassifier` và `GradientBoostingClassifier` của sklearn, đồng thời so sánh tất cả các phương pháp song song với nhau.

## Sử Dụng

### Khi Nào Dùng Phương Pháp Nào

| Method | Reduces | Best for | Watch out for |
|--------|---------|----------|---------------|
| Bagging / Random Forest | Variance | Noisy data, many features | Does not help with bias |
| AdaBoost | Bias | Clean data, simple base learners | Sensitive to outliers and noise |
| Gradient Boosting | Bias | Tabular data, competitions | Slow to train, easy to overfit without tuning |
| XGBoost / LightGBM | Both | Production tabular ML | Many hyperparameters |
| Stacking | Both | Getting last 1-2% accuracy | Complex, risk of overfitting meta-learner |
| Voting | Variance | Quick combination of diverse models | Only helps if models are diverse |

### Production Stack Cho Tabular Data

Với hầu hết các bài toán dự đoán trên tabular data, đây là thứ tự nên thử:

1. **LightGBM hoặc XGBoost** với tham số mặc định
2. Tune n_estimators, learning_rate, max_depth, min_child_weight
3. Nếu bạn cần thêm 0.5% cuối cùng, hãy xây dựng một stacking ensemble với 3-5 model đa dạng
4. Dùng cross-validation xuyên suốt quá trình

Neural network trên tabular data hầu như luôn kém hơn gradient boosting, bất chấp các nỗ lực nghiên cứu liên tục. TabNet, NODE, và các kiến trúc tương tự đôi khi ngang bằng nhưng hiếm khi vượt qua một XGBoost đã được tune kỹ.

## Triển Khai

Bài học này tạo ra `outputs/prompt-ensemble-selector.md` , một prompt giúp bạn chọn phương pháp ensemble phù hợp cho một tập dữ liệu nhất định. Mô tả dữ liệu của bạn (kích thước, loại feature, mức độ nhiễu, độ cân bằng class) và bài toán bạn đang giải quyết. Prompt này đi qua một checklist quyết định, đề xuất một phương pháp, gợi ý các hyperparameter khởi điểm, và cảnh báo về các lỗi thường gặp cho phương pháp đó. Nó cũng tạo ra `outputs/skill-ensemble-builder.md` với hướng dẫn lựa chọn đầy đủ.

## Bài Tập

1. Chỉnh sửa cài đặt AdaBoost để theo dõi độ chính xác huấn luyện sau mỗi vòng lặp. Vẽ biểu đồ độ chính xác theo số lượng estimator. Khi nào nó hội tụ?

2. Cài đặt một random forest từ đầu bằng cách thêm random feature subsampling vào regression tree. Huấn luyện 100 tree với `max_features=sqrt(n_features)` và average các dự đoán. So sánh mức giảm variance so với một tree đơn lẻ.

3. Trong cài đặt gradient boosting, thêm early stopping: theo dõi validation loss sau mỗi vòng lặp và dừng lại khi nó không cải thiện trong 10 vòng liên tiếp. Thực tế nó cần bao nhiêu tree?

4. Xây dựng một stacking ensemble với ba base model (logistic regression, decision tree, k-nearest neighbors) và một meta-learner logistic regression. Dùng 5-fold cross-validation để tạo meta-feature. So sánh với từng base model riêng lẻ.

5. Chạy XGBoost trên cùng một tập dữ liệu với tham số mặc định. So sánh độ chính xác của nó với gradient boosting from-scratch của bạn. Đo thời gian cho cả hai. Sự chênh lệch về tốc độ lớn đến mức nào?

## Thuật Ngữ Chính

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Bagging | "Train on random subsets" | Bootstrap aggregating: huấn luyện các model trên bootstrap sample, average các dự đoán để giảm variance |
| Boosting | "Focus on hard examples" | Huấn luyện các model một cách tuần tự, mỗi model sửa lỗi của cả ensemble tính đến thời điểm đó, để giảm bias |
| AdaBoost | "Reweight the data" | Boosting thông qua việc cập nhật trọng số mẫu; các điểm bị phân loại sai nhận trọng số cao hơn cho learner tiếp theo |
| Gradient boosting | "Fit the residuals" | Boosting thông qua việc fit mỗi model mới vào âm của gradient của loss function |
| XGBoost | "The Kaggle weapon" | Gradient boosting với regularization, tối ưu bậc hai, và các mẹo tối ưu tốc độ ở tầng hệ thống |
| Stacking | "Models on top of models" | Dùng các dự đoán của base model làm feature đầu vào cho một meta-learner |
| Random forest | "Many randomized trees" | Bagging với decision tree, thêm random feature subsampling tại mỗi lần split để tăng tính đa dạng |
| Ensemble diversity | "Make different mistakes" | Các model phải không tương quan (uncorrelated) trong các lỗi của chúng thì ensemble mới cải thiện hơn từng model riêng lẻ |
| Out-of-bag error | "Free validation" | Các mẫu không nằm trong một lần lấy bootstrap (~36.8%) đóng vai trò như một tập validation mà không cần một holdout riêng |

## Đọc Thêm

- [Schapire & Freund: Boosting: Foundations and Algorithms](https://mitpress.mit.edu/9780262526036/) , cuốn sách của những người tạo ra AdaBoost
- [Friedman: Greedy Function Approximation: A Gradient Boosting Machine (2001)](https://statweb.stanford.edu/~jhf/ftp/trebst.pdf) , bài báo gốc về gradient boosting
- [Chen & Guestrin: XGBoost (2016)](https://arxiv.org/abs/1603.02754) , bài báo về XGBoost
- [Wolpert: Stacked Generalization (1992)](https://www.sciencedirect.com/science/article/abs/pii/S0893608005800231) , bài báo gốc về stacking
- [scikit-learn Ensemble Methods](https://scikit-learn.org/stable/modules/ensemble.html) , tài liệu tham khảo thực tế
