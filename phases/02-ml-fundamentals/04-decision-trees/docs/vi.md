# Decision Trees and Random Forests

> Một decision tree chỉ là một flowchart. Nhưng một forest gồm nhiều cây trong số đó lại là một trong những công cụ mạnh nhất của ML.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có:** Phase 1 (Lessons 09 Information Theory, 06 Probability)
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Triển khai các phép tính Gini impurity, entropy, và information gain để tìm ra split tối ưu cho decision tree
- Xây dựng một decision tree classifier từ đầu với các cơ chế pre-pruning (max depth, min samples)
- Xây dựng một random forest bằng bootstrap sampling và feature randomization, đồng thời giải thích vì sao nó giúp giảm variance
- So sánh MDI feature importance với permutation importance và xác định khi nào MDI bị thiên lệch (biased)

## Vấn đề

Bạn có dữ liệu dạng bảng (tabular data). Các hàng là samples, các cột là features, và có một cột target mà bạn muốn dự đoán. Bạn có thể ném một neural network vào bài toán này. Nhưng với dữ liệu tabular, các mô hình dựa trên cây (decision trees, random forests, gradient boosted trees) liên tục cho kết quả tốt hơn deep learning. Các cuộc thi Kaggle về structured data đều bị thống trị bởi XGBoost và LightGBM, chứ không phải transformers.

Tại sao lại như vậy? Trees xử lý được các loại feature hỗn hợp (numeric và categorical) mà không cần preprocessing. Chúng xử lý được các mối quan hệ phi tuyến mà không cần feature engineering. Chúng có tính diễn giải được (interpretable): bạn có thể nhìn vào cây và thấy chính xác vì sao một prediction được đưa ra. Và random forests, vốn lấy trung bình của nhiều cây, có khả năng chống overfitting rất tốt trên các dataset cỡ vừa.

Bài học này xây dựng decision trees từ đầu bằng recursive splitting, sau đó xây dựng một random forest trên nền tảng đó. Bạn sẽ triển khai phần toán học đằng sau các split criteria (Gini impurity, entropy, information gain) và hiểu vì sao một ensemble gồm các weak learner lại trở thành một strong learner.

## Khái niệm

### Decision tree làm gì

Một decision tree chia không gian feature (feature space) thành các vùng hình chữ nhật bằng cách đặt ra một chuỗi câu hỏi có/không.

```mermaid
graph TD
    A["Age < 30?"] -->|Yes| B["Income > 50k?"]
    A -->|No| C["Credit Score > 700?"]
    B -->|Yes| D["Approve"]
    B -->|No| E["Deny"]
    C -->|Yes| F["Approve"]
    C -->|No| G["Deny"]
```

Mỗi internal node kiểm tra một feature so với một threshold. Mỗi leaf node đưa ra một prediction. Để phân loại một data point mới, bạn bắt đầu từ root và đi theo các nhánh cho đến khi chạm tới một leaf.

Cây được xây dựng theo hướng top-down bằng cách chọn, tại mỗi node, feature và threshold nào phân tách dữ liệu tốt nhất. "Tốt nhất" được định nghĩa bởi một split criterion.

### Split criteria: đo lường impurity

Tại mỗi node, ta có một tập samples. Ta muốn split chúng sao cho các child node kết quả càng "thuần" (pure) càng tốt, nghĩa là mỗi child chủ yếu chỉ chứa một class.

**Gini impurity** đo xác suất mà một sample được chọn ngẫu nhiên sẽ bị phân loại sai nếu nó được gán nhãn theo phân phối class tại node đó.

```
Gini(S) = 1 - sum(p_k^2)

where p_k is the proportion of class k in set S.
```

Với một node thuần (chỉ toàn một class), Gini = 0. Với một split nhị phân 50/50 các class, Gini = 0.5. Càng thấp càng tốt.

```
Example: 6 cats, 4 dogs

Gini = 1 - (0.6^2 + 0.4^2) = 1 - (0.36 + 0.16) = 0.48
```

**Entropy** đo lượng thông tin (mức độ hỗn loạn) trong một node. Đã được trình bày ở Phase 1 Lesson 09.

```
Entropy(S) = -sum(p_k * log2(p_k))
```

Với một node thuần, entropy = 0. Với một split nhị phân 50/50, entropy = 1.0. Càng thấp càng tốt.

```
Example: 6 cats, 4 dogs

Entropy = -(0.6 * log2(0.6) + 0.4 * log2(0.4))
        = -(0.6 * -0.737 + 0.4 * -1.322)
        = 0.442 + 0.529
        = 0.971 bits
```

**Information gain** là mức giảm impurity (entropy hoặc Gini) sau một split.

```
IG(S, feature, threshold) = Impurity(S) - weighted_avg(Impurity(S_left), Impurity(S_right))

where the weights are the proportions of samples in each child.
```

Thuật toán greedy tại mỗi node: thử mọi feature và mọi threshold có thể. Chọn cặp (feature, threshold) tối đa hóa information gain.

### Splitting hoạt động như thế nào

Với một dataset có n features và m samples tại node hiện tại:

1. Với mỗi feature j (j = 1 đến n):
   - Sắp xếp các samples theo feature j
   - Thử mọi điểm giữa (midpoint) giữa các giá trị phân biệt liên tiếp làm threshold
   - Tính information gain cho mỗi threshold
2. Chọn feature và threshold có information gain cao nhất
3. Chia dữ liệu thành left (feature <= threshold) và right (feature > threshold)
4. Đệ quy (recurse) trên mỗi child

Cách tiếp cận greedy này không đảm bảo cho ra cây tối ưu toàn cục. Việc tìm cây tối ưu là NP-hard. Nhưng greedy splitting vẫn hoạt động tốt trong thực tế.

### Điều kiện dừng

Nếu không có điều kiện dừng, cây sẽ phát triển cho đến khi mọi leaf đều thuần (mỗi leaf chỉ một sample). Điều này khiến mô hình học thuộc lòng (memorize) hoàn toàn training data và generalize rất tệ.

**Pre-pruning** dừng cây trước khi nó phát triển hoàn chỉnh:
- Maximum depth: dừng split khi cây đạt tới một độ sâu đã đặt trước
- Minimum samples per leaf: dừng nếu một node có ít hơn k samples
- Minimum information gain: dừng nếu split tốt nhất cải thiện impurity ít hơn một ngưỡng
- Maximum leaf nodes: giới hạn tổng số leaves

**Post-pruning** phát triển cây đầy đủ, rồi cắt tỉa lại:
- Cost-complexity pruning (dùng bởi scikit-learn): thêm một penalty tỷ lệ với số lượng leaves. Tăng penalty để có cây nhỏ hơn
- Reduced error pruning: loại bỏ một subtree nếu validation error không tăng

Pre-pruning đơn giản và nhanh hơn. Post-pruning thường cho ra cây tốt hơn vì nó không dừng sớm các split có thể dẫn tới những split hữu ích tiếp theo.

### Decision trees cho regression

Với regression, prediction ở leaf là giá trị trung bình (mean) của các target values trong leaf đó. Split criterion cũng thay đổi:

**Variance reduction** thay thế information gain:

```
VR(S, feature, threshold) = Var(S) - weighted_avg(Var(S_left), Var(S_right))
```

Chọn split làm giảm variance nhiều nhất. Cây chia không gian input thành các vùng, và dự đoán một giá trị hằng số (mean) trong mỗi vùng.

### Random forests: sức mạnh của ensembles

Một decision tree đơn lẻ có variance cao. Những thay đổi nhỏ trong dữ liệu có thể tạo ra những cây hoàn toàn khác nhau. Random forests khắc phục điều này bằng cách lấy trung bình nhiều cây.

```mermaid
graph TD
    D["Training Data"] --> B1["Bootstrap Sample 1"]
    D --> B2["Bootstrap Sample 2"]
    D --> B3["Bootstrap Sample 3"]
    D --> BN["Bootstrap Sample N"]
    B1 --> T1["Tree 1<br>(random feature subset)"]
    B2 --> T2["Tree 2<br>(random feature subset)"]
    B3 --> T3["Tree 3<br>(random feature subset)"]
    BN --> TN["Tree N<br>(random feature subset)"]
    T1 --> V["Aggregate Predictions<br>(majority vote or average)"]
    T2 --> V
    T3 --> V
    TN --> V
```

Hai nguồn ngẫu nhiên khiến các cây trở nên đa dạng:

**Bagging (bootstrap aggregating):** Mỗi cây được train trên một bootstrap sample, tức một sample ngẫu nhiên được lấy có hoàn lại (with replacement) từ training data. Khoảng 63% samples gốc xuất hiện trong mỗi bootstrap (phần còn lại là các out-of-bag samples có thể dùng để validation).

**Feature randomization:** Tại mỗi split, chỉ một tập con feature ngẫu nhiên được xem xét. Với classification, mặc định là sqrt(n_features). Với regression, là n_features/3. Điều này ngăn tất cả các cây split trên cùng một feature chiếm ưu thế.

Insight cốt lõi: lấy trung bình nhiều cây decorrelated (ít tương quan với nhau) giúp giảm variance mà không làm tăng bias. Mỗi cây riêng lẻ có thể chỉ tầm trung (mediocre). Nhưng ensemble thì mạnh.

### Feature importance

Random forests tự nhiên cung cấp các điểm số feature importance. Phương pháp phổ biến nhất:

**Mean Decrease in Impurity (MDI):** Với mỗi feature, cộng tổng mức giảm impurity trên tất cả các cây và tất cả các node nơi feature đó được sử dụng. Các feature tạo ra mức giảm impurity lớn hơn ở những split sớm hơn thì quan trọng hơn.

```
importance(feature_j) = sum over all nodes where feature_j is used:
    (n_samples_at_node / n_total_samples) * impurity_decrease
```

Cách này nhanh (được tính trong lúc training) nhưng bị thiên lệch (biased) về phía các feature có cardinality cao và các feature có nhiều điểm split khả dĩ.

**Permutation importance** là phương án thay thế: xáo trộn (shuffle) giá trị của một feature và đo xem accuracy của model giảm bao nhiêu. Đáng tin cậy hơn nhưng chậm hơn.

### Khi nào trees vượt trội hơn neural networks

Trees và forests thống trị neural networks trên dữ liệu tabular. Có vài lý do:

| Factor | Trees | Neural networks |
|--------|-------|----------------|
| Mixed types (numeric + categorical) | Hỗ trợ sẵn (native) | Cần encoding |
| Small datasets (< 10k rows) | Hoạt động tốt | Bị overfit |
| Feature interactions | Được phát hiện qua splitting | Cần thiết kế architecture |
| Interpretability | Minh bạch hoàn toàn | Black box |
| Training time | Vài phút | Vài giờ |
| Hyperparameter sensitivity | Thấp | Cao |

Neural networks thắng thế khi dữ liệu có cấu trúc không gian hoặc tuần tự (images, text, audio). Với các bảng dữ liệu phẳng gồm các feature, trees là lựa chọn mặc định.

```figure
decision-tree-depth
```

## Build It

### Bước 1: Gini impurity và entropy

Xây dựng cả hai split criteria từ đầu và kiểm chứng xem chúng có đồng thuận về split nào là tốt hay không.

```python
import math

def gini_impurity(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return 1.0 - sum((c / n) ** 2 for c in counts.values())

def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return -sum(
        (c / n) * math.log2(c / n) for c in counts.values() if c > 0
    )
```

### Bước 2: Tìm split tốt nhất

Thử mọi feature và mọi threshold. Trả về cái có information gain cao nhất.

```python
def information_gain(parent_labels, left_labels, right_labels, criterion="gini"):
    measure = gini_impurity if criterion == "gini" else entropy
    n = len(parent_labels)
    n_left = len(left_labels)
    n_right = len(right_labels)
    if n_left == 0 or n_right == 0:
        return 0.0
    parent_impurity = measure(parent_labels)
    child_impurity = (
        (n_left / n) * measure(left_labels) +
        (n_right / n) * measure(right_labels)
    )
    return parent_impurity - child_impurity
```

### Bước 3: Xây dựng class DecisionTree

Recursive splitting, prediction, và theo dõi feature importance.

```python
class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, criterion="gini",
                 max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.max_features = max_features
        self.tree = None
        self.feature_importances_ = None

    def fit(self, X, y):
        self.n_features = len(X[0])
        self.feature_importances_ = [0.0] * self.n_features
        self.n_samples = len(X)
        self.tree = self._build(X, y, depth=0)
        total = sum(self.feature_importances_)
        if total > 0:
            self.feature_importances_ = [
                fi / total for fi in self.feature_importances_
            ]

    def predict(self, X):
        return [self._predict_one(x, self.tree) for x in X]
```

### Bước 4: Xây dựng class RandomForest

Bootstrap sampling, feature randomization, và majority voting.

```python
class RandomForest:
    def __init__(self, n_trees=100, max_depth=None,
                 min_samples_split=2, max_features="sqrt",
                 criterion="gini"):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.criterion = criterion
        self.trees = []

    def fit(self, X, y):
        n = len(X)
        for _ in range(self.n_trees):
            indices = [random.randint(0, n - 1) for _ in range(n)]
            X_boot = [X[i] for i in indices]
            y_boot = [y[i] for i in indices]
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                criterion=self.criterion,
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def predict(self, X):
        all_preds = [tree.predict(X) for tree in self.trees]
        predictions = []
        for i in range(len(X)):
            votes = {}
            for preds in all_preds:
                v = preds[i]
                votes[v] = votes.get(v, 0) + 1
            predictions.append(max(votes, key=votes.get))
        return predictions
```

Xem `code/trees.py` để biết bản triển khai đầy đủ với tất cả các helper methods.

## Use It

Với scikit-learn, việc train một random forest chỉ mất ba dòng:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print(f"Accuracy: {rf.score(X_test, y_test):.4f}")
print(f"Feature importances: {rf.feature_importances_}")
```

Trong thực tế, gradient boosted trees (XGBoost, LightGBM, CatBoost) thường mạnh hơn random forests vì chúng xây dựng các cây tuần tự, mỗi cây sửa lỗi của những cây trước đó. Nhưng random forests khó bị cấu hình sai hơn và gần như không cần tinh chỉnh hyperparameter.

## Ship It

Bài học này tạo ra `outputs/prompt-tree-interpreter.md`, một prompt diễn giải các split của decision tree cho các bên liên quan trong doanh nghiệp (business stakeholders). Đưa vào đó cấu trúc của một cây đã train (depth, features, split thresholds, accuracy) và nó sẽ dịch mô hình sang các quy tắc bằng ngôn ngữ đời thường, xếp hạng feature importance, gắn cờ overfitting hoặc leakage, và đề xuất các bước tiếp theo. Dùng nó bất cứ khi nào bạn cần giải thích một mô hình dựa trên tree cho ai đó không đọc code.

## Bài tập

1. Train một decision tree đơn lẻ trên một dataset 2D với 3 class. Tự tay lần theo các split và vẽ các đường ranh giới quyết định (decision boundary) hình chữ nhật. So sánh các ranh giới ở max_depth=2 so với max_depth=10.

2. Triển khai variance reduction splitting cho regression trees. Tạo y = sin(x) + noise cho 200 điểm và fit regression tree của bạn. Vẽ đồ thị các prediction dạng piecewise-constant của cây so với đường cong thật.

3. Xây dựng một random forest với 1, 5, 10, 50, và 200 cây. Vẽ đồ thị training accuracy và test accuracy theo số lượng cây. Quan sát rằng test accuracy đạt ngưỡng bão hòa (plateau) nhưng không giảm (forests kháng lại overfitting).

4. So sánh Gini impurity với entropy làm split criteria trên 5 dataset khác nhau. Đo accuracy và độ sâu cây. Trong hầu hết các trường hợp, chúng cho kết quả gần như giống hệt nhau. Giải thích vì sao.

5. Triển khai permutation importance. So sánh nó với MDI importance trên một dataset trong đó một feature là random noise nhưng có cardinality cao. MDI sẽ xếp hạng feature noise đó cao. Permutation importance thì không.

## Thuật ngữ chính

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Decision tree | "Một flowchart để dự đoán" | Một mô hình chia không gian feature thành các vùng hình chữ nhật bằng cách học một chuỗi split if/else |
| Gini impurity | "Node bị trộn lẫn đến mức nào" | Xác suất phân loại sai một sample ngẫu nhiên tại một node. 0 = thuần, 0.5 = impurity tối đa cho trường hợp nhị phân |
| Entropy | "Mức độ hỗn loạn trong một node" | Lượng thông tin tại một node. 0 = thuần, 1.0 = độ bất định tối đa cho trường hợp nhị phân. Xuất phát từ information theory |
| Information gain | "Một split tốt đến mức nào" | Mức giảm impurity sau một split. Là tiêu chí greedy để chọn split |
| Pre-pruning | "Dừng cây sớm" | Dừng quá trình phát triển cây sớm bằng cách đặt max depth, min samples, hoặc ngưỡng min gain |
| Post-pruning | "Cắt tỉa cây sau" | Phát triển cây đầy đủ, rồi loại bỏ các subtree không cải thiện validation performance |
| Bagging | "Train trên các tập con ngẫu nhiên" | Bootstrap aggregating. Train mỗi model trên một sample ngẫu nhiên khác nhau, lấy có hoàn lại |
| Random forest | "Một đống cây" | Ensemble các decision tree, mỗi cây được train trên một bootstrap sample với các tập con feature ngẫu nhiên tại mỗi split |
| Feature importance (MDI) | "Feature nào quan trọng" | Tổng mức giảm impurity mà mỗi feature đóng góp, cộng dồn trên tất cả các cây và node |
| Permutation importance | "Xáo trộn rồi kiểm tra" | Mức giảm accuracy khi giá trị của một feature bị xáo trộn ngẫu nhiên. Đáng tin cậy hơn MDI với các feature nhiễu |
| Variance reduction | "Phiên bản regression của info gain" | Phiên bản tương tự information gain dành cho regression tree. Chọn split làm giảm variance của target nhiều nhất |
| Bootstrap sample | "Sample ngẫu nhiên có lặp lại" | Một sample ngẫu nhiên được lấy có hoàn lại từ dataset gốc. Cùng kích thước, nhưng có các giá trị trùng lặp |

## Đọc thêm

- [Breiman: Random Forests (2001)](https://link.springer.com/article/10.1023/A:1010933404324) - bài báo gốc về random forest
- [Grinsztajn et al.: Why do tree-based models still outperform deep learning on tabular data? (2022)](https://arxiv.org/abs/2207.08815) - so sánh chặt chẽ giữa trees và neural networks trên các bài toán tabular
- [scikit-learn Decision Trees documentation](https://scikit-learn.org/stable/modules/tree.html) - hướng dẫn thực hành với các công cụ visualization
- [XGBoost: A Scalable Tree Boosting System (Chen & Guestrin, 2016)](https://arxiv.org/abs/1603.02754) - bài báo về gradient boosting đang thống trị Kaggle
