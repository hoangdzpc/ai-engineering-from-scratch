# What Is Machine Learning

> Machine learning là dạy máy tính tìm ra pattern trong dữ liệu, thay vì tự tay viết luật.

**Loại:** Learn
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 1 (Math Foundations)
**Thời gian:** ~45 phút

## Mục tiêu học tập

- Giải thích sự khác biệt giữa supervised, unsupervised, và reinforcement learning, và xác định loại nào phù hợp với một bài toán cụ thể
- Cài đặt một nearest centroid classifier từ đầu và đánh giá nó so với một baseline ngẫu nhiên
- Phân biệt giữa bài toán classification và regression, và chọn loss function phù hợp cho từng loại
- Đánh giá xem một bài toán kinh doanh cụ thể có phù hợp để giải bằng ML hay nên giải bằng luật xác định (deterministic rules)

## Vấn đề

Bạn muốn xây một spam filter. Cách truyền thống: ngồi viết hàng trăm luật. "Nếu email chứa từ 'FREE MONEY', đánh dấu là spam. Nếu có hơn 3 dấu chấm than, đánh dấu là spam." Bạn mất hàng tuần để viết luật. Rồi những kẻ gửi spam đổi cách viết. Luật của bạn không còn hoạt động. Bạn viết thêm luật. Vòng lặp này không bao giờ kết thúc.

Machine learning đảo ngược cách tiếp cận này. Thay vì viết luật, bạn đưa cho máy tính hàng ngàn email đã được gán nhãn ("spam" hoặc "not spam") và để nó tự tìm ra luật. Máy tính phát hiện những pattern mà bạn không bao giờ nghĩ tới. Khi kẻ gửi spam đổi chiến thuật, bạn chỉ cần train lại trên dữ liệu mới thay vì viết lại code.

Sự chuyển dịch từ "lập trình luật" sang "học từ dữ liệu" chính là cốt lõi của machine learning. Mọi recommendation engine, trợ lý giọng nói, xe tự lái, và language model đều hoạt động theo cách này.

## Khái niệm

### Học từ dữ liệu, không phải từ luật

Lập trình truyền thống và machine learning giải quyết bài toán theo hai chiều ngược nhau.

```mermaid
flowchart LR
    subgraph Traditional["Traditional Programming"]
        direction LR
        R[Rules] --> P1[Program]
        D1[Data] --> P1
        P1 --> O1[Output]
    end

    subgraph ML["Machine Learning"]
        direction LR
        D2[Data] --> P2[Learning Algorithm]
        O2[Expected Output] --> P2
        P2 --> M[Model / Rules]
    end
```

Lập trình truyền thống: bạn viết ra luật. Chương trình áp dụng luật đó lên dữ liệu để tạo ra output.

Machine learning: bạn cung cấp dữ liệu và output mong đợi. Thuật toán tự khám phá ra luật.

"Model" sinh ra sau khi train CHÍNH LÀ luật, được mã hóa dưới dạng số (weight, parameter). Nó tổng quát hóa từ những ví dụ đã thấy để đưa ra dự đoán trên dữ liệu chưa từng gặp.

### Ba loại machine learning

```mermaid
flowchart TD
    ML[Machine Learning] --> SL[Supervised Learning]
    ML --> UL[Unsupervised Learning]
    ML --> RL[Reinforcement Learning]

    SL --> C[Classification]
    SL --> R[Regression]

    UL --> CL[Clustering]
    UL --> DR[Dimensionality Reduction]

    RL --> PO[Policy Optimization]
    RL --> VL[Value Learning]
```

**Supervised Learning**: Bạn có các cặp input-output. Model học cách ánh xạ input sang output.
- "Đây là 10.000 tấm ảnh được gán nhãn cat hoặc dog. Học cách phân biệt chúng."
- "Đây là các đặc điểm và giá nhà. Học cách dự đoán giá."

**Unsupervised Learning**: Bạn chỉ có input, không có nhãn. Model tự tìm ra cấu trúc.
- "Đây là 10.000 lịch sử mua hàng của khách hàng. Tìm các nhóm tự nhiên."
- "Đây là 1.000 điểm dữ liệu nhiều chiều. Giảm xuống còn 2 chiều mà vẫn giữ được cấu trúc."

**Reinforcement Learning**: Một agent thực hiện hành động trong một môi trường và nhận reward hoặc penalty. Nó học một chiến lược (policy) để tối đa hóa tổng reward.
- "Chơi game này. +1 nếu thắng, -1 nếu thua. Tự tìm ra chiến lược."
- "Điều khiển cánh tay robot này. +1 khi nhặt được vật, -0.01 cho mỗi giây bị lãng phí."

Phần lớn những gì bạn sẽ xây dựng trong thực tế dùng supervised learning. Unsupervised learning thường dùng cho tiền xử lý và khám phá dữ liệu. Reinforcement learning là nền tảng cho game AI, robotics, và RLHF cho language model.

### Ngoài ba loại chính

Ba loại nêu trên khá rõ ràng, nhưng ML trong thực tế thường không phân định rạch ròi như vậy.

**Semi-supervised learning** dùng một lượng nhỏ dữ liệu đã gán nhãn kết hợp với một lượng lớn dữ liệu chưa gán nhãn. Bạn có thể có 100 ảnh y tế đã gán nhãn và 100.000 ảnh chưa gán nhãn. Các kỹ thuật gồm:

- **Label propagation:** Xây một graph kết nối các điểm dữ liệu tương tự nhau. Nhãn sẽ lan truyền từ các node đã có nhãn sang các node lân cận chưa có nhãn thông qua graph.
- **Pseudo-labeling:** Train một model trên dữ liệu đã gán nhãn, dùng nó để dự đoán nhãn cho dữ liệu chưa gán nhãn, rồi train lại trên toàn bộ dữ liệu. Model tự "bootstrap" ra tập training của chính nó.
- **Consistency regularization:** Model nên đưa ra cùng một dự đoán cho một input và một phiên bản bị nhiễu nhẹ (perturbed) của input đó. Cách này hoạt động ngay cả khi không có nhãn.

**Self-supervised learning** tự tạo ra supervision từ chính dữ liệu, không cần nhãn do con người gán. Model tự tạo ra nhiệm vụ dự đoán của riêng nó từ cấu trúc của dữ liệu.

- **Masked language modeling (BERT):** Che 15% số từ trong một câu, train model để dự đoán các từ bị thiếu. "Nhãn" đến từ chính văn bản gốc.
- **Contrastive learning (SimCLR):** Lấy một ảnh, tạo ra hai phiên bản đã augment. Train model nhận ra chúng đến từ cùng một ảnh gốc, đồng thời phân biệt chúng với các phiên bản augment của những ảnh khác.
- **Next-token prediction (GPT):** Dự đoán từ tiếp theo dựa trên tất cả các từ trước đó. Mọi văn bản đều trở thành một ví dụ training.

Đây không phải là các loại tách biệt khỏi ba loại chính. Chúng là các chiến lược kết hợp ý tưởng của supervised và unsupervised. Self-supervised learning về mặt kỹ thuật vẫn là supervised (model vẫn dự đoán một thứ gì đó), nhưng nhãn được sinh ra tự động, không phải do con người gán.

### Classification vs Regression

Đây là hai nhiệm vụ chính của supervised learning.

| Khía cạnh | Classification | Regression |
|--------|---------------|------------|
| Output | Các category rời rạc | Số liên tục |
| Ví dụ | "Email này có phải spam không?" | "Giá nhà sẽ là bao nhiêu?" |
| Không gian output | {cat, dog, bird} | Bất kỳ số thực nào |
| Loss function | Cross-entropy, accuracy | Mean squared error, MAE |
| Quyết định | Ranh giới giữa các class | Một đường cong khớp với dữ liệu |

Classification trả lời câu hỏi "thuộc category nào?" Regression trả lời câu hỏi "bao nhiêu?"

Một số bài toán có thể đóng khung theo cả hai cách. Dự đoán giá cổ phiếu tăng hay giảm là classification. Dự đoán giá chính xác là regression.

### Quy trình ML

Mọi dự án machine learning đều theo cùng một pipeline, bất kể thuật toán nào được dùng.

```mermaid
flowchart LR
    A[Collect Data] --> B[Clean & Explore]
    B --> C[Feature Engineering]
    C --> D[Split Data]
    D --> E[Train Model]
    E --> F[Evaluate]
    F -->|Not good enough| C
    F -->|Good enough| G[Deploy]
    G --> H[Monitor]
    H -->|Performance drops| A
```

**Collect Data**: Thu thập dữ liệu thô. Nhiều dữ liệu hơn gần như luôn tốt hơn, nhưng chất lượng quan trọng hơn số lượng.

**Clean & Explore**: Xử lý giá trị thiếu, loại bỏ dữ liệu trùng lặp, trực quan hóa phân phối, phát hiện điểm bất thường. Bước này thường chiếm 60-80% tổng thời gian dự án.

**Feature Engineering**: Biến đổi dữ liệu thô thành các feature mà model có thể sử dụng. Chuyển ngày tháng thành ngày-trong-tuần. Chuẩn hóa (normalize) các cột số. Mã hóa (encode) các biến phân loại. Feature tốt quan trọng hơn thuật toán cầu kỳ.

**Split Data**: Chia dữ liệu thành tập training, validation, và test. Model học trên dữ liệu training, bạn tinh chỉnh hyperparameter trên dữ liệu validation, và báo cáo hiệu năng cuối cùng trên dữ liệu test.

**Train Model**: Đưa dữ liệu training vào một thuật toán. Thuật toán điều chỉnh các parameter nội bộ để tối thiểu hóa một loss function.

**Evaluate**: Đo hiệu năng trên dữ liệu validation/test. Nếu hiệu năng chưa chấp nhận được, quay lại thử các feature, thuật toán, hoặc hyperparameter khác.

**Deploy**: Đưa model vào production, nơi nó đưa ra dự đoán trên dữ liệu mới.

**Monitor**: Theo dõi hiệu năng theo thời gian. Phân phối dữ liệu thay đổi (data drift), và model sẽ giảm chất lượng dần. Khi hiệu năng giảm, train lại.

### Tập Training, Validation, và Test

Đây là khái niệm quan trọng nhất mà người mới thường hiểu sai. Bạn phải đánh giá model trên dữ liệu mà nó chưa từng thấy trong lúc training. Nếu không, bạn đang đo khả năng ghi nhớ, chứ không phải khả năng học.

```mermaid
flowchart LR
    subgraph Dataset["Full Dataset (100%)"]
        direction LR
        TR["Training Set (70%)"]
        VA["Validation Set (15%)"]
        TE["Test Set (15%)"]
    end

    TR -->|Train model| M[Model]
    M -->|Tune hyperparameters| VA
    VA -->|Final evaluation| TE
```

| Tập | Mục đích | Khi nào dùng | Kích thước điển hình |
|-------|---------|-----------|-------------|
| Training | Model học từ dữ liệu này | Trong lúc training | 60-80% |
| Validation | Tinh chỉnh hyperparameter, so sánh model | Sau mỗi lần train | 10-20% |
| Test | Ước tính hiệu năng cuối cùng, không thiên lệch | Chỉ một lần, ở cuối cùng | 10-20% |

Tập test là bất khả xâm phạm. Bạn chỉ được nhìn vào nó đúng một lần. Nếu bạn cứ liên tục điều chỉnh model dựa trên hiệu năng trên tập test, thực chất bạn đang train trên tập test, và các con số bạn báo cáo trở nên vô nghĩa.

Với dataset nhỏ, dùng k-fold cross-validation: chia dữ liệu thành k phần, train trên k-1 phần, validate trên phần còn lại, xoay vòng, và lấy trung bình kết quả.

### Overfitting vs Underfitting

```mermaid
flowchart LR
    subgraph UF["Underfitting"]
        U1["Model too simple"]
        U2["High bias"]
        U3["Misses patterns"]
    end

    subgraph GF["Good Fit"]
        G1["Right complexity"]
        G2["Balanced"]
        G3["Generalizes well"]
    end

    subgraph OF["Overfitting"]
        O1["Model too complex"]
        O2["High variance"]
        O3["Memorizes noise"]
    end

    UF -->|Increase complexity| GF
    GF -->|Too much complexity| OF
```

**Underfitting**: Model quá đơn giản để nắm bắt được pattern trong dữ liệu. Giống như một đường thẳng cố khớp với một mối quan hệ cong. Training error cao. Test error cũng cao.

**Overfitting**: Model quá phức tạp và ghi nhớ luôn cả dữ liệu training, kể cả nhiễu (noise) của nó. Giống như một đường cong ngoằn ngoèo đi qua từng điểm training nhưng lại thất bại trên dữ liệu mới. Training error thấp. Test error cao.

**Good fit**: Model nắm bắt được pattern thật sự mà không ghi nhớ nhiễu. Training error và test error đều tương đối thấp.

Dấu hiệu của overfitting:
- Training accuracy cao hơn hẳn validation accuracy
- Model hoạt động tốt trên dữ liệu training nhưng kém trên dữ liệu mới
- Thêm dữ liệu training giúp cải thiện hiệu năng (nghĩa là model đã ghi nhớ chứ không học)

Cách khắc phục overfitting:
- Lấy thêm dữ liệu training
- Giảm độ phức tạp của model (ít parameter hơn, kiến trúc đơn giản hơn)
- Regularization (thêm một khoản phạt cho các weight lớn)
- Dropout (ngẫu nhiên tắt một số neuron trong lúc training)
- Early stopping (dừng training khi validation error bắt đầu tăng)

Cách khắc phục underfitting:
- Dùng một model phức tạp hơn
- Thêm feature
- Giảm regularization
- Train lâu hơn

### Đánh đổi Bias-Variance

Đây là khung lý thuyết toán học đứng sau overfitting và underfitting.

**Bias**: Sai số do những giả định sai trong model. Một model tuyến tính có bias cao khi mối quan hệ thật sự là phi tuyến. Bias cao dẫn đến underfitting.

**Variance**: Sai số do model quá nhạy cảm với những dao động nhỏ trong dữ liệu training. Một model có variance cao sẽ đưa ra dự đoán rất khác nhau khi được train trên các tập con dữ liệu khác nhau. Variance cao dẫn đến overfitting.

| Độ phức tạp của model | Bias | Variance | Kết quả |
|-----------------|------|----------|--------|
| Quá thấp (model tuyến tính cho dữ liệu cong) | Cao | Thấp | Underfitting |
| Vừa phải | Trung bình | Trung bình | Tổng quát hóa tốt |
| Quá cao (đa thức bậc 20 cho 10 điểm dữ liệu) | Thấp | Cao | Overfitting |

Tổng sai số = Bias^2 + Variance + Nhiễu không thể loại bỏ (irreducible noise)

Bạn không thể giảm được nhiễu không thể loại bỏ (đó là tính ngẫu nhiên nằm trong chính dữ liệu). Bạn muốn tìm ra điểm cân bằng tối ưu, nơi bias^2 + variance được tối thiểu hóa.

### No Free Lunch Theorem

Không có một thuật toán nào là tốt nhất cho mọi bài toán. Một thuật toán hoạt động tốt trên một nhóm bài toán có thể hoạt động kém trên nhóm khác. Đây là lý do vì sao các data scientist thường thử nhiều thuật toán khác nhau rồi so sánh kết quả.

Trong thực tế, lựa chọn thuật toán phụ thuộc vào:
- Bạn có bao nhiêu dữ liệu
- Có bao nhiêu feature
- Mối quan hệ là tuyến tính hay phi tuyến
- Bạn có cần khả năng diễn giải (interpretability) hay không
- Bạn có bao nhiêu compute

### Khi nào KHÔNG nên dùng Machine Learning

ML rất mạnh mẽ nhưng không phải lúc nào cũng là công cụ phù hợp. Trước khi tìm đến một model, hãy tự hỏi bạn có thực sự cần nó không.

**Đừng dùng ML khi:**

- **Luật đơn giản và đã được định nghĩa rõ ràng.** Tính thuế, thuật toán sắp xếp, chuyển đổi đơn vị. Nếu bạn có thể viết logic chỉ bằng vài câu if, thì dùng model chỉ làm tăng độ phức tạp mà không mang lại lợi ích gì.
- **Bạn không có dữ liệu hoặc có rất ít dữ liệu.** ML cần ví dụ để học. Với 10 điểm dữ liệu, bạn không thể train ra được gì có ý nghĩa. Hãy thu thập dữ liệu trước.
- **Chi phí khi sai là thảm khốc và bạn cần độ chính xác được đảm bảo tuyệt đối.** Tính liều lượng thuốc, điều khiển lò phản ứng hạt nhân, xác thực mật mã học (cryptographic verification). Model ML mang tính xác suất. Đôi khi chúng sẽ sai. Nếu "đôi khi sai" là điều không thể chấp nhận, hãy dùng phương pháp xác định (deterministic).
- **Một bảng tra cứu (lookup table) hoặc heuristic đã giải quyết được bài toán.** Nếu một ngưỡng đơn giản hoặc một bảng đã bao phủ 99% trường hợp, thêm ML chỉ làm tăng chi phí bảo trì mà không cải thiện đáng kể.
- **Bạn không thể giải thích quyết định và khả năng giải thích là bắt buộc.** Các ngành bị quản lý chặt (cho vay, bảo hiểm, tư pháp hình sự) đôi khi yêu cầu mọi quyết định phải có thể giải thích đầy đủ. Một số model ML có thể diễn giải được (linear regression, decision tree nhỏ). Đa số thì không.
- **Bài toán thay đổi nhanh hơn tốc độ bạn có thể train lại.** Nếu luật thay đổi hàng ngày mà việc train lại mất cả tuần, model sẽ luôn bị lỗi thời.

Dùng sơ đồ quyết định sau:

```mermaid
flowchart TD
    A["Do you have data?"] -->|No| B["Collect data first or use rules"]
    A -->|Yes| C["Can you write the rules explicitly?"]
    C -->|"Yes, and they are simple"| D["Use rules. Skip ML."]
    C -->|"No, or they are too complex"| E["Is the cost of errors acceptable?"]
    E -->|"No, need guaranteed correctness"| F["Use deterministic methods"]
    E -->|Yes| G["Do you need explainability?"]
    G -->|"Yes, strictly"| H["Use interpretable models only"]
    G -->|"No, or partially"| I["Use ML"]
    I --> J["Do you have enough labeled data?"]
    J -->|Yes| K["Supervised learning"]
    J -->|"Some labels"| L["Semi-supervised learning"]
    J -->|"No labels"| M["Unsupervised or self-supervised"]
```

## Thực hành

Code trong `code/ml_intro.py` cài đặt một nearest centroid classifier từ đầu, thuật toán ML đơn giản nhất có thể. Nó minh họa ý tưởng cốt lõi: học từ dữ liệu, rồi dự đoán trên dữ liệu mới.

### Bước 1: Nearest Centroid Classifier từ đầu

Nearest centroid classifier tính tâm (mean) của mỗi class trong dữ liệu training. Để dự đoán, nó gán mỗi điểm mới vào class có tâm gần nhất.

```python
class NearestCentroid:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.centroids = np.array([
            X[y == c].mean(axis=0) for c in self.classes
        ])

    def predict(self, X):
        distances = np.array([
            np.sqrt(((X - c) ** 2).sum(axis=1))
            for c in self.centroids
        ])
        return self.classes[distances.argmin(axis=0)]
```

Đó là toàn bộ thuật toán. `fit` tính hai giá trị mean. `predict` tính khoảng cách. Không có gradient descent, không lặp, không hyperparameter.

### Bước 2: Train trên dữ liệu tổng hợp

Chúng ta tạo một dataset classification 2D với hai class chồng lấn nhẹ lên nhau. Centroid classifier vẽ một ranh giới quyết định tuyến tính giữa tâm của các class.

```python
rng = np.random.RandomState(42)
X_class0 = rng.randn(100, 2) + np.array([1.0, 1.0])
X_class1 = rng.randn(100, 2) + np.array([-1.0, -1.0])
X = np.vstack([X_class0, X_class1])
y = np.array([0] * 100 + [1] * 100)
```

### Bước 3: So sánh với baseline

Mọi model ML đều nên được so sánh với một baseline đơn giản. Ở đây, baseline dự đoán một class ngẫu nhiên. Nếu model ML của bạn không vượt qua được việc đoán ngẫu nhiên, có gì đó đang sai.

```python
baseline_preds = rng.choice([0, 1], size=len(y_test))
baseline_acc = np.mean(baseline_preds == y_test)
```

Centroid classifier nên đạt accuracy khoảng 90%+ trên dataset sạch này. Baseline ngẫu nhiên đạt khoảng 50%.

### Vì sao điều này quan trọng

Nearest centroid classifier đơn giản đến mức tầm thường. Nó không có hyperparameter, không lặp, không gradient descent. Nhưng nó vẫn nắm bắt được pattern ML căn bản nhất:

1. **Học** một representation từ dữ liệu training (các centroid)
2. **Dự đoán** trên dữ liệu mới bằng representation đó (khoảng cách gần nhất)
3. **Đánh giá** so với một baseline (đoán ngẫu nhiên)

Mọi thuật toán ML, từ logistic regression đến transformer, đều theo cùng một pattern ba bước này. Representation ngày càng phức tạp hơn, nhưng quy trình vẫn không đổi.

### Bước 4: Nearest Centroid Classifier không làm được gì

Nearest centroid classifier giả định mỗi class chỉ tạo thành một "cụm" (blob) duy nhất. Nó vẽ ranh giới quyết định tuyến tính. Nó sẽ thất bại khi:

- Một class có nhiều cụm khác nhau (ví dụ, chữ số "1" có thể được viết theo nhiều cách khác nhau)
- Ranh giới quyết định là phi tuyến (ví dụ, một class bao quanh một class khác)
- Các feature có thang đo (scale) rất khác nhau (khoảng cách sẽ bị chi phối bởi feature có scale lớn nhất)

Những hạn chế này chính là động lực cho mọi thuật toán khác mà bạn sẽ học. K-nearest neighbors xử lý được trường hợp nhiều cụm. Decision tree xử lý được ranh giới phi tuyến. Feature scaling khắc phục vấn đề về scale. Mỗi bài học sẽ xây dựng dựa trên hạn chế của bài học trước đó.

## Ứng dụng

sklearn cung cấp sẵn `NearestCentroid` và các hàm sinh dữ liệu tổng hợp:

```python
from sklearn.neighbors import NearestCentroid
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(
    n_samples=500, n_features=2, n_redundant=0,
    n_clusters_per_class=1, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

clf = NearestCentroid()
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.3f}")
```

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/prompt-ml-problem-framer.md`, một prompt giúp biến các bài toán kinh doanh mơ hồ thành các nhiệm vụ ML cụ thể. Đưa cho nó một mô tả bài toán ("chúng tôi muốn giảm churn" hoặc "dự đoán nhu cầu cho quý tới") và nó sẽ xác định loại learning, định nghĩa mục tiêu dự đoán, liệt kê các feature tiềm năng, chọn một metric đánh giá thành công, thiết lập một baseline, và cảnh báo các cạm bẫy như data leakage hay class imbalance. Dùng nó ngay khi bắt đầu bất kỳ dự án ML nào để tránh xây nhầm thứ.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Nó thực sự nghĩa là gì |
|------|----------------|----------------------|
| Model | "Cái AI" | Một hàm toán học với các parameter có thể học được, ánh xạ input sang output |
| Training | "Dạy cho AI" | Chạy một thuật toán tối ưu hóa để điều chỉnh các parameter của model sao cho dự đoán khớp với output đã biết |
| Feature | "Một cột input" | Một thuộc tính đo lường được của dữ liệu mà model dùng để đưa ra dự đoán |
| Label | "Đáp án" | Output đã biết của một ví dụ training, dùng để tính error signal |
| Hyperparameter | "Một setting bạn chỉnh" | Một parameter được thiết lập trước khi training, kiểm soát quá trình học (learning rate, số layer) |
| Loss function | "Model sai bao nhiêu" | Một hàm đo khoảng cách giữa output dự đoán và output thực tế, mà quá trình training cố gắng tối thiểu hóa |
| Overfitting | "Nó học vẹt bài test" | Model học nhiễu đặc thù của tập training thay vì pattern tổng quát, nên nó thất bại trên dữ liệu mới |
| Underfitting | "Nó chẳng học được gì" | Model quá đơn giản để nắm bắt được pattern thật sự trong dữ liệu |
| Generalization | "Nó chạy tốt trên dữ liệu mới" | Khả năng của model đưa ra dự đoán chính xác trên dữ liệu mà nó chưa từng được train |
| Cross-validation | "Test trên các phần khác nhau" | Chia dữ liệu thành nhiều fold train/test lặp đi lặp lại rồi lấy trung bình kết quả, cho ra ước tính hiệu năng đáng tin cậy hơn |
| Regularization | "Giữ cho weight nhỏ" | Thêm một số hạng phạt vào loss function để hạn chế model trở nên quá phức tạp |
| Data drift | "Thế giới đã thay đổi" | Phân phối thống kê của dữ liệu đầu vào thay đổi theo thời gian, làm giảm hiệu năng model |

## Bài tập

1. Lấy bất kỳ dataset nào (ví dụ: Iris, Titanic). Chia theo tỷ lệ 70/15/15 thành train/validation/test. Giải thích vì sao bạn không nên tinh chỉnh hyperparameter trên tập test.
2. Liệt kê ba bài toán thực tế. Với mỗi bài toán, xác định xem nó là classification, regression, hay clustering, và nó là supervised hay unsupervised.
3. Một model đạt accuracy 99% trên dữ liệu training nhưng chỉ 60% trên dữ liệu test. Chẩn đoán vấn đề và liệt kê ba cách bạn sẽ thử để khắc phục.

## Đọc thêm

- [An Introduction to Statistical Learning](https://www.statlearning.com/), sách giáo khoa miễn phí bao quát mọi phương pháp ML cổ điển kèm ví dụ thực tế
- [Google's Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course), giới thiệu trực quan và súc tích về các khái niệm ML
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html), tài liệu tham khảo thực tế để cài đặt ML trong Python
