# Unsupervised Learning

> Không có nhãn, không có người hướng dẫn. Thuật toán tự tìm ra cấu trúc.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 1 (Norms & Distances, Probability & Distributions), Phase 2 Lessons 1-6
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Cài đặt K-Means, DBSCAN và Gaussian Mixture Models từ đầu, so sánh hành vi clustering của từng thuật toán
- Đánh giá chất lượng cluster bằng silhouette score và elbow method để chọn K tối ưu
- Giải thích khi nào DBSCAN vượt trội hơn K-Means, và xác định thuật toán nào xử lý tốt các cluster không có dạng hình cầu (non-spherical) cùng outlier
- Xây dựng pipeline phát hiện anomaly (anomaly detection) bằng các phương pháp clustering để gắn cờ những điểm dữ liệu lệch khỏi pattern bình thường

## Vấn đề

Mọi bài học ML từ trước đến giờ đều giả định dữ liệu có nhãn: "đây là input, đây là output đúng." Trong thực tế, nhãn rất đắt đỏ. Một bệnh viện có hàng triệu hồ sơ bệnh nhân nhưng không ai gắn nhãn thủ công cho từng hồ sơ theo loại bệnh. Một sàn thương mại điện tử có hàng triệu phiên truy cập của người dùng nhưng không ai gắn nhãn tay cho các phân khúc khách hàng. Một đội ngũ bảo mật có log mạng nhưng không ai đánh dấu từng anomaly.

Unsupervised learning tìm ra pattern mà không cần được chỉ dẫn phải tìm gì. Nó nhóm các điểm dữ liệu tương tự nhau, khám phá các cấu trúc ẩn, và làm nổi lên các anomaly. Nếu supervised learning giống như học từ sách giáo khoa có đáp án, thì unsupervised learning giống như nhìn chằm chằm vào dữ liệu thô cho đến khi pattern tự lộ diện.

Vấn đề là: không có nhãn thì bạn không thể đo trực tiếp "đúng" hay "sai." Bạn cần những công cụ khác để đánh giá xem cấu trúc mà thuật toán tìm ra có ý nghĩa hay không.

## Khái niệm

### Clustering: Nhóm các thứ tương tự lại với nhau

Clustering gán mỗi điểm dữ liệu vào một nhóm (cluster) sao cho các điểm trong cùng nhóm tương tự nhau hơn so với các điểm ở nhóm khác. Câu hỏi luôn là: "tương tự" nghĩa là gì?

```mermaid
flowchart LR
    A[Raw Data] --> B{Choose Method}
    B --> C[K-Means]
    B --> D[DBSCAN]
    B --> E[Hierarchical]
    B --> F[GMM]
    C --> G[Flat, spherical clusters]
    D --> H[Arbitrary shapes, noise detection]
    E --> I[Tree of nested clusters]
    F --> J[Soft assignments, elliptical clusters]
```

### K-Means: Con ngựa thồ (Workhorse)

K-Means chia dữ liệu thành đúng K cluster. Mỗi cluster có một centroid (trọng tâm), và mỗi điểm thuộc về centroid gần nhất.

Thuật toán Lloyd:

1. Chọn ngẫu nhiên K điểm làm centroid ban đầu
2. Gán mỗi điểm dữ liệu vào centroid gần nhất
3. Tính lại mỗi centroid bằng trung bình của các điểm được gán cho nó
4. Lặp lại bước 2-3 cho đến khi việc gán không còn thay đổi

Hàm mục tiêu (inertia) đo tổng bình phương khoảng cách từ mỗi điểm đến centroid được gán cho nó. K-Means tối thiểu hóa giá trị này, nhưng chỉ tìm được cực tiểu cục bộ (local minimum). Các cách khởi tạo khác nhau có thể cho ra kết quả khác nhau.

### Chọn K

Có hai phương pháp chuẩn:

**Elbow method:** Chạy K-Means với K = 1, 2, 3, ..., n. Vẽ đồ thị inertia theo K. Tìm điểm "khuỷu tay" (elbow) nơi việc thêm cluster không còn giảm inertia đáng kể nữa.

**Silhouette score:** Với mỗi điểm, đo mức độ tương tự của nó với cluster của chính nó (a) so với cluster gần nhất khác (b). Hệ số silhouette là (b - a) / max(a, b), nằm trong khoảng -1 (bị gán sai cluster) đến +1 (được cluster tốt). Lấy trung bình trên toàn bộ các điểm để có điểm số tổng thể.

### DBSCAN: Clustering dựa trên mật độ (Density-Based)

K-Means giả định các cluster có dạng hình cầu và yêu cầu bạn chọn K trước. DBSCAN không đưa ra giả định nào trong hai điều đó. Nó tìm cluster như những vùng có mật độ dày đặc, được tách biệt bởi các vùng thưa thớt.

Hai tham số:
- **eps**: bán kính của một vùng lân cận (neighborhood)
- **min_samples**: số lượng điểm tối thiểu cần có để tạo thành một vùng mật độ dày

Ba loại điểm:
- **Core point**: có ít nhất min_samples điểm nằm trong khoảng cách eps
- **Border point**: nằm trong khoảng cách eps của một core point nhưng bản thân không phải core point
- **Noise point**: không phải core cũng không phải border. Đây là các outlier.

DBSCAN nối các core point nằm trong khoảng cách eps của nhau vào cùng một cluster. Border point gia nhập cluster của core point gần nó. Noise point không thuộc cluster nào.

Điểm mạnh: tìm được cluster ở bất kỳ hình dạng nào, tự động xác định số lượng cluster, nhận diện được outlier. Điểm yếu: gặp khó khăn với các cluster có mật độ khác nhau.

### Hierarchical Clustering

Xây dựng một cây (dendrogram) gồm các cluster lồng nhau.

Agglomerative (từ dưới lên, bottom-up):
1. Bắt đầu với mỗi điểm là một cluster riêng
2. Gộp hai cluster gần nhau nhất
3. Lặp lại cho đến khi chỉ còn một cluster
4. Cắt dendrogram tại mức mong muốn để có được K cluster

Độ "gần nhau" giữa các cluster có thể được đo bằng:
- **Single linkage**: khoảng cách nhỏ nhất giữa hai điểm bất kỳ thuộc hai cluster
- **Complete linkage**: khoảng cách lớn nhất giữa hai điểm bất kỳ
- **Average linkage**: khoảng cách trung bình giữa tất cả các cặp điểm
- **Ward's method**: chọn phép gộp gây ra mức tăng nhỏ nhất trong tổng phương sai nội bộ cluster (within-cluster variance)

### Gaussian Mixture Models (GMM)

K-Means cho ra kết quả gán cứng (hard assignment): mỗi điểm thuộc về đúng một cluster. GMM cho ra kết quả gán mềm (soft assignment): mỗi điểm có một xác suất thuộc về từng cluster.

GMM giả định dữ liệu được sinh ra từ một hỗn hợp của K phân phối Gaussian, mỗi phân phối có mean và covariance riêng. Thuật toán Expectation-Maximization (EM) luân phiên giữa:

- **E-step**: tính xác suất mỗi điểm thuộc về từng phân phối Gaussian
- **M-step**: cập nhật mean, covariance, và trọng số hỗn hợp (mixing weight) của từng Gaussian để tối đa hóa likelihood của dữ liệu

GMM có thể mô hình hóa các cluster dạng elip (không chỉ hình cầu như K-Means) và xử lý tự nhiên các cluster chồng lấn (overlapping).

### Khi nào dùng phương pháp nào

| Method | Best for | Avoid when |
|--------|----------|------------|
| K-Means | Large datasets, spherical clusters, known K | Irregular shapes, outliers present |
| DBSCAN | Unknown K, arbitrary shapes, outlier detection | Varying densities, very high dimensions |
| Hierarchical | Small datasets, need dendrogram, unknown K | Large datasets (O(n^2) memory) |
| GMM | Overlapping clusters, soft assignments needed | Very large datasets, too many dimensions |

### Phát hiện Anomaly bằng Clustering

Clustering hỗ trợ tự nhiên cho việc phát hiện anomaly:
- **K-Means**: các điểm xa mọi centroid là anomaly
- **DBSCAN**: noise point mặc nhiên là anomaly
- **GMM**: các điểm có xác suất thấp dưới mọi Gaussian là anomaly

```figure
kmeans-step
```

## Xây dựng (Build It)

### Bước 1: K-Means từ đầu

```python
import math
import random


def euclidean_distance(a, b):
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def kmeans(data, k, max_iterations=100, seed=42):
    random.seed(seed)
    n_features = len(data[0])

    centroids = random.sample(data, k)

    for iteration in range(max_iterations):
        clusters = [[] for _ in range(k)]
        assignments = []

        for point in data:
            distances = [euclidean_distance(point, c) for c in centroids]
            nearest = distances.index(min(distances))
            clusters[nearest].append(point)
            assignments.append(nearest)

        new_centroids = []
        for cluster in clusters:
            if len(cluster) == 0:
                new_centroids.append(random.choice(data))
                continue
            centroid = [
                sum(point[j] for point in cluster) / len(cluster)
                for j in range(n_features)
            ]
            new_centroids.append(centroid)

        if all(
            euclidean_distance(old, new) < 1e-6
            for old, new in zip(centroids, new_centroids)
        ):
            print(f"  Converged at iteration {iteration + 1}")
            break

        centroids = new_centroids

    return assignments, centroids
```

### Bước 2: Elbow method và silhouette score

```python
def compute_inertia(data, assignments, centroids):
    total = 0.0
    for point, cluster_id in zip(data, assignments):
        total += euclidean_distance(point, centroids[cluster_id]) ** 2
    return total


def silhouette_score(data, assignments):
    n = len(data)
    if n < 2:
        return 0.0

    clusters = {}
    for i, c in enumerate(assignments):
        clusters.setdefault(c, []).append(i)

    if len(clusters) < 2:
        return 0.0

    scores = []
    for i in range(n):
        own_cluster = assignments[i]
        own_members = [j for j in clusters[own_cluster] if j != i]

        if len(own_members) == 0:
            scores.append(0.0)
            continue

        a = sum(euclidean_distance(data[i], data[j]) for j in own_members) / len(own_members)

        b = float("inf")
        for cluster_id, members in clusters.items():
            if cluster_id == own_cluster:
                continue
            avg_dist = sum(euclidean_distance(data[i], data[j]) for j in members) / len(members)
            b = min(b, avg_dist)

        if max(a, b) == 0:
            scores.append(0.0)
        else:
            scores.append((b - a) / max(a, b))

    return sum(scores) / len(scores)


def find_best_k(data, max_k=10):
    print("Elbow method:")
    inertias = []
    for k in range(1, max_k + 1):
        assignments, centroids = kmeans(data, k)
        inertia = compute_inertia(data, assignments, centroids)
        inertias.append(inertia)
        print(f"  K={k}: inertia={inertia:.2f}")

    print("\nSilhouette scores:")
    for k in range(2, max_k + 1):
        assignments, centroids = kmeans(data, k)
        score = silhouette_score(data, assignments)
        print(f"  K={k}: silhouette={score:.4f}")

    return inertias
```

### Bước 3: DBSCAN từ đầu

```python
def dbscan(data, eps, min_samples):
    n = len(data)
    labels = [-1] * n
    cluster_id = 0

    def region_query(point_idx):
        neighbors = []
        for i in range(n):
            if euclidean_distance(data[point_idx], data[i]) <= eps:
                neighbors.append(i)
        return neighbors

    visited = [False] * n

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True

        neighbors = region_query(i)

        if len(neighbors) < min_samples:
            labels[i] = -1
            continue

        labels[i] = cluster_id
        seed_set = list(neighbors)
        seed_set.remove(i)

        j = 0
        while j < len(seed_set):
            q = seed_set[j]

            if not visited[q]:
                visited[q] = True
                q_neighbors = region_query(q)
                if len(q_neighbors) >= min_samples:
                    for nb in q_neighbors:
                        if nb not in seed_set:
                            seed_set.append(nb)

            if labels[q] == -1:
                labels[q] = cluster_id

            j += 1

        cluster_id += 1

    return labels
```

### Bước 4: Gaussian Mixture Model (thuật toán EM)

```python
def gmm(data, k, max_iterations=100, seed=42):
    random.seed(seed)
    n = len(data)
    d = len(data[0])

    indices = random.sample(range(n), k)
    means = [list(data[i]) for i in indices]
    variances = [1.0] * k
    weights = [1.0 / k] * k

    def gaussian_pdf(x, mean, variance):
        d = len(x)
        coeff = 1.0 / ((2 * math.pi * variance) ** (d / 2))
        exponent = -sum((xi - mi) ** 2 for xi, mi in zip(x, mean)) / (2 * variance)
        return coeff * math.exp(max(exponent, -500))

    for iteration in range(max_iterations):
        responsibilities = []
        for i in range(n):
            probs = []
            for j in range(k):
                probs.append(weights[j] * gaussian_pdf(data[i], means[j], variances[j]))
            total = sum(probs)
            if total == 0:
                total = 1e-300
            responsibilities.append([p / total for p in probs])

        old_means = [list(m) for m in means]

        for j in range(k):
            r_sum = sum(responsibilities[i][j] for i in range(n))
            if r_sum < 1e-10:
                continue

            weights[j] = r_sum / n

            for dim in range(d):
                means[j][dim] = sum(
                    responsibilities[i][j] * data[i][dim] for i in range(n)
                ) / r_sum

            variances[j] = sum(
                responsibilities[i][j]
                * sum((data[i][dim] - means[j][dim]) ** 2 for dim in range(d))
                for i in range(n)
            ) / (r_sum * d)
            variances[j] = max(variances[j], 1e-6)

        shift = sum(
            euclidean_distance(old_means[j], means[j]) for j in range(k)
        )
        if shift < 1e-6:
            print(f"  GMM converged at iteration {iteration + 1}")
            break

    assignments = []
    for i in range(n):
        assignments.append(responsibilities[i].index(max(responsibilities[i])))

    return assignments, means, weights, responsibilities
```

### Bước 5: Sinh dữ liệu test và chạy toàn bộ

```python
def make_blobs(centers, n_per_cluster=50, spread=0.5, seed=42):
    random.seed(seed)
    data = []
    true_labels = []
    for label, (cx, cy) in enumerate(centers):
        for _ in range(n_per_cluster):
            x = cx + random.gauss(0, spread)
            y = cy + random.gauss(0, spread)
            data.append([x, y])
            true_labels.append(label)
    return data, true_labels


def make_moons(n_samples=200, noise=0.1, seed=42):
    random.seed(seed)
    data = []
    labels = []
    n_half = n_samples // 2
    for i in range(n_half):
        angle = math.pi * i / n_half
        x = math.cos(angle) + random.gauss(0, noise)
        y = math.sin(angle) + random.gauss(0, noise)
        data.append([x, y])
        labels.append(0)
    for i in range(n_half):
        angle = math.pi * i / n_half
        x = 1 - math.cos(angle) + random.gauss(0, noise)
        y = 1 - math.sin(angle) - 0.5 + random.gauss(0, noise)
        data.append([x, y])
        labels.append(1)
    return data, labels


if __name__ == "__main__":
    centers = [[2, 2], [8, 3], [5, 8]]
    data, true_labels = make_blobs(centers, n_per_cluster=50, spread=0.8)

    print("=== K-Means on 3 blobs ===")
    assignments, centroids = kmeans(data, k=3)
    print(f"  Centroids: {[[round(c, 2) for c in cent] for cent in centroids]}")
    sil = silhouette_score(data, assignments)
    print(f"  Silhouette score: {sil:.4f}")

    print("\n=== Elbow Method ===")
    find_best_k(data, max_k=6)

    print("\n=== DBSCAN on 3 blobs ===")
    db_labels = dbscan(data, eps=1.5, min_samples=5)
    n_clusters = len(set(db_labels) - {-1})
    n_noise = db_labels.count(-1)
    print(f"  Found {n_clusters} clusters, {n_noise} noise points")

    print("\n=== GMM on 3 blobs ===")
    gmm_assignments, gmm_means, gmm_weights, _ = gmm(data, k=3)
    print(f"  Means: {[[round(m, 2) for m in mean] for mean in gmm_means]}")
    print(f"  Weights: {[round(w, 3) for w in gmm_weights]}")
    gmm_sil = silhouette_score(data, gmm_assignments)
    print(f"  Silhouette score: {gmm_sil:.4f}")

    print("\n=== DBSCAN on moons (non-spherical clusters) ===")
    moon_data, moon_labels = make_moons(n_samples=200, noise=0.1)
    moon_db = dbscan(moon_data, eps=0.3, min_samples=5)
    n_moon_clusters = len(set(moon_db) - {-1})
    n_moon_noise = moon_db.count(-1)
    print(f"  Found {n_moon_clusters} clusters, {n_moon_noise} noise points")

    print("\n=== K-Means on moons (will fail to separate) ===")
    moon_km, moon_centroids = kmeans(moon_data, k=2)
    moon_sil = silhouette_score(moon_data, moon_km)
    print(f"  Silhouette score: {moon_sil:.4f}")
    print("  K-Means splits moons poorly because they are not spherical")

    print("\n=== Anomaly detection with DBSCAN ===")
    anomaly_data = list(data)
    anomaly_data.append([20.0, 20.0])
    anomaly_data.append([-5.0, -5.0])
    anomaly_data.append([15.0, 0.0])
    anomaly_labels = dbscan(anomaly_data, eps=1.5, min_samples=5)
    anomalies = [
        anomaly_data[i]
        for i in range(len(anomaly_labels))
        if anomaly_labels[i] == -1
    ]
    print(f"  Detected {len(anomalies)} anomalies")
    for a in anomalies[-3:]:
        print(f"    Point {[round(v, 2) for v in a]}")
```

## Sử dụng (Use It)

Với scikit-learn, các thuật toán tương tự chỉ gọn trong một dòng lệnh:

```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score as sklearn_silhouette

km = KMeans(n_clusters=3, random_state=42).fit(data)
db = DBSCAN(eps=1.5, min_samples=5).fit(data)
agg = AgglomerativeClustering(n_clusters=3).fit(data)
gmm_model = GaussianMixture(n_components=3, random_state=42).fit(data)
```

Các phiên bản cài đặt từ đầu (from-scratch) cho bạn thấy chính xác những gì các thư viện này tính toán bên trong. K-Means lặp qua lại giữa việc gán điểm và tính lại centroid. DBSCAN mở rộng cluster từ các seed mật độ dày. GMM luân phiên giữa expectation và maximization. Các phiên bản thư viện bổ sung thêm sự ổn định số học (numerical stability), cách khởi tạo thông minh hơn (K-Means++), và tăng tốc bằng GPU, nhưng logic cốt lõi vẫn giống nhau.

## Triển khai (Ship It)

Bài học này tạo ra các bản cài đặt hoạt động được của K-Means, DBSCAN, và GMM từ đầu. Code clustering này có thể được tái sử dụng làm nền tảng cho các phương pháp unsupervised nâng cao hơn.

## Bài tập

1. Cài đặt khởi tạo K-Means++: thay vì chọn centroid ngẫu nhiên, chọn centroid đầu tiên ngẫu nhiên và mỗi centroid tiếp theo với xác suất tỉ lệ thuận với bình phương khoảng cách của nó đến centroid hiện có gần nhất. So sánh tốc độ hội tụ (convergence speed) với khởi tạo ngẫu nhiên thông thường.
2. Thêm hierarchical agglomerative clustering vào code. Cài đặt Ward's linkage và tạo ra một dendrogram (dưới dạng danh sách lồng nhau của các lần gộp). Cắt nó ở các mức khác nhau và so sánh với kết quả K-Means.
3. Xây dựng một pipeline phát hiện anomaly đơn giản: chạy DBSCAN và GMM trên cùng dữ liệu, gắn cờ các điểm mà cả hai phương pháp đều đồng ý là outlier (noise trong DBSCAN, xác suất thấp trong GMM). Đo mức độ trùng lặp và thảo luận khi nào hai phương pháp không đồng thuận.

## Thuật ngữ chính

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Clustering | "Nhóm những thứ tương tự lại" | Phân chia dữ liệu thành các tập con sao cho độ tương tự trong nhóm cao hơn độ tương tự giữa các nhóm, được đo bằng một metric khoảng cách cụ thể |
| Centroid | "Tâm của một cluster" | Trung bình của tất cả các điểm được gán cho một cluster; được K-Means dùng làm đại diện cho cluster |
| Inertia | "Cluster gọn đến mức nào" | Tổng bình phương khoảng cách từ mỗi điểm đến centroid được gán cho nó; càng thấp thì cluster càng gọn |
| Silhouette score | "Các cluster tách biệt nhau tốt đến mức nào" | Với mỗi điểm, (b - a) / max(a, b) trong đó a là khoảng cách trung bình nội bộ cluster (intra-cluster) và b là khoảng cách trung bình đến cluster gần nhất khác |
| Core point | "Một điểm nằm trong vùng mật độ dày" | Một điểm có ít nhất min_samples điểm lân cận trong khoảng cách eps, trong DBSCAN |
| EM algorithm | "K-Means kiểu mềm" | Expectation-Maximization: lặp lại việc tính xác suất thành viên (E-step) và cập nhật tham số phân phối (M-step) |
| Dendrogram | "Cây của các cluster" | Sơ đồ dạng cây thể hiện thứ tự và khoảng cách mà các cluster được gộp lại trong hierarchical clustering |
| Anomaly | "Một outlier" | Một điểm dữ liệu không tuân theo pattern kỳ vọng, được xác định là noise bởi DBSCAN hoặc có xác suất thấp theo GMM |

## Đọc thêm

- [Stanford CS229 - Unsupervised Learning](https://cs229.stanford.edu/notes2022fall/main_notes.pdf) - ghi chú bài giảng của Andrew Ng về clustering và EM
- [scikit-learn Clustering Guide](https://scikit-learn.org/stable/modules/clustering.html) - so sánh thực tế tất cả các thuật toán clustering kèm ví dụ trực quan
- [DBSCAN original paper (Ester et al., 1996)](https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf) - bài báo giới thiệu density-based clustering
