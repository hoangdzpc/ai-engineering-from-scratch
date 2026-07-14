# Graph Theory cho Machine Learning

> Graph là cấu trúc dữ liệu của các mối quan hệ. Nếu dữ liệu của bạn có các liên kết, bạn cần đến graph theory.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-03 (linear algebra, matrices)
**Time:** ~90 phút

## Learning Objectives

- Xây dựng một graph class với biểu diễn adjacency matrix/list và triển khai BFS, DFS traversal
- Tính graph Laplacian và dùng eigenvalue của nó để phát hiện connected component và phân cụm node
- Triển khai một vòng GNN-style message passing dưới dạng phép nhân normalized adjacency matrix
- Áp dụng spectral clustering để phân chia một graph bằng Fiedler vector

## The Problem

Mạng xã hội, phân tử, knowledge base, mạng trích dẫn, bản đồ đường đi, tất cả đều là graph. ML truyền thống coi dữ liệu như các bảng phẳng: mỗi hàng độc lập, mỗi feature là một cột. Nhưng khi cấu trúc của các liên kết mới là điều quan trọng, bảng biểu sẽ bất lực.

Hãy xét một mạng xã hội. Bạn muốn dự đoán một user sẽ mua sản phẩm nào. Lịch sử mua hàng của họ có ý nghĩa, nhưng lịch sử mua hàng của bạn bè họ còn quan trọng hơn. Các liên kết mang theo tín hiệu (signal).

Hay xét một phân tử. Bạn muốn dự đoán liệu nó có gắn (bind) vào một protein hay không. Các nguyên tử quan trọng, nhưng điều thực sự quan trọng là cách các nguyên tử liên kết với nhau. Cấu trúc chính là dữ liệu.

Graph Neural Networks (GNN) là lĩnh vực phát triển nhanh nhất trong deep learning. Chúng là nền tảng cho việc khám phá thuốc, gợi ý xã hội (social recommendation), phát hiện gian lận, và suy luận trên knowledge graph. Mọi GNN đều xây trên cùng một nền tảng: graph theory cơ bản.

Bạn cần bốn thứ:
1. Một cách biểu diễn graph dưới dạng matrix (để có thể nhân chúng với nhau)
2. Các thuật toán traversal để khám phá cấu trúc graph
3. Laplacian, matrix quan trọng nhất trong spectral graph theory
4. Message passing, phép toán khiến GNN hoạt động được

## The Concept

### Graph: Node và Edge

Một graph G = (V, E) gồm các vertex (node) V và edge E. Mỗi edge nối hai node.

**Directed vs undirected.** Trong một undirected graph, edge (u, v) nghĩa là u nối đến v VÀ v nối đến u. Trong một directed graph (digraph), edge (u, v) nghĩa là u trỏ đến v, nhưng không nhất thiết ngược lại.

**Weighted vs unweighted.** Trong một unweighted graph, edge hoặc tồn tại hoặc không. Trong một weighted graph, mỗi edge có một trọng số (weight) dạng số, có thể là khoảng cách, chi phí, hay độ mạnh.

| Graph type | Example |
|-----------|---------|
| Undirected, unweighted | Mạng bạn bè Facebook |
| Directed, unweighted | Mạng follow trên Twitter |
| Undirected, weighted | Bản đồ đường đi (khoảng cách) |
| Directed, weighted | Liên kết trang web (điểm PageRank) |

### Adjacency Matrix

Adjacency matrix A là biểu diễn cốt lõi. Với một graph có n node:

```
A[i][j] = 1    if there is an edge from node i to node j
A[i][j] = 0    otherwise
```

Với undirected graph, A đối xứng: A[i][j] = A[j][i]. Với weighted graph, A[i][j] = weight của edge (i, j).

**Ví dụ, một tam giác:**

```
Nodes: 0, 1, 2
Edges: (0,1), (1,2), (0,2)

A = [[0, 1, 1],
     [1, 0, 1],
     [1, 1, 0]]
```

Adjacency matrix là đầu vào của mọi GNN. Các phép toán matrix trên A tương ứng với các phép toán trên graph.

### Degree

Degree của một node là số edge nối với nó. Với directed graph, bạn có in-degree (edge đi vào) và out-degree (edge đi ra).

Degree matrix D là ma trận đường chéo (diagonal):

```
D[i][i] = degree of node i
D[i][j] = 0    for i != j
```

Với ví dụ tam giác: D = diag(2, 2, 2) vì mỗi node đều nối với hai node khác.

Degree cho bạn biết về độ quan trọng của node. Degree cao nghĩa là hub node. Phân bố degree (degree distribution) của một mạng lưới hé lộ cấu trúc của nó. Mạng xã hội tuân theo power law (ít hub, nhiều leaf node). Random graph có degree tuân theo phân bố Poisson.

### BFS và DFS

Hai thuật toán graph traversal nền tảng. Bạn cần cả hai.

**Breadth-First Search (BFS):** Khám phá toàn bộ neighbor trước, rồi mới đến neighbor của neighbor. Dùng một queue (FIFO).

```
BFS from node 0:
  Visit 0
  Queue: [1, 2]        (neighbors of 0)
  Visit 1
  Queue: [2, 3]        (add neighbors of 1)
  Visit 2
  Queue: [3]           (neighbors of 2 already visited)
  Visit 3
  Queue: []            (done)
```

BFS tìm ra shortest path trong unweighted graph. Khoảng cách từ điểm bắt đầu đến bất kỳ node nào bằng đúng level BFS mà tại đó node đó được phát hiện lần đầu. Đây là lý do BFS được dùng để tính khoảng cách theo số bước nhảy (hop-count) trong mạng xã hội.

**Depth-First Search (DFS):** Đi càng sâu càng tốt trước khi quay lại (backtrack). Dùng một stack (LIFO) hoặc đệ quy.

```
DFS from node 0:
  Visit 0
  Stack: [1, 2]        (neighbors of 0)
  Visit 2               (pop from stack)
  Stack: [1, 3]         (add neighbors of 2)
  Visit 3               (pop from stack)
  Stack: [1]
  Visit 1               (pop from stack)
  Stack: []             (done)
```

DFS hữu ích cho:
- Tìm connected component (chạy DFS từ các node chưa thăm)
- Phát hiện chu trình (cycle detection) (back edge trong DFS tree)
- Sắp xếp topo (topological sorting) (thứ tự hoàn thành DFS đảo ngược)

| Algorithm | Data structure | Finds | Use case |
|-----------|---------------|-------|----------|
| BFS | Queue | Shortest paths | Khoảng cách trong mạng xã hội, traversal knowledge graph |
| DFS | Stack | Components, cycles | Connectivity, topological sort |

### Graph Laplacian

L = D - A. Matrix quan trọng nhất trong spectral graph theory.

Với tam giác:

```
D = [[2, 0, 0],    A = [[0, 1, 1],    L = [[2, -1, -1],
     [0, 2, 0],         [1, 0, 1],         [-1, 2, -1],
     [0, 0, 2]]         [1, 1, 0]]         [-1, -1,  2]]
```

Laplacian có những tính chất đáng chú ý:

1. **L là positive semi-definite.** Mọi eigenvalue đều >= 0.

2. **Số eigenvalue bằng 0 đúng bằng số connected component.** Một connected graph có đúng một eigenvalue bằng 0. Một graph có 3 component rời rạc thì có ba eigenvalue bằng 0.

3. **Eigenvalue khác 0 nhỏ nhất (Fiedler value) đo mức độ kết nối (connectivity).** Fiedler value lớn nghĩa là graph kết nối tốt. Fiedler value nhỏ nghĩa là graph có điểm yếu, một nút thắt cổ chai (bottleneck).

4. **Eigenvector ứng với Fiedler value (Fiedler vector) hé lộ cách chia tốt nhất.** Node có giá trị dương thuộc một nhóm, node có giá trị âm thuộc nhóm còn lại. Đây chính là spectral clustering.

```mermaid
graph TD
    subgraph "Graph to Matrices"
        G["Graph G"] --> A["Adjacency Matrix A"]
        G --> D["Degree Matrix D"]
        A --> L["Laplacian L = D - A"]
        D --> L
    end
    subgraph "Spectral Analysis"
        L --> E["Eigenvalues of L"]
        L --> V["Eigenvectors of L"]
        E --> C["Connected components (zeros)"]
        E --> F["Connectivity (Fiedler value)"]
        V --> S["Spectral clustering"]
    end
```

### Spectral Properties

Eigenvalue của adjacency matrix và Laplacian hé lộ các tính chất cấu trúc mà không cần traversal nào cả.

**Spectral clustering** hoạt động như sau:
1. Tính Laplacian L
2. Tìm k eigenvector nhỏ nhất của L (bỏ qua eigenvector đầu tiên, vốn toàn giá trị 1 với connected graph)
3. Dùng các eigenvector đó làm tọa độ mới cho mỗi node
4. Chạy k-means trên các tọa độ đó

Tại sao cách này lại hiệu quả? Eigenvector của L mã hóa các hàm "mượt nhất" (smoothest) trên graph. Các node kết nối tốt với nhau sẽ có giá trị eigenvector tương tự nhau. Các node bị ngăn cách bởi một bottleneck sẽ có giá trị khác nhau. Eigenvector tự nhiên tách các cụm (cluster) ra.

**Liên hệ với random walk.** Normalized Laplacian có liên hệ với random walk trên graph. Phân bố dừng (stationary distribution) của một random walk tỉ lệ thuận với degree của node. Mixing time (tốc độ hội tụ của random walk) phụ thuộc vào spectral gap.

### Message Passing

Phép toán cốt lõi của Graph Neural Network. Mỗi node thu thập message từ các neighbor của nó, tổng hợp (aggregate) chúng, rồi cập nhật trạng thái của chính nó.

```
h_v^(k+1) = UPDATE(h_v^(k), AGGREGATE({h_u^(k) : u in neighbors(v)}))
```

Ở dạng đơn giản nhất, AGGREGATE = mean, và UPDATE = linear transform + activation:

```
h_v^(k+1) = sigma(W * mean({h_u^(k) : u in neighbors(v)}))
```

Đây thực chất là phép nhân matrix được ngụy trang. Nếu H là matrix chứa toàn bộ node feature và A là adjacency matrix:

```
H^(k+1) = sigma(A_norm * H^(k) * W)
```

trong đó A_norm là normalized adjacency matrix (mỗi hàng có tổng bằng 1).

Một vòng message passing cho phép mỗi node "nhìn thấy" các neighbor trực tiếp của nó. Hai vòng cho phép nó nhìn thấy neighbor của neighbor. K vòng cho mỗi node thông tin từ K-hop neighborhood của nó.

```mermaid
graph LR
    subgraph "Round 0"
        A0["Node A: [1,0]"]
        B0["Node B: [0,1]"]
        C0["Node C: [1,1]"]
    end
    subgraph "Round 1 (aggregate neighbors)"
        A1["Node A: avg(B,C) = [0.5, 1.0]"]
        B1["Node B: avg(A,C) = [1.0, 0.5]"]
        C1["Node C: avg(A,B) = [0.5, 0.5]"]
    end
    A0 --> A1
    B0 --> A1
    C0 --> A1
    A0 --> B1
    C0 --> B1
    A0 --> C1
    B0 --> C1
```

### Concepts and ML Applications

| Concept | ML Application |
|---------|---------------|
| Adjacency matrix | GNN input representation |
| Graph Laplacian | Spectral clustering, community detection |
| BFS/DFS | Knowledge graph traversal, path finding |
| Degree distribution | Node importance, feature engineering |
| Message passing | GNN layers (GCN, GAT, GraphSAGE) |
| Eigenvalues of L | Community detection, graph partitioning |
| Spectral clustering | Unsupervised node grouping |
| PageRank | Node importance, web search |

```figure
graph-degree-distribution
```

## Build It

### Step 1: Graph class from scratch

```python
class Graph:
    def __init__(self, n_nodes, directed=False):
        self.n = n_nodes
        self.directed = directed
        self.adj = {i: {} for i in range(n_nodes)}

    def add_edge(self, u, v, weight=1.0):
        self.adj[u][v] = weight
        if not self.directed:
            self.adj[v][u] = weight

    def neighbors(self, node):
        return list(self.adj[node].keys())

    def degree(self, node):
        return len(self.adj[node])

    def adjacency_matrix(self):
        import numpy as np
        A = np.zeros((self.n, self.n))
        for u in range(self.n):
            for v, w in self.adj[u].items():
                A[u][v] = w
        return A

    def degree_matrix(self):
        import numpy as np
        D = np.zeros((self.n, self.n))
        for i in range(self.n):
            D[i][i] = self.degree(i)
        return D

    def laplacian(self):
        return self.degree_matrix() - self.adjacency_matrix()
```

Adjacency list (`self.adj`) lưu neighbor một cách hiệu quả. Việc chuyển sang adjacency matrix dùng numpy vì mọi phép toán spectral đều cần nó.

### Step 2: BFS and DFS

```python
from collections import deque

def bfs(graph, start):
    visited = set()
    order = []
    distances = {}
    queue = deque([(start, 0)])
    visited.add(start)
    while queue:
        node, dist = queue.popleft()
        order.append(node)
        distances[node] = dist
        for neighbor in graph.neighbors(node):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
    return order, distances


def dfs(graph, start):
    visited = set()
    order = []
    stack = [start]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        for neighbor in reversed(graph.neighbors(node)):
            if neighbor not in visited:
                stack.append(neighbor)
    return order
```

BFS dùng một deque (double-ended queue) để popleft trong O(1). DFS dùng một list làm stack. Cả hai đều thăm mỗi node đúng một lần, tức O(V + E) thời gian.

### Step 3: Connected components and Laplacian eigenvalues

```python
def connected_components(graph):
    visited = set()
    components = []
    for node in range(graph.n):
        if node not in visited:
            order, _ = bfs(graph, node)
            visited.update(order)
            components.append(order)
    return components


def laplacian_eigenvalues(graph):
    import numpy as np
    L = graph.laplacian()
    eigenvalues = np.linalg.eigvalsh(L)
    return eigenvalues
```

`eigvalsh` dành cho matrix đối xứng, Laplacian luôn đối xứng với undirected graph. Nó trả về eigenvalue theo thứ tự tăng dần. Đếm số giá trị 0 để biết số connected component.

### Step 4: Spectral clustering

```python
def spectral_clustering(graph, k=2):
    import numpy as np
    L = graph.laplacian()
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    features = eigenvectors[:, 1:k+1]

    labels = np.zeros(graph.n, dtype=int)
    for i in range(graph.n):
        if features[i, 0] >= 0:
            labels[i] = 0
        else:
            labels[i] = 1
    return labels
```

Với k=2, dấu của Fiedler vector chia graph thành hai cluster. Với k>2, bạn sẽ chạy k-means trên k eigenvector đầu tiên (bỏ qua eigenvector toàn giá trị 1 không mang thông tin).

### Step 5: Message passing

```python
def message_passing(graph, features, weight_matrix):
    import numpy as np
    A = graph.adjacency_matrix()
    row_sums = A.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    A_norm = A / row_sums
    aggregated = A_norm @ features
    output = aggregated @ weight_matrix
    return output
```

Đây là một vòng GNN message passing. Feature mới của mỗi node là trung bình có trọng số của feature các neighbor, sau đó được biến đổi bởi weight matrix. Xếp chồng nhiều vòng để lan truyền thông tin xa hơn.

## Use It

Với networkx và numpy, các phép toán tương tự chỉ gói gọn trong một dòng:

```python
import networkx as nx
import numpy as np

G = nx.karate_club_graph()

A = nx.adjacency_matrix(G).toarray()
L = nx.laplacian_matrix(G).toarray()

eigenvalues = np.linalg.eigvalsh(L.astype(float))
print(f"Smallest eigenvalues: {eigenvalues[:5]}")
print(f"Connected components: {nx.number_connected_components(G)}")

communities = nx.community.greedy_modularity_communities(G)
print(f"Communities found: {len(communities)}")

pr = nx.pagerank(G)
top_nodes = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:5]
print(f"Top 5 PageRank nodes: {top_nodes}")
```

networkx xử lý graph ở bất kỳ quy mô nào với C backend đã tối ưu. Dùng nó trong production. Dùng bản from-scratch của bạn để hiểu nó thực sự làm gì.

### numpy spectral analysis

```python
import numpy as np

A = np.array([
    [0, 1, 1, 0, 0],
    [1, 0, 1, 0, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [0, 0, 0, 1, 0]
])

D = np.diag(A.sum(axis=1))
L = D - A

eigenvalues, eigenvectors = np.linalg.eigh(L)
print(f"Eigenvalues: {np.round(eigenvalues, 4)}")
print(f"Fiedler value: {eigenvalues[1]:.4f}")
print(f"Fiedler vector: {np.round(eigenvectors[:, 1], 4)}")

fiedler = eigenvectors[:, 1]
group_a = np.where(fiedler >= 0)[0]
group_b = np.where(fiedler < 0)[0]
print(f"Cluster A: {group_a}")
print(f"Cluster B: {group_b}")
```

Fiedler vector làm hầu hết công việc nặng nhọc. Giá trị dương thuộc một cluster, giá trị âm thuộc cluster còn lại. Không cần tối ưu hóa lặp (iterative optimization) nào cả, chỉ cần một phép eigendecomposition.

## Ship It

Lesson này tạo ra:
- `outputs/skill-graph-analysis.md`, một skill reference để phân tích dữ liệu có cấu trúc graph

## Connections

| Concept | Where it shows up |
|---------|------------------|
| Adjacency matrix | GCN, GAT, GraphSAGE input |
| Laplacian | Spectral clustering, ChebNet filters |
| BFS | Knowledge graph traversal, shortest path queries |
| Message passing | Every GNN layer, neural message passing |
| Spectral gap | Graph connectivity, mixing time of random walks |
| Degree distribution | Power-law networks, node feature engineering |
| Connected components | Preprocessing, handling disconnected graphs |
| PageRank | Node importance ranking, attention initialization |

GNN xứng đáng được nhắc riêng. Phép graph convolution trong GCN (Kipf & Welling, 2017) dùng adjacency matrix có thêm self-loop, A_hat = A + I:

```text
H^(l+1) = sigma(D_hat^(-1/2) * A_hat * D_hat^(-1/2) * H^(l) * W^(l))
```

trong đó A_hat = A + I (adjacency cộng self-loop) và D_hat là degree matrix của A_hat. Self-loop đảm bảo mỗi node bao gồm cả feature của chính nó khi tổng hợp (aggregation). Đây chính xác là message passing với chuẩn hóa đối xứng (symmetric normalization). D_hat^(-1/2) * A_hat * D_hat^(-1/2) là normalized adjacency matrix. Laplacian xuất hiện ở đây vì phép chuẩn hóa này liên hệ với L_sym = I - D^(-1/2) * A * D^(-1/2). Hiểu Laplacian nghĩa là hiểu tại sao GCN hoạt động.

## Exercises

1. **Triển khai PageRank từ đầu.** Bắt đầu với điểm đồng đều (uniform score). Ở mỗi bước: score(v) = (1-d)/n + d * sum(score(u)/out_degree(u)) với mọi u trỏ đến v. Dùng d=0.85. Chạy đến khi hội tụ (thay đổi < 1e-6). Kiểm thử trên một web graph nhỏ.

2. **Tìm community bằng spectral clustering.** Tạo một graph với hai cluster tách biệt rõ ràng (ví dụ, hai clique nối với nhau bằng một edge duy nhất). Chạy spectral clustering và kiểm tra xem nó có tìm đúng cách chia hay không. Điều gì xảy ra khi bạn thêm nhiều edge nối giữa các cluster hơn?

3. **Triển khai thuật toán Dijkstra** để tìm shortest path trong weighted graph. So sánh kết quả với BFS trên cùng graph nhưng với trọng số đồng đều.

4. **Xây dựng một mạng message passing 2 layer.** Áp dụng message passing hai lần với các weight matrix khác nhau. Chứng minh rằng sau 2 vòng, mỗi node có thông tin từ 2-hop neighborhood của nó.

5. **Phân tích một graph thực tế.** Dùng Karate Club graph (34 node, 78 edge). Tính degree distribution, Laplacian eigenvalue, và spectral clustering. So sánh kết quả spectral clustering với cách chia ground truth đã biết.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Graph | "Nodes and edges" | Một cấu trúc toán học G=(V,E) mã hóa các mối quan hệ theo cặp |
| Adjacency matrix | "The connection table" | Một matrix n x n với A[i][j] = 1 nếu node i và j được nối với nhau |
| Degree | "How connected a node is" | Số edge chạm vào một node |
| Laplacian | "D minus A" | L = D - A, matrix mà eigenvalue của nó hé lộ cấu trúc graph |
| Fiedler value | "The algebraic connectivity" | Eigenvalue khác 0 nhỏ nhất của L, đo mức độ kết nối của graph |
| BFS | "Level-by-level search" | Traversal thăm hết mọi neighbor trước khi đi sâu hơn, tìm shortest path |
| DFS | "Go deep first" | Traversal đi theo một đường đến tận cùng trước khi quay lại |
| Message passing | "Nodes talk to neighbors" | Mỗi node tổng hợp thông tin từ neighbor của nó, cốt lõi của GNN |
| Spectral clustering | "Cluster by eigenvectors" | Phân chia một graph bằng eigenvector của Laplacian của nó |
| Connected component | "A separate piece" | Một subgraph tối đại mà mọi node đều có thể đến được mọi node khác |

## Further Reading

- **Kipf & Welling (2017)** -- "Semi-Supervised Classification with Graph Convolutional Networks." Bài báo khai sinh GNN hiện đại. Cho thấy spectral graph convolution rút gọn thành message passing.
- **Spielman (2012)** -- "Spectral Graph Theory" lecture notes. Tài liệu nhập môn kinh điển về Laplacian, spectral gap, và graph partitioning.
- **Hamilton (2020)** -- "Graph Representation Learning." Sách bao quát GNN từ nền tảng đến ứng dụng.
- **Bronstein et al. (2021)** -- "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges." Bài báo đưa ra khung lý thuyết thống nhất.
- **Veličković et al. (2018)** -- "Graph Attention Networks." Mở rộng message passing bằng cơ chế attention.
