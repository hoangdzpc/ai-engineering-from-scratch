# Calculus cho Machine Learning

> Derivative cho bạn biết hướng nào là xuống dốc. Đó là tất cả những gì một neural network cần để học.

**Type:** Learn
**Language:** Python
**Prerequisites:** Phase 1, Lessons 01-03
**Time:** ~60 phút

## Learning Objectives

- Tính numerical và analytical derivative cho các hàm ML thường gặp (x^2, sigmoid, cross-entropy)
- Tự tay xây dựng gradient descent để tối thiểu hóa một loss function trong không gian 1D và 2D
- Suy ra gradient của một model linear regression và huấn luyện nó bằng cách cập nhật weight thủ công
- Giải thích Hessian matrix, xấp xỉ Taylor series, và mối liên hệ của chúng với các phương pháp optimization

## The Problem

Bạn có một neural network với hàng triệu weight. Mỗi weight là một cái núm vặn. Bạn cần biết phải vặn từng núm theo hướng nào để model bớt sai đi một chút. Calculus cho bạn biết chính xác hướng đó.

Không có calculus, việc huấn luyện một neural network sẽ chỉ là thử thay đổi ngẫu nhiên rồi hy vọng may mắn. Có derivative, bạn biết chính xác mỗi weight ảnh hưởng đến error như thế nào. Bạn vặn đúng mọi núm, mọi lần.

## The Concept

### Derivative là gì?

Derivative đo tốc độ thay đổi. Với một hàm y = f(x), derivative f'(x) cho bạn biết: nếu bạn nhích x một lượng cực nhỏ, y thay đổi bao nhiêu?

Về mặt hình học, derivative chính là độ dốc (slope) của đường tiếp tuyến tại một điểm.

**f(x) = x^2:**

| x | f(x) | f'(x) (slope) |
|---|------|---------------|
| 0 | 0    | 0 (bằng phẳng, ở đáy) |
| 1 | 1    | 2 |
| 2 | 4    | 4 (độ dốc của tiếp tuyến tại điểm này) |
| 3 | 9    | 6 |

Tại x=2, slope bằng 4. Nếu bạn dịch x sang phải một chút, y tăng lên khoảng gấp 4 lần lượng đó. Tại x=0, slope bằng 0. Bạn đang ở đáy của "cái bát".

Định nghĩa chính thức:

```
f'(x) = lim   f(x + h) - f(x)
        h->0  -----------------
                     h
```

Trong code, bạn bỏ qua limit và chỉ dùng một h rất nhỏ. Đó chính là numerical derivative.

### Partial derivative: xử lý từng biến một

Các hàm thực tế có rất nhiều input. Loss của một neural network phụ thuộc vào hàng nghìn weight. Một partial derivative giữ nguyên tất cả các biến trừ một biến, rồi tính derivative theo biến đó.

```
f(x, y) = x^2 + 3xy + y^2

df/dx = 2x + 3y     (coi y là hằng số)
df/dy = 3x + 2y     (coi x là hằng số)
```

Mỗi partial derivative trả lời câu hỏi: nếu tôi nhích chỉ riêng weight này, loss thay đổi thế nào?

### Gradient: vector chứa tất cả partial derivative

Gradient gom tất cả partial derivative lại thành một vector. Với hàm f(x, y, z), gradient là:

```
grad f = [ df/dx, df/dy, df/dz ]
```

Gradient chỉ theo hướng tăng nhanh nhất (steepest ascent). Để tối thiểu hóa một hàm, hãy đi theo hướng ngược lại.

**Contour plot của f(x,y) = x^2 + y^2:**

Hàm này tạo thành hình cái bát với các đường contour là những vòng tròn đồng tâm. Điểm cực tiểu nằm tại (0, 0).

| Point | grad f | -grad f (hướng descent) |
|-------|--------|----------------------------|
| (1, 1) | [2, 2] (chỉ lên dốc, xa khỏi cực tiểu) | [-2, -2] (chỉ xuống dốc, về phía cực tiểu) |
| (0, 0) | [0, 0] (bằng phẳng, tại cực tiểu) | [0, 0] |

Đây chính là gradient descent minh họa bằng hình ảnh. Tính gradient, đảo dấu, rồi bước một bước.

### Mối liên hệ với optimization

Huấn luyện một neural network chính là optimization. Bạn có một loss function L(w1, w2, ..., wn) đo mức độ sai của model. Bạn muốn tối thiểu hóa nó.

```
Gradient descent update rule:

  w_new = w_old - learning_rate * dL/dw

Với mỗi weight:
  1. Tính partial derivative của loss theo weight đó
  2. Trừ đi một bội số nhỏ của nó khỏi weight
  3. Lặp lại
```

Learning rate kiểm soát kích thước bước đi. Quá lớn thì bạn sẽ vọt qua đích (overshoot). Quá nhỏ thì bạn sẽ bò rất chậm.

**Loss landscape (lát cắt 1D):**

Loss function L(w) tạo thành một đường cong với các đỉnh và thung lũng khi weight w thay đổi.

| Feature | Description |
|---------|-------------|
| Global minimum | Điểm thấp nhất trên toàn bộ đường cong, đó là nghiệm tốt nhất |
| Local minimum | Một thung lũng thấp hơn các điểm lân cận nhưng không phải thấp nhất toàn cục |
| Slope | Gradient descent đi theo độ dốc xuống dưới từ bất kỳ điểm xuất phát nào |

Gradient descent đi theo độ dốc xuống dưới. Nó có thể bị kẹt ở local minima, nhưng trong không gian nhiều chiều (hàng triệu weight) đây hiếm khi là vấn đề thực tế.

### Numerical vs analytical derivative

Có hai cách để tính một derivative.

Analytical: áp dụng các quy tắc calculus bằng tay. Với f(x) = x^2, derivative là f'(x) = 2x. Chính xác. Nhanh.

Numerical: xấp xỉ dựa trên định nghĩa. Tính f(x+h) và f(x-h) với h rất nhỏ, rồi lấy hiệu số.

```
Numerical (central difference):

f'(x) ~= f(x + h) - f(x - h)
          -----------------------
                  2h

h = 0.0001 hoạt động tốt trong thực tế
```

Numerical derivative chậm hơn nhưng dùng được cho bất kỳ hàm nào. Analytical derivative nhanh hơn nhưng đòi hỏi bạn phải tự suy ra công thức. Các framework neural network dùng một cách tiếp cận thứ ba: automatic differentiation, tính derivative chính xác một cách máy móc. Bạn sẽ thấy nó ở Phase 3.

### Derivative bằng tay cho các hàm đơn giản

Đây là những derivative bạn sẽ gặp đi gặp lại trong ML.

```
Function        Derivative       Used in
--------        ----------       -------
f(x) = x^2     f'(x) = 2x      Loss functions (MSE)
f(x) = wx + b  f'(w) = x        Linear layer (gradient w.r.t. weight)
                f'(b) = 1        Linear layer (gradient w.r.t. bias)
                f'(x) = w        Linear layer (gradient w.r.t. input)
f(x) = e^x     f'(x) = e^x     Softmax, attention
f(x) = ln(x)   f'(x) = 1/x     Cross-entropy loss
f(x) = 1/(1+e^-x)  f'(x) = f(x)(1-f(x))   Sigmoid activation
```

Với f(x) = x^2:

```
f(x) = x^2    f'(x) = 2x

  x    f(x)   f'(x)   meaning
  -2    4      -4      slope nghiêng trái (đang giảm)
  -1    1      -2      slope nghiêng trái (đang giảm)
   0    0       0      bằng phẳng (cực tiểu!)
   1    1       2      slope nghiêng phải (đang tăng)
   2    4       4      slope nghiêng phải (đang tăng)
```

Với f(w) = wx + b, x=3, b=1:

```
f(w) = 3w + 1    f'(w) = 3

Derivative theo w chính là x.
Nếu x lớn, một thay đổi nhỏ ở w gây ra một thay đổi lớn ở output.
```

### Chain rule

Khi các hàm được ghép lại (composed), chain rule cho bạn biết cách lấy derivative.

```
Nếu y = f(g(x)), thì dy/dx = f'(g(x)) * g'(x)

Ví dụ: y = (3x + 1)^2
  outer: f(u) = u^2       f'(u) = 2u
  inner: g(x) = 3x + 1    g'(x) = 3
  dy/dx = 2(3x + 1) * 3 = 6(3x + 1)
```

Neural network là một chuỗi các hàm ghép lại: input -> linear -> activation -> linear -> activation -> loss. Backpropagation chính là chain rule được áp dụng lặp đi lặp lại từ output ngược về input. Đó là toàn bộ thuật toán.

### Hessian Matrix

Gradient cho bạn biết slope. Hessian cho bạn biết độ cong (curvature).

Hessian là ma trận của các second-order partial derivative. Với hàm f(x1, x2, ..., xn), phần tử (i, j) của Hessian là:

```
H[i][j] = d^2f / (dx_i * dx_j)
```

Với hàm hai biến f(x, y):

```
H = | d^2f/dx^2    d^2f/dxdy |
    | d^2f/dydx    d^2f/dy^2 |
```

**Hessian cho bạn biết điều gì tại một critical point (nơi gradient = 0):**

| Hessian property | Meaning | Example surface |
|-----------------|---------|-----------------|
| Positive definite (mọi eigenvalue > 0) | Local minimum | Cái bát úp lên trên |
| Negative definite (mọi eigenvalue < 0) | Local maximum | Cái bát úp xuống dưới |
| Indefinite (eigenvalue trái dấu nhau) | Saddle point | Hình yên ngựa |

**Ví dụ:** f(x, y) = x^2 - y^2 (hàm saddle)

```
df/dx = 2x       df/dy = -2y
d^2f/dx^2 = 2    d^2f/dy^2 = -2    d^2f/dxdy = 0

H = | 2   0 |
    | 0  -2 |

Eigenvalues: 2 và -2 (một dương, một âm)
--> Saddle point tại (0, 0)
```

So sánh với f(x, y) = x^2 + y^2 (hình cái bát):

```
H = | 2  0 |
    | 0  2 |

Eigenvalues: 2 và 2 (cả hai đều dương)
--> Local minimum tại (0, 0)
```

**Tại sao Hessian lại quan trọng trong ML:**

Newton's method dùng Hessian để đi những bước optimization tốt hơn gradient descent. Thay vì chỉ đi theo slope, nó tính đến cả curvature:

```
Newton's update:    w_new = w_old - H^(-1) * gradient
Gradient descent:   w_new = w_old - lr * gradient
```

Newton's method hội tụ nhanh hơn vì Hessian "tái điều chỉnh tỉ lệ" (rescale) gradient, các hướng dốc đứng sẽ nhận bước nhỏ hơn, các hướng bằng phẳng nhận bước lớn hơn.

Vấn đề là: với một neural network có N tham số, Hessian sẽ có kích thước N x N. Một model với 1 triệu tham số sẽ cần một ma trận 1 nghìn tỷ phần tử. Đó là lý do vì sao chúng ta dùng các phép xấp xỉ.

| Method | What it uses | Cost | Convergence |
|--------|-------------|------|-------------|
| Gradient descent | Chỉ first derivative | O(N) mỗi bước | Chậm (linear) |
| Newton's method | Full Hessian | O(N^3) mỗi bước | Nhanh (quadratic) |
| L-BFGS | Xấp xỉ Hessian từ lịch sử gradient | O(N) mỗi bước | Trung bình (superlinear) |
| Adam | Tốc độ thích ứng theo từng tham số (xấp xỉ diagonal Hessian) | O(N) mỗi bước | Trung bình |
| Natural gradient | Fisher information matrix (Hessian thống kê) | O(N^2) mỗi bước | Nhanh |

Trong thực tế, Adam là optimizer mặc định cho deep learning. Nó xấp xỉ thông tin bậc hai (second-order) với chi phí rẻ bằng cách theo dõi mean và variance chạy (running) của gradient theo từng tham số.

### Xấp xỉ Taylor Series

Bất kỳ hàm trơn (smooth) nào cũng có thể được xấp xỉ cục bộ bằng một đa thức:

```
f(x + h) = f(x) + f'(x)*h + (1/2)*f''(x)*h^2 + (1/6)*f'''(x)*h^3 + ...
```

Càng bao gồm nhiều số hạng, xấp xỉ càng tốt, nhưng chỉ đúng gần điểm x.

**Tại sao Taylor series quan trọng với ML:**

- **First-order Taylor = gradient descent.** Khi bạn dùng f(x + h) ~ f(x) + f'(x)*h, bạn đang tạo một xấp xỉ tuyến tính (linear approximation). Gradient descent tối thiểu hóa model tuyến tính này để chọn h = -lr * f'(x).

- **Second-order Taylor = Newton's method.** Dùng f(x + h) ~ f(x) + f'(x)*h + (1/2)*f''(x)*h^2, bạn có một model bậc hai (quadratic). Tối thiểu hóa nó cho ra h = -f'(x)/f''(x), chính là bước của Newton's method.

- **Thiết kế loss function.** MSE và cross-entropy đều trơn (smooth), nghĩa là khai triển Taylor của chúng có tính chất tốt (well-behaved). Đây không phải ngẫu nhiên. Các loss trơn giúp optimization dễ dự đoán.

```
Approximation order    What it captures    Optimization method
-------------------    -----------------   -------------------
0th order (constant)   Chỉ giá trị          Random search
1st order (linear)     Slope               Gradient descent
2nd order (quadratic)  Curvature           Newton's method
Higher orders          Cấu trúc chi tiết hơn  Hiếm khi dùng trong ML
```

Điểm mấu chốt: mọi phương pháp optimization dựa trên gradient thực chất là xấp xỉ loss function một cách cục bộ rồi bước tới cực tiểu của xấp xỉ đó.

### Integral trong ML

Derivative cho bạn biết tốc độ thay đổi. Integral tính sự tích lũy, tức là diện tích dưới một đường cong.

Trong ML, bạn hiếm khi tự tính integral bằng tay, nhưng khái niệm này có mặt khắp nơi:

**Probability.** Với một biến ngẫu nhiên liên tục có density p(x):
```
P(a < X < b) = integral from a to b of p(x) dx
```
Diện tích dưới đường cong probability density giữa a và b chính là xác suất rơi vào khoảng đó.

**Expected value.** Kết quả trung bình có trọng số theo probability:
```
E[f(X)] = integral of f(x) * p(x) dx
```
Expected loss trên một phân phối dữ liệu là một integral. Việc huấn luyện tối thiểu hóa một xấp xỉ thực nghiệm (empirical) của nó.

**KL divergence.** Đo mức độ khác nhau giữa hai phân phối:
```
KL(p || q) = integral of p(x) * log(p(x) / q(x)) dx
```
Được dùng trong VAE, knowledge distillation, và Bayesian inference.

**Normalization constants.** Trong Bayesian inference:
```
p(w | data) = p(data | w) * p(w) / integral of p(data | w) * p(w) dw
```
Mẫu số là một integral trên toàn bộ giá trị tham số có thể có. Nó thường không giải được (intractable), đó là lý do vì sao chúng ta dùng các phép xấp xỉ như MCMC và variational inference.

| Integral concept | Where it appears in ML |
|-----------------|----------------------|
| Diện tích dưới đường cong | Probability từ density function |
| Expected value | Loss function, risk minimization |
| KL divergence | VAE, policy optimization, distillation |
| Normalization | Bayesian posterior, mẫu số của softmax |
| Marginal likelihood | So sánh model, evidence lower bound (ELBO) |

### Multivariable Chain Rule trong Computation Graph

Chain rule không chỉ áp dụng cho các hàm scalar nối tiếp nhau theo một đường thẳng. Trong một neural network, các biến phân nhánh và hợp nhất lại. Dưới đây là cách derivative chảy qua một forward pass đơn giản:

```mermaid
graph LR
    x["x (input)"] -->|"*w"| z1["z1 = w*x"]
    z1 -->|"+b"| z2["z2 = w*x + b"]
    z2 -->|"sigmoid"| a["a = sigmoid(z2)"]
    a -->|"loss fn"| L["L = -(y*log(a) + (1-y)*log(1-a))"]
```

Backward pass tính gradient từ phải sang trái:

```mermaid
graph RL
    dL["dL/dL = 1"] -->|"dL/da"| da["dL/da = -y/a + (1-y)/(1-a)"]
    da -->|"da/dz2 = a(1-a)"| dz2["dL/dz2 = dL/da * a(1-a)"]
    dz2 -->|"dz2/dw = x"| dw["dL/dw = dL/dz2 * x"]
    dz2 -->|"dz2/db = 1"| db["dL/db = dL/dz2 * 1"]
```

Mỗi mũi tên nhân với local derivative tương ứng. Gradient cho bất kỳ tham số nào chính là tích của tất cả local derivative dọc theo đường đi từ loss đến tham số đó. Khi các đường phân nhánh rồi hợp lại, bạn cộng các đóng góp lại (multivariate chain rule).

Đây chính là toàn bộ backpropagation: chain rule được áp dụng một cách hệ thống qua một computation graph, từ output về input.

### Jacobian matrix

Khi một hàm ánh xạ một vector sang một vector (như một layer của neural network), derivative của nó là một matrix. Jacobian chứa mọi partial derivative của mọi output theo mọi input.

Với f: R^n -> R^m, Jacobian J là một ma trận m x n:

| | x1 | x2 | ... | xn |
|---|---|---|---|---|
| f1 | df1/dx1 | df1/dx2 | ... | df1/dxn |
| f2 | df2/dx1 | df2/dx2 | ... | df2/dxn |
| ... | ... | ... | ... | ... |
| fm | dfm/dx1 | dfm/dx2 | ... | dfm/dxn |

Bạn sẽ không cần tự tính Jacobian bằng tay cho neural network. PyTorch xử lý việc đó. Nhưng biết nó tồn tại giúp bạn hiểu shape trong backpropagation: nếu một layer ánh xạ R^n sang R^m, Jacobian của nó là m x n. Gradient chảy ngược qua transpose của ma trận này.

### Tại sao điều này quan trọng với neural network

Mỗi weight trong một neural network đều nhận được một gradient. Gradient cho bạn biết cách điều chỉnh weight đó để giảm loss.

```mermaid
graph LR
    subgraph Forward["Forward Pass"]
        I["input"] --> W1["W1"] --> R["relu"] --> W2["W2"] --> S["softmax"] --> L["loss"]
    end
```

```mermaid
graph RL
    subgraph Backward["Backward Pass"]
        dL["dL/dloss"] --> dW2["dL/dW2"] --> d2["..."] --> dW1["dL/dW1"]
    end
```

Mỗi lần cập nhật weight:
- `W1 = W1 - lr * dL/dW1`
- `W2 = W2 - lr * dL/dW2`

Forward pass tính prediction và loss. Backward pass tính gradient của loss theo mọi weight. Sau đó mỗi weight đi một bước nhỏ xuống dốc. Lặp lại hàng triệu bước. Đó chính là deep learning.

```figure
derivative-tangent
```

## Build It

### Step 1: Numerical derivative từ đầu

```python
def numerical_derivative(f, x, h=1e-7):
    return (f(x + h) - f(x - h)) / (2 * h)

def f(x):
    return x ** 2

for x in [-2, -1, 0, 1, 2]:
    numerical = numerical_derivative(f, x)
    analytical = 2 * x
    print(f"x={x:2d}  f'(x) numerical={numerical:.6f}  analytical={analytical:.1f}")
```

Numerical derivative khớp với analytical derivative đến nhiều chữ số thập phân.

### Step 2: Partial derivative và gradient

```python
def numerical_gradient(f, point, h=1e-7):
    gradient = []
    for i in range(len(point)):
        point_plus = list(point)
        point_minus = list(point)
        point_plus[i] += h
        point_minus[i] -= h
        partial = (f(point_plus) - f(point_minus)) / (2 * h)
        gradient.append(partial)
    return gradient

def f_multi(point):
    x, y = point
    return x**2 + 3*x*y + y**2

grad = numerical_gradient(f_multi, [1.0, 2.0])
print(f"Numerical gradient at (1,2): {[f'{g:.4f}' for g in grad]}")
print(f"Analytical gradient at (1,2): [2*1+3*2, 3*1+2*2] = [{2*1+3*2}, {3*1+2*2}]")
```

### Step 3: Gradient descent để tìm cực tiểu của f(x) = x^2

```python
x = 5.0
lr = 0.1
for step in range(20):
    grad = 2 * x
    x = x - lr * grad
    print(f"step {step:2d}  x={x:8.4f}  f(x)={x**2:10.6f}")
```

Bắt đầu từ x=5, mỗi bước tiến gần hơn tới x=0 (cực tiểu).

### Step 4: Gradient descent trên một hàm 2D

```python
def f_2d(point):
    x, y = point
    return x**2 + y**2

point = [4.0, 3.0]
lr = 0.1
for step in range(30):
    grad = numerical_gradient(f_2d, point)
    point = [p - lr * g for p, g in zip(point, grad)]
    loss = f_2d(point)
    if step % 5 == 0 or step == 29:
        print(f"step {step:2d}  point=({point[0]:7.4f}, {point[1]:7.4f})  f={loss:.6f}")
```

### Step 5: So sánh numerical và analytical derivative

```python
import math

test_functions = [
    ("x^2",      lambda x: x**2,          lambda x: 2*x),
    ("x^3",      lambda x: x**3,          lambda x: 3*x**2),
    ("sin(x)",   lambda x: math.sin(x),   lambda x: math.cos(x)),
    ("e^x",      lambda x: math.exp(x),   lambda x: math.exp(x)),
    ("1/x",      lambda x: 1/x,           lambda x: -1/x**2),
]

x = 2.0
print(f"{'Function':<12} {'Numerical':>12} {'Analytical':>12} {'Error':>12}")
print("-" * 50)
for name, f, df in test_functions:
    num = numerical_derivative(f, x)
    ana = df(x)
    err = abs(num - ana)
    print(f"{name:<12} {num:12.6f} {ana:12.6f} {err:12.2e}")
```

### Step 6: Tính Hessian bằng phương pháp numerical

```python
def hessian_2d(f, x, y, h=1e-5):
    fxx = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / (h ** 2)
    fyy = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / (h ** 2)
    fxy = (f(x + h, y + h) - f(x + h, y - h) - f(x - h, y + h) + f(x - h, y - h)) / (4 * h ** 2)
    return [[fxx, fxy], [fxy, fyy]]

def saddle(x, y):
    return x ** 2 - y ** 2

def bowl(x, y):
    return x ** 2 + y ** 2

H_saddle = hessian_2d(saddle, 0.0, 0.0)
H_bowl = hessian_2d(bowl, 0.0, 0.0)
print(f"Saddle Hessian: {H_saddle}")  # [[2, 0], [0, -2]] -- mixed signs
print(f"Bowl Hessian:   {H_bowl}")    # [[2, 0], [0, 2]]  -- both positive
```

Hessian của hàm saddle có eigenvalue 2 và -2 (trái dấu, xác nhận đây là saddle point). Hàm bowl có eigenvalue 2 và 2 (cả hai đều dương, xác nhận đây là cực tiểu).

### Step 7: Xấp xỉ Taylor trong thực tế

```python
import math

def taylor_approx(f, f_prime, f_double_prime, x0, h, order=2):
    result = f(x0)
    if order >= 1:
        result += f_prime(x0) * h
    if order >= 2:
        result += 0.5 * f_double_prime(x0) * h ** 2
    return result

x0 = 0.0
for h in [0.1, 0.5, 1.0, 2.0]:
    true_val = math.sin(h)
    t1 = taylor_approx(math.sin, math.cos, lambda x: -math.sin(x), x0, h, order=1)
    t2 = taylor_approx(math.sin, math.cos, lambda x: -math.sin(x), x0, h, order=2)
    print(f"h={h:.1f}  sin(h)={true_val:.4f}  order1={t1:.4f}  order2={t2:.4f}")
```

Gần x0=0, sin(x) ~ x (first-order Taylor). Xấp xỉ này rất tốt với h nhỏ nhưng sẽ sai lệch nhiều với h lớn. Đây là lý do vì sao gradient descent hoạt động tốt nhất với learning rate nhỏ, mỗi bước đều giả định xấp xỉ tuyến tính là chính xác.

### Step 8: Tại sao điều này quan trọng với một neural network

```python
import random

random.seed(42)

w = random.gauss(0, 1)
b = random.gauss(0, 1)
lr = 0.01

xs = [1.0, 2.0, 3.0, 4.0, 5.0]
ys = [3.0, 5.0, 7.0, 9.0, 11.0]

for epoch in range(200):
    total_loss = 0
    dw = 0
    db = 0
    for x, y in zip(xs, ys):
        pred = w * x + b
        error = pred - y
        total_loss += error ** 2
        dw += 2 * error * x
        db += 2 * error
    dw /= len(xs)
    db /= len(xs)
    total_loss /= len(xs)
    w -= lr * dw
    b -= lr * db
    if epoch % 40 == 0 or epoch == 199:
        print(f"epoch {epoch:3d}  w={w:.4f}  b={b:.4f}  loss={total_loss:.6f}")

print(f"\nLearned: y = {w:.2f}x + {b:.2f}")
print(f"Actual:  y = 2x + 1")
```

Mọi training loop dựa trên gradient đều đi theo mẫu này: predict, tính loss, tính gradient, cập nhật weight.

## Use It

Với NumPy, các phép toán tương tự nhanh hơn và gọn hơn:

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([3, 5, 7, 9, 11], dtype=float)

w, b = np.random.randn(), np.random.randn()
lr = 0.01

for epoch in range(200):
    pred = w * x + b
    error = pred - y
    loss = np.mean(error ** 2)
    dw = np.mean(2 * error * x)
    db = np.mean(2 * error)
    w -= lr * dw
    b -= lr * db

print(f"Learned: y = {w:.2f}x + {b:.2f}")
```

Bạn vừa tự tay xây dựng gradient descent từ đầu. PyTorch tự động hóa việc tính gradient, nhưng vòng lặp cập nhật (update loop) thì y hệt.

## Exercises

1. Cài đặt `numerical_second_derivative(f, x)` bằng cách gọi `numerical_derivative` hai lần. Kiểm chứng rằng second derivative của x^3 tại x=2 bằng 12.
2. Dùng gradient descent để tìm cực tiểu của f(x, y) = (x - 3)^2 + (y + 1)^2. Bắt đầu từ (0, 0). Kết quả nên hội tụ về (3, -1).
3. Thêm momentum vào vòng lặp gradient descent: duy trì một velocity vector tích lũy các gradient trước đó. So sánh tốc độ hội tụ khi có và không có momentum trên f(x) = x^4 - 3x^2.

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Derivative | "The slope" | Tốc độ thay đổi của một hàm tại một điểm. Cho biết output thay đổi bao nhiêu trên mỗi đơn vị thay đổi của input. |
| Partial derivative | "Derivative of one variable" | Derivative theo một biến trong khi mọi biến khác được giữ cố định. |
| Gradient | "Direction of steepest ascent" | Một vector chứa tất cả partial derivative. Chỉ theo hướng làm hàm tăng nhanh nhất. |
| Gradient descent | "Go downhill" | Trừ gradient (nhân với learning rate) khỏi các tham số để giảm loss. Cốt lõi của việc huấn luyện neural network. |
| Learning rate | "Step size" | Một scalar kiểm soát mỗi bước gradient descent lớn bao nhiêu. Quá lớn: phân kỳ (diverge). Quá nhỏ: hội tụ chậm. |
| Chain rule | "Multiply the derivatives" | Quy tắc lấy derivative của các hàm ghép lại: df/dx = df/dg * dg/dx. Nền tảng toán học của backpropagation. |
| Jacobian | "Matrix of derivatives" | Khi một hàm ánh xạ vector sang vector, Jacobian là ma trận chứa tất cả partial derivative của output theo input. |
| Numerical derivative | "Finite differences" | Xấp xỉ một derivative bằng cách tính hàm tại hai điểm gần nhau rồi lấy slope giữa chúng. |
| Backpropagation | "Reverse-mode autodiff" | Tính gradient từng layer một, từ output về input, bằng chain rule. Cách neural network học. |
| Hessian | "Matrix of second derivatives" | Ma trận chứa tất cả second-order partial derivative. Mô tả độ cong (curvature) của một hàm. Hessian positive definite tại một critical point nghĩa là local minimum. |
| Taylor series | "Polynomial approximation" | Xấp xỉ một hàm gần một điểm bằng các derivative của nó: f(x+h) ~ f(x) + f'(x)h + (1/2)f''(x)h^2 + ... Nền tảng để hiểu vì sao gradient descent và Newton's method hoạt động. |
| Integral | "Area under the curve" | Sự tích lũy của một đại lượng trên một khoảng. Trong ML, integral định nghĩa probability, expected value, và KL divergence. |

## Further Reading

- [3Blue1Brown: Essence of Calculus](https://www.3blue1brown.com/topics/calculus) - trực giác hình ảnh cho derivative, integral, và chain rule
- [Stanford CS231n: Backpropagation](https://cs231n.github.io/optimization-2/) - cách gradient chảy qua các layer của neural network
