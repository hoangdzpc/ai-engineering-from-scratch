# Giới thiệu về JAX

> PyTorch thay đổi trực tiếp (mutate) tensor. TensorFlow xây dựng graph. JAX compile các pure function. Điểm khác biệt cuối cùng này thay đổi hoàn toàn cách bạn tư duy về deep learning.

**Loại:** Build
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 03 Lesson 01-10, kiến thức NumPy cơ bản
**Thời gian:** ~90 phút

## Mục tiêu học tập

- Viết code neural network dạng pure-function bằng functional API của JAX (jax.numpy, jax.grad, jax.jit, jax.vmap)
- Giải thích được khác biệt thiết kế cốt lõi giữa mô hình mutation eager của PyTorch và mô hình functional compilation của JAX
- Áp dụng jit compilation và vmap vectorization để tăng tốc training loop so với cách viết Python thuần
- Train một network đơn giản bằng JAX và so sánh cách quản lý state tường minh với cách tiếp cận object-oriented của PyTorch

## Vấn đề

Bạn đã biết cách xây dựng neural network trong PyTorch. Bạn định nghĩa một `nn.Module`, gọi `.backward()`, rồi step optimizer. Nó hoạt động tốt. Hàng triệu người đang dùng cách này.

Nhưng PyTorch có một giới hạn nằm sẵn trong DNA của nó: nó trace các operation theo kiểu eager, từng cái một, trong Python. Mỗi phép `tensor + tensor` là một lần launch kernel riêng biệt. Mỗi training step lại tái diễn giải cùng một đoạn code Python. Cách này vẫn ổn cho đến khi bạn cần train một model 540 tỷ tham số trên 2.048 TPU. Lúc đó, overhead sẽ giết chết hiệu năng của bạn.

Google DeepMind train Gemini bằng JAX. Anthropic train Claude bằng JAX. Đây không phải là những dự án nhỏ, chúng là những lần training neural network lớn nhất trên Trái Đất. Họ chọn JAX vì nó coi training loop của bạn như một chương trình có thể compile được, chứ không phải một chuỗi lời gọi Python.

JAX là NumPy với ba siêu năng lực: automatic differentiation, JIT compilation sang XLA, và automatic vectorization. Bạn viết một hàm xử lý một example. JAX trả cho bạn một hàm xử lý cả một batch, tính gradient, compile ra machine code, và chạy trên nhiều device. Tất cả mà không cần thay đổi hàm gốc.

## Khái niệm

### Triết lý của JAX

JAX là một framework functional. Không có class, không có mutable state, không có method `.backward()`. Thay vào đó:

| PyTorch | JAX |
|---------|-----|
| Class `nn.Module` mang state | Pure function: `f(params, x) -> y` |
| `loss.backward()` | `jax.grad(loss_fn)(params, x, y)` |
| Eager execution | JIT compilation qua XLA |
| Vòng lặp thủ công `for x in batch:` | Auto-vectorization `jax.vmap(f)` |
| `DataParallel` / `FSDP` | Auto-parallelism `jax.pmap(f)` |
| `model.parameters()` mutable | Pytree bất biến (immutable) chứa các array |

Đây không phải là sở thích về phong cách viết code. Đây là một ràng buộc của compiler. JIT compilation đòi hỏi pure function, cùng input luôn cho ra cùng output, không có side effect. Ràng buộc đó chính là thứ giúp tăng tốc lên đến 100 lần trở nên khả thi.

### jax.numpy: Bề mặt API quen thuộc

JAX triển khai lại API của NumPy trên accelerator:

```python
import jax.numpy as jnp

a = jnp.array([1.0, 2.0, 3.0])
b = jnp.array([4.0, 5.0, 6.0])
c = jnp.dot(a, b)
```

Cùng tên hàm. Cùng quy tắc broadcasting. Cùng ngữ nghĩa slicing. Nhưng các array này nằm trên GPU/TPU, và mọi operation đều có thể được compiler trace lại được.

Một khác biệt then chốt: array của JAX là bất biến (immutable). Không có kiểu `a[0] = 5`. Thay vào đó: `a = a.at[0].set(5)`. Cách viết này cảm thấy hơi gượng gạo trong tuần đầu, nhưng rồi sẽ "vỡ lẽ", tính bất biến chính là thứ giúp các transformation như `grad`, `jit`, và `vmap` có thể compose (kết hợp) với nhau được.

### jax.grad: Autodiff kiểu functional

PyTorch gắn gradient vào tensor (thuộc tính `.grad`). JAX gắn gradient vào function.

```python
import jax

def f(x):
    return x ** 2

df = jax.grad(f)
df(3.0)
```

`jax.grad` nhận một function và trả về một function mới tính gradient. Không có lời gọi `.backward()`. Không có computation graph được lưu trên tensor. Gradient chỉ đơn giản là một function khác mà bạn có thể gọi, compose, hoặc JIT-compile.

Điều này có thể compose tùy ý:

```python
d2f = jax.grad(jax.grad(f))
d2f(3.0)
```

Đạo hàm bậc hai. Đạo hàm bậc ba. Jacobian. Hessian. Tất cả chỉ bằng cách compose `grad`. PyTorch cũng làm được việc này (`torch.autograd.functional.hessian`), nhưng nó được gắn thêm vào (bolted on). Trong JAX, đây chính là nền tảng.

Ràng buộc: `grad` chỉ hoạt động trên pure function. Không được có câu lệnh print bên trong (chúng chạy trong lúc tracing, không phải lúc execution thực sự). Không được mutate state bên ngoài. Không được sinh số ngẫu nhiên nếu không quản lý key một cách tường minh.

### jit: Compile sang XLA

```python
@jax.jit
def train_step(params, x, y):
    loss = loss_fn(params, x, y)
    return loss

fast_step = jax.jit(train_step)
```

Ở lần gọi đầu tiên, JAX trace hàm này, tức là ghi lại những operation nào sẽ xảy ra, mà không thực thi chúng. Sau đó nó chuyển trace đó cho XLA (Accelerated Linear Algebra), compiler của Google dành cho TPU và GPU. XLA fuse (hợp nhất) các operation, loại bỏ các lần copy memory dư thừa, và sinh ra machine code đã được tối ưu.

Các lần gọi sau đó bỏ qua hoàn toàn Python. Code đã compile chạy trên accelerator với tốc độ ngang C++.

Khi nào JIT có ích:
- Training step (cùng một phép tính lặp lại hàng nghìn lần)
- Inference (cùng một model, input khác nhau)
- Bất kỳ function nào được gọi nhiều hơn một lần với input có shape tương tự

Khi nào JIT gây hại:
- Function có control flow Python phụ thuộc vào giá trị (`if x > 0` khi x là một traced array)
- Các phép tính chỉ chạy một lần (overhead compile vượt quá thời gian chạy thực tế)
- Debug (tracing che khuất quá trình thực thi thực sự)

Ràng buộc về control flow là có thật. `jax.lax.cond` thay thế `if/else`. `jax.lax.scan` thay thế vòng lặp `for`. Đây không phải là tùy chọn, đây là cái giá phải trả để có được compilation.

### vmap: Vectorization tự động

Bạn viết một function xử lý một example:

```python
def predict(params, x):
    return jnp.dot(params['w'], x) + params['b']
```

`vmap` nâng cấp nó để xử lý cả một batch:

```python
batch_predict = jax.vmap(predict, in_axes=(None, 0))
```

`in_axes=(None, 0)` nghĩa là: không batch trên `params` (dùng chung), batch trên axis 0 của `x`. Không cần vòng lặp `for` thủ công. Không cần reshape. Không cần luồn (thread) chiều batch xuyên suốt code. JAX tự xác định chiều batch và vectorize toàn bộ phép tính.

Đây không phải là "đường (syntactic sugar)" đơn thuần. `vmap` sinh ra code vectorized đã được fuse, chạy nhanh hơn 10 đến 100 lần so với vòng lặp Python. Và nó compose được với `jit` và `grad`:

```python
per_example_grads = jax.vmap(jax.grad(loss_fn), in_axes=(None, 0, 0))
```

Gradient theo từng example riêng lẻ. Chỉ một dòng. Việc này gần như bất khả thi trong PyTorch nếu không dùng các thủ thuật (hack).

### pmap: Data parallelism trên nhiều device

```python
parallel_step = jax.pmap(train_step, axis_name='devices')
```

`pmap` nhân bản function trên toàn bộ device khả dụng (GPU/TPU) và chia batch ra. Bên trong function, `jax.lax.pmean` và `jax.lax.psum` đồng bộ gradient giữa các device.

Google train Gemini trên hàng nghìn chip TPU v5e bằng `pmap` (và người kế nhiệm nó là `shard_map`). Mô hình lập trình ở đây là: viết phiên bản chạy trên một device, bọc nó bằng `pmap`, xong.

### Pytree: Cấu trúc dữ liệu phổ quát

JAX vận hành trên "pytree", tức các tổ hợp lồng nhau (nested) của list, tuple, dict, và array. Các tham số model của bạn chính là một pytree:

```python
params = {
    'layer1': {'w': jnp.zeros((784, 256)), 'b': jnp.zeros(256)},
    'layer2': {'w': jnp.zeros((256, 128)), 'b': jnp.zeros(128)},
    'layer3': {'w': jnp.zeros((128, 10)),  'b': jnp.zeros(10)},
}
```

Mọi transformation của JAX, `grad`, `jit`, `vmap`, đều biết cách duyệt qua pytree. `jax.tree.map(f, tree)` áp dụng `f` lên từng leaf (lá) một. Đây là cách optimizer cập nhật toàn bộ tham số cùng một lúc:

```python
params = jax.tree.map(lambda p, g: p - lr * g, params, grads)
```

Không có method `.parameters()`. Không có đăng ký tham số. Cấu trúc cây (tree structure) chính là model.

### Functional so với Object-Oriented

PyTorch lưu state bên trong object:

```python
class Model(nn.Module):
    def __init__(self):
        self.linear = nn.Linear(784, 10)

    def forward(self, x):
        return self.linear(x)
```

JAX dùng pure function với state tường minh:

```python
def predict(params, x):
    return jnp.dot(x, params['w']) + params['b']
```

Tham số được truyền vào. Không có gì được lưu trữ. Không có gì bị mutate. Điều này khiến mọi function đều có thể test được, compose được, và compile được. Nó cũng có nghĩa là bạn phải tự quản lý params, hoặc dùng một thư viện như Flax hoặc Equinox.

### Hệ sinh thái JAX

JAX cung cấp các primitive (khối xây dựng nền tảng). Các thư viện cung cấp sự tiện dụng (ergonomics):

| Thư viện | Vai trò | Phong cách |
|---------|------|-------|
| **Flax** (Google) | Layer neural network | `nn.Module` với state tường minh |
| **Equinox** (Patrick Kidger) | Layer neural network | Dựa trên pytree, kiểu Pythonic |
| **Optax** (DeepMind) | Optimizer + LR schedule | Gradient transform có thể compose |
| **Orbax** (Google) | Checkpointing | Lưu/khôi phục pytree |
| **CLU** (Google) | Metric + logging | Tiện ích cho training loop |

Optax là thư viện optimizer chuẩn. Nó tách gradient transformation (Adam, SGD, clipping) khỏi việc cập nhật tham số, khiến việc compose trở nên đơn giản:

```python
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(learning_rate=1e-3),
)
```

### Khi nào dùng JAX, khi nào dùng PyTorch

| Yếu tố | JAX | PyTorch |
|--------|-----|---------|
| Hỗ trợ TPU | Hạng nhất (Google xây dựng cả hai) | Do cộng đồng duy trì (torch_xla) |
| Hỗ trợ GPU | Tốt (CUDA thông qua XLA) | Xuất sắc nhất (CUDA native) |
| Debug | Khó (tracing + compilation) | Dễ (eager, từng dòng một) |
| Hệ sinh thái | Thiên về research (Flax, Equinox) | Đồ sộ (HuggingFace, torchvision, v.v.) |
| Tuyển dụng | Ngách nhỏ (Google/DeepMind/Anthropic) | Phổ biến (ở khắp mọi nơi) |
| Training quy mô lớn | Vượt trội (XLA, pmap, mesh) | Tốt (FSDP, DeepSpeed) |
| Tốc độ prototyping | Chậm hơn (overhead của functional) | Nhanh hơn (mutate và chạy) |
| Production inference | TensorFlow Serving, Vertex AI | TorchServe, Triton, ONNX |
| Ai đang dùng | DeepMind (Gemini), Anthropic (Claude) | Meta (Llama), OpenAI (GPT), Stability AI |

Câu trả lời thẳng thắn: hãy dùng PyTorch trừ khi bạn có lý do cụ thể để dùng JAX. Những lý do đó là: có sẵn TPU, cần per-example gradient, training đa device ở quy mô cực lớn, hoặc đang làm việc tại Google/DeepMind/Anthropic.

### Số ngẫu nhiên trong JAX

JAX không có global random state. Mọi phép toán ngẫu nhiên đều cần một PRNG key tường minh:

```python
key = jax.random.PRNGKey(42)
key1, key2 = jax.random.split(key)
w = jax.random.normal(key1, shape=(784, 256))
```

Cách này khá phiền lúc đầu. Nhưng nó đảm bảo tính reproducibility (tái lập được) xuyên suốt các device và các lần compilation, một tính chất mà `torch.manual_seed` của PyTorch không thể đảm bảo được trong môi trường multi-GPU.

```figure
batchnorm-effect
```

## Bắt tay xây dựng

### Bước 1: Setup và Data

Chúng ta sẽ train một MLP 3 layer trên MNIST bằng JAX và Optax. 784 input, hai hidden layer với 256 và 128 neuron, 10 lớp output.

```python
import jax
import jax.numpy as jnp
from jax import random
import optax

def get_mnist_data():
    from sklearn.datasets import fetch_openml
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X = mnist.data.astype('float32') / 255.0
    y = mnist.target.astype('int')
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    return X_train, y_train, X_test, y_test
```

### Bước 2: Khởi tạo tham số

Không có class. Chỉ là một function trả về một pytree:

```python
def init_params(key):
    k1, k2, k3 = random.split(key, 3)
    scale1 = jnp.sqrt(2.0 / 784)
    scale2 = jnp.sqrt(2.0 / 256)
    scale3 = jnp.sqrt(2.0 / 128)
    params = {
        'layer1': {
            'w': scale1 * random.normal(k1, (784, 256)),
            'b': jnp.zeros(256),
        },
        'layer2': {
            'w': scale2 * random.normal(k2, (256, 128)),
            'b': jnp.zeros(128),
        },
        'layer3': {
            'w': scale3 * random.normal(k3, (128, 10)),
            'b': jnp.zeros(10),
        },
    }
    return params
```

He-initialization, làm thủ công. Ba PRNG key được split ra từ một seed. Mỗi trọng số là một array bất biến nằm trong một dict lồng nhau.

### Bước 3: Forward Pass

```python
def forward(params, x):
    x = jnp.dot(x, params['layer1']['w']) + params['layer1']['b']
    x = jax.nn.relu(x)
    x = jnp.dot(x, params['layer2']['w']) + params['layer2']['b']
    x = jax.nn.relu(x)
    x = jnp.dot(x, params['layer3']['w']) + params['layer3']['b']
    return x

def loss_fn(params, x, y):
    logits = forward(params, x)
    one_hot = jax.nn.one_hot(y, 10)
    return -jnp.mean(jnp.sum(jax.nn.log_softmax(logits) * one_hot, axis=-1))
```

Pure function. Params vào, prediction ra. Không có `self`, không có state được lưu trữ. `loss_fn` tính cross-entropy từ đầu, softmax, log, rồi lấy giá trị trung bình âm.

### Bước 4: Training Step được JIT-compile

```python
@jax.jit
def train_step(params, opt_state, x, y):
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

@jax.jit
def accuracy(params, x, y):
    logits = forward(params, x)
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == y)
```

`jax.value_and_grad` trả về cả giá trị loss lẫn gradient trong một lần chạy. Decorator `@jax.jit` compile cả hai function sang XLA. Sau lần gọi đầu tiên, mỗi training step chạy mà không cần đụng đến Python nữa.

### Bước 5: Training Loop

```python
optimizer = optax.adam(learning_rate=1e-3)

X_train, y_train, X_test, y_test = get_mnist_data()
X_train, X_test = jnp.array(X_train), jnp.array(X_test)
y_train, y_test = jnp.array(y_train), jnp.array(y_test)

key = random.PRNGKey(0)
params = init_params(key)
opt_state = optimizer.init(params)

batch_size = 128
n_epochs = 10

for epoch in range(n_epochs):
    key, subkey = random.split(key)
    perm = random.permutation(subkey, len(X_train))
    X_shuffled = X_train[perm]
    y_shuffled = y_train[perm]

    epoch_loss = 0.0
    n_batches = len(X_train) // batch_size
    for i in range(n_batches):
        start = i * batch_size
        xb = X_shuffled[start:start + batch_size]
        yb = y_shuffled[start:start + batch_size]
        params, opt_state, loss = train_step(params, opt_state, xb, yb)
        epoch_loss += loss

    train_acc = accuracy(params, X_train[:5000], y_train[:5000])
    test_acc = accuracy(params, X_test, y_test)
    print(f"Epoch {epoch + 1:2d} | Loss: {epoch_loss / n_batches:.4f} | "
          f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
```

10 epoch. Độ chính xác test ~97%. Epoch đầu tiên chạy chậm (do JIT compilation). Từ epoch 2 đến 10 chạy nhanh.

Hãy để ý xem cái gì bị thiếu: không có `.zero_grad()`, không có `.backward()`, không có `.step()`. Toàn bộ quá trình cập nhật là một lần gọi function đã được compose. Gradient được tính, biến đổi bởi Adam, và áp dụng vào tham số, tất cả đều nằm bên trong `train_step`.

## Sử dụng nó

### Flax: Chuẩn của Google

Flax là thư viện neural network JAX phổ biến nhất. Nó đưa `nn.Module` trở lại, nhưng với cách quản lý state tường minh:

```python
import flax.linen as nn

class MLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Dense(256)(x)
        x = nn.relu(x)
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        x = nn.Dense(10)(x)
        return x

model = MLP()
params = model.init(jax.random.PRNGKey(0), jnp.ones((1, 784)))
logits = model.apply(params, x_batch)
```

Cấu trúc giống PyTorch, nhưng `params` tách biệt hoàn toàn khỏi model. `model.init()` tạo ra params. `model.apply(params, x)` chạy forward pass. Bản thân object model không mang state nào cả.

### Equinox: Lựa chọn kiểu Pythonic

Equinox (của Patrick Kidger) biểu diễn model dưới dạng pytree:

```python
import equinox as eqx

model = eqx.nn.MLP(
    in_size=784, out_size=10, width_size=256, depth=2,
    activation=jax.nn.relu, key=jax.random.PRNGKey(0)
)
logits = model(x)
```

Bản thân model chính là một pytree. Không cần `.apply()`. Tham số chỉ đơn giản là các leaf của model. Cách này gần với tư duy của JAX hơn.

### Optax: Optimizer có thể compose

Optax tách rời gradient transformation khỏi việc cập nhật:

```python
schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=1e-3,
    warmup_steps=1000, decay_steps=50000
)

optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(learning_rate=schedule, weight_decay=0.01),
)
```

Gradient clipping, learning rate warmup, weight decay, tất cả được compose thành một chuỗi (chain) các transform. Mỗi transform nhận gradient, chỉnh sửa chúng, rồi truyền tiếp cho transform kế tiếp. Không có một optimizer class khổng lồ, độc khối (monolithic) nào cả.

## Đưa vào thực tế (Ship It)

**Cài đặt:**

```bash
pip install jax jaxlib optax flax
```

Để hỗ trợ GPU:

```bash
pip install jax[cuda12]
```

Để hỗ trợ TPU (Google Cloud):

```bash
pip install jax[tpu] -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

**Những cái bẫy về hiệu năng:**

- Lần gọi JIT đầu tiên chạy chậm (do compilation). Hãy "làm nóng" (warm up) trước khi benchmark.
- Tránh dùng vòng lặp Python trên array của JAX bên trong JIT. Hãy dùng `jax.lax.scan` hoặc `jax.lax.fori_loop`.
- `jax.debug.print()` hoạt động được bên trong JIT. `print()` thông thường thì không.
- Profile bằng `jax.profiler` hoặc TensorBoard. XLA compilation có thể che giấu các điểm nghẽn (bottleneck).
- JAX mặc định pre-allocate (cấp phát trước) 75% bộ nhớ GPU. Đặt `XLA_PYTHON_CLIENT_PREALLOCATE=false` để tắt tính năng này.

**Checkpointing:**

```python
import orbax.checkpoint as ocp
checkpointer = ocp.PyTreeCheckpointer()
checkpointer.save('/tmp/model', params)
restored = checkpointer.restore('/tmp/model')
```

**Lesson này tạo ra:**
- `outputs/prompt-jax-optimizer.md`, một prompt để chọn cấu hình optimizer JAX phù hợp
- `outputs/skill-jax-patterns.md`, một skill bao quát các pattern functional trong JAX

## Bài tập

1. Thêm dropout vào MLP. Trong JAX, dropout đòi hỏi một PRNG key, hãy luồn (thread) một key xuyên suốt forward pass và split nó ra cho từng dropout layer. So sánh độ chính xác test có và không có dropout.

2. Dùng `jax.vmap` để tính gradient theo từng example riêng lẻ cho một batch 32 ảnh MNIST. Tính gradient norm cho mỗi example. Những example nào có gradient lớn nhất, và tại sao?

3. Thay thế hàm forward viết thủ công bằng một `mlp_forward(params, x)` tổng quát, hoạt động được với bất kỳ số lượng layer nào. Dùng `jax.tree.leaves` để tự động xác định độ sâu.

4. Benchmark training step có và không có `@jax.jit`. Đo thời gian 100 step của mỗi cách. Mức tăng tốc trên phần cứng của bạn lớn cỡ nào? Overhead compilation ở lần gọi đầu tiên là bao nhiêu?

5. Triển khai gradient clipping bằng cách compose `optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))`. Train có và không có clipping. Vẽ đồ thị gradient norm theo quá trình training để thấy rõ hiệu ứng.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| XLA | "Cái thứ khiến JAX chạy nhanh" | Accelerated Linear Algebra, một compiler fuse các operation và sinh ra kernel GPU/TPU đã tối ưu từ một computation graph |
| JIT | "Just-in-time compilation" | JAX trace function ở lần gọi đầu tiên, compile sang XLA, rồi chạy phiên bản đã compile ở các lần gọi sau |
| Pure function | "Không có side effect" | Một function mà output chỉ phụ thuộc vào input, không có global state, không mutation, không có tính ngẫu nhiên nếu thiếu key tường minh |
| vmap | "Auto-batching" | Biến đổi một function xử lý một example thành một function xử lý cả batch, mà không cần viết lại code |
| pmap | "Auto-parallelism" | Nhân bản một function trên nhiều device và chia nhỏ batch input |
| Pytree | "Dict lồng nhau của các array" | Bất kỳ cấu trúc lồng nhau nào của list, tuple, dict, và array mà JAX có thể duyệt qua và biến đổi |
| Tracing | "Ghi lại phép tính" | JAX thực thi function với các giá trị trừu tượng (abstract value) để xây dựng computation graph, mà không tính ra kết quả thực sự |
| Functional autodiff | "grad của một function" | Tính đạo hàm bằng cách biến đổi function, chứ không phải bằng cách gắn bộ nhớ gradient vào tensor |
| Optax | "Thư viện optimizer của JAX" | Một thư viện các gradient transformation có thể compose, Adam, SGD, clipping, scheduling, được chuỗi (chain) lại với nhau |
| Flax | "nn.Module của JAX" | Thư viện neural network của Google dành cho JAX, bổ sung các abstraction về layer trong khi vẫn giữ state tường minh |

## Đọc thêm

- Tài liệu JAX: https://jax.readthedocs.io/, tài liệu chính thức, với các tutorial xuất sắc về grad, jit, và vmap
- "JAX: composable transformations of Python+NumPy programs" (Bradbury et al., 2018), bài báo gốc giải thích triết lý thiết kế
- Tài liệu Flax: https://flax.readthedocs.io/, thư viện neural network của Google dành cho JAX
- Patrick Kidger, "Equinox: neural networks in JAX via callable PyTrees and filtered transformations" (2021), lựa chọn thay thế kiểu Pythonic cho Flax
- DeepMind, "Optax: composable gradient transformation and optimisation", thư viện optimizer chuẩn
- "You Don't Know JAX" (Colin Raffel, 2020), một hướng dẫn thực tế về các cạm bẫy và pattern của JAX, từ một trong các tác giả của T5
