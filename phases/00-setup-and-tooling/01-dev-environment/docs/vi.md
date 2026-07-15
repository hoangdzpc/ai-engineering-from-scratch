# Dev Environment

> Công cụ định hình cách bạn tư duy. Hãy thiết lập một lần, thiết lập cho đúng.

**Type:** Build
**Languages:** Python, Node.js, Rust
**Prerequisites:** None
**Time:** ~45 phút

## Learning Objectives

- Cài đặt Python 3.11+, Node.js 20+, và Rust toolchain từ đầu
- Cấu hình virtual environment và package manager để đảm bảo build có thể tái lập
- Kiểm tra khả năng truy cập GPU với CUDA/MPS và chạy thử một phép toán tensor
- Hiểu stack bốn lớp: system, packages, runtimes, AI libraries

## The Problem

Bạn sắp học AI engineering qua hơn 200 lesson sử dụng Python, TypeScript, Rust, và Julia. Nếu môi trường của bạn bị lỗi, mỗi lesson sẽ trở thành một cuộc chiến với tooling thay vì việc học.

Phần lớn mọi người bỏ qua bước thiết lập môi trường. Sau đó họ mất hàng giờ để debug lỗi import, xung đột version, và thiếu driver CUDA. Chúng ta sẽ làm việc này một lần, cho đàng hoàng.

## The Concept

Một môi trường AI engineering có bốn lớp:

```mermaid
graph TD
    A["4. AI/ML Libraries\nPyTorch, JAX, transformers, etc."] --> B["3. Language Runtimes\nPython 3.11+, Node 20+, Rust, Julia"]
    B --> C["2. Package Managers\nuv, pnpm, cargo, juliaup"]
    C --> D["1. System Foundation\nOS, shell, git, editor, GPU drivers"]
```

Chúng ta cài đặt từ dưới lên. Mỗi lớp phụ thuộc vào lớp bên dưới nó.

## Build It

### Step 1: System Foundation

Kiểm tra hệ thống của bạn và cài đặt những thứ cơ bản.

```bash
# macOS
xcode-select --install
brew install git curl wget

# Ubuntu/Debian
sudo apt update && sudo apt install -y build-essential git curl wget

# Windows (use WSL2)
wsl --install -d Ubuntu-24.04
```

### Step 2: Python with uv

Chúng ta dùng `uv`, nó nhanh hơn pip từ 10 đến 100 lần và tự động xử lý virtual environment.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

uv python install 3.12

uv venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

uv pip install numpy matplotlib jupyter
```

Kiểm tra lại:

```python
import sys
print(f"Python {sys.version}")

import numpy as np
print(f"NumPy {np.__version__}")
a = np.array([1, 2, 3])
print(f"Vector: {a}, dot product with itself: {np.dot(a, a)}")
```

### Step 3: Node.js with pnpm

Dùng cho các lesson TypeScript (agents, MCP servers, web apps).

```bash
curl -fsSL https://fnm.vercel.app/install | bash
fnm install 22
fnm use 22

npm install -g pnpm

node -e "console.log('Node', process.version)"
```

### Step 4: Rust

Dùng cho các lesson đòi hỏi hiệu năng cao (inference, systems).

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

rustc --version
cargo --version
```

### Step 5: Julia (Optional)

Dùng cho các lesson nặng về toán học, nơi Julia phát huy thế mạnh.

```bash
curl -fsSL https://install.julialang.org | sh

julia -e 'println("Julia ", VERSION)'
```

### Step 6: GPU Setup (If You Have One)

```bash
# NVIDIA
nvidia-smi

# Install PyTorch with CUDA
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
```

Không có GPU? Không sao cả. Phần lớn lesson vẫn chạy được trên CPU. Với các lesson nặng về training, hãy dùng Google Colab hoặc cloud GPU.

### Step 7: Verify Everything

Chạy script kiểm tra:

```bash
python phases/00-setup-and-tooling/01-dev-environment/code/verify.py
```

## Use It

Môi trường của bạn giờ đã sẵn sàng cho mọi lesson trong khóa học này. Đây là những gì bạn sẽ dùng và dùng ở đâu:

| Language | Used In | Package Manager |
|----------|---------|-----------------|
| Python | Phases 1-12 (ML, DL, NLP, Vision, Audio, LLMs) | uv |
| TypeScript | Phases 13-17 (Tools, Agents, Swarms, Infra) | pnpm |
| Rust | Phases 12, 15-17 (Performance-critical systems) | cargo |
| Julia | Phase 1 (Math foundations) | Pkg |

## Ship It

Lesson này tạo ra một script kiểm tra mà bất kỳ ai cũng có thể chạy để xác nhận setup của mình.

Xem `outputs/prompt-env-check.md` để có một prompt giúp các AI assistant chẩn đoán vấn đề môi trường.

## Exercises

1. Chạy script kiểm tra và sửa các lỗi phát sinh (nếu có)
2. Tạo một Python virtual environment cho khóa học này và cài đặt PyTorch
3. Viết chương trình "hello world" bằng cả bốn ngôn ngữ và chạy thử từng cái
