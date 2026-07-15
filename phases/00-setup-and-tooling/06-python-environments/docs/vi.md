# Python Environments

> Dependency hell là có thật. Virtual environment chính là liều thuốc chữa.

**Loại:** Build
**Ngôn ngữ:** Shell
**Điều kiện tiên quyết:** Phase 0, Lesson 01
**Thời gian:** ~30 phút

## Mục tiêu học tập

- Tạo các virtual environment độc lập bằng `uv`, `venv`, hoặc `conda`
- Viết một `pyproject.toml` với các optional dependency group và tạo lockfile để đảm bảo khả năng tái lập (reproducibility)
- Chẩn đoán và khắc phục các lỗi thường gặp: cài đặt global, trộn lẫn pip/conda, xung đột phiên bản CUDA
- Triển khai chiến lược môi trường theo từng phase cho các project có dependency xung đột nhau

## Vấn đề

Bạn cài PyTorch 2.4 cho một project fine-tuning. Tuần sau, một project khác lại cần PyTorch 2.1 vì bản build CUDA của nó bị pin cứng ở phiên bản đó. Bạn nâng cấp global, và project đầu tiên bị hỏng. Bạn hạ cấp xuống, project thứ hai lại hỏng.

Đây chính là dependency hell. Nó xảy ra liên tục trong công việc AI/ML vì:

- PyTorch, JAX, và TensorFlow đều đi kèm bindings CUDA riêng của mình
- Các thư viện model pin cứng phiên bản framework cụ thể
- Một lệnh `pip install` global sẽ ghi đè lên bất cứ thứ gì đã có trước đó
- Các bản build CUDA 11.8 không hoạt động với driver CUDA 12.x (và ngược lại)

Cách khắc phục: mỗi project có một môi trường độc lập riêng với các package riêng của nó.

## Khái niệm

```mermaid
graph TD
    subgraph without["Without virtual environments"]
        SP[System Python] --> T24["torch 2.4.0 (CUDA 12.4)\nProject A needs this"]
        SP --> T21["torch 2.1.0 (CUDA 11.8)\nProject B needs this"]
        SP --> CONFLICT["CONFLICT: only one\ntorch version can exist"]
    end

    subgraph with["With virtual environments"]
        PA["Project A (.venv/)"] --> PA1["torch 2.4.0 (CUDA 12.4)"]
        PA --> PA2["transformers 4.44"]
        PB["Project B (.venv/)"] --> PB1["torch 2.1.0 (CUDA 11.8)"]
        PB --> PB2["diffusers 0.28"]
    end
```

## Thực hành

### Lựa chọn 1: uv venv (Khuyến nghị)

`uv` là trình quản lý package Python nhanh nhất (nhanh hơn pip từ 10-100 lần). Nó xử lý virtual environment, phiên bản Python, và dependency resolution chỉ trong một công cụ duy nhất.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

uv python install 3.12

cd your-project
uv venv
source .venv/bin/activate
```

Cài đặt package:

```bash
uv pip install torch numpy
```

Tạo một project với `pyproject.toml` chỉ trong một bước:

```bash
uv init my-ai-project
cd my-ai-project
uv add torch numpy matplotlib
```

### Lựa chọn 2: venv (Có sẵn)

Nếu bạn không thể cài `uv`, Python đã có sẵn `venv`:

```bash
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows

pip install torch numpy
```

Chậm hơn `uv`, nhưng hoạt động ở bất cứ đâu có cài Python.

### Lựa chọn 3: conda (Khi bạn thực sự cần)

Conda quản lý các dependency không phải Python như CUDA toolkit, cuDNN, và các thư viện C. Dùng nó khi:

- Bạn cần một phiên bản CUDA toolkit cụ thể mà không muốn cài đặt cho toàn hệ thống
- Bạn đang dùng một cluster dùng chung, nơi bạn không thể cài package hệ thống
- Hướng dẫn cài đặt của một thư viện nói "hãy dùng conda"

```bash
# Cài miniconda (không phải bản Anaconda đầy đủ)
curl -LsSf https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o miniconda.sh
bash miniconda.sh -b

conda create -n myproject python=3.12
conda activate myproject

conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
```

Một quy tắc: nếu bạn dùng conda cho một môi trường, hãy dùng conda cho toàn bộ package trong môi trường đó. Trộn `pip install` vào một conda env sẽ gây ra các xung đột dependency rất khó debug.

### Đối với khóa học này: Chiến lược theo từng Phase

Bạn có thể tạo một môi trường duy nhất cho cả khóa học. Đừng làm vậy. Các phase khác nhau cần các dependency khác nhau (đôi khi xung đột nhau).

Chiến lược:

```
ai-engineering-from-scratch/
├── .venv/                    <-- môi trường nhẹ dùng chung cho phase 0-3
├── phases/
│   ├── 04-neural-networks/
│   │   └── .venv/            <-- môi trường PyTorch
│   ├── 05-cnns/
│   │   └── .venv/            <-- cùng môi trường PyTorch (symlink hoặc dùng chung)
│   ├── 08-transformers/
│   │   └── .venv/            <-- có thể cần các phiên bản transformer khác nhau
│   └── 11-llm-apis/
│       └── .venv/            <-- API SDK, không cần torch
```

Script trong `code/env_setup.sh` sẽ tạo môi trường cơ sở cho khóa học này.

## Kiến thức cơ bản về pyproject.toml

Mọi project Python đều nên có một file `pyproject.toml`. Nó thay thế `setup.py`, `setup.cfg`, và `requirements.txt` chỉ trong một file duy nhất.

```toml
[project]
name = "ai-engineering-from-scratch"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "matplotlib>=3.8",
    "jupyter>=1.0",
    "scikit-learn>=1.4",
]

[project.optional-dependencies]
torch = ["torch>=2.3", "torchvision>=0.18"]
llm = ["anthropic>=0.39", "openai>=1.50"]
```

Sau đó cài đặt:

```bash
uv pip install -e ".[torch]"    # base + PyTorch
uv pip install -e ".[llm]"     # base + LLM SDK
uv pip install -e ".[torch,llm]" # tất cả
```

## Lockfile

Một lockfile pin cứng mọi dependency (kể cả các dependency gián tiếp) về đúng phiên bản chính xác. Điều này đảm bảo khả năng tái lập: bất kỳ ai cài đặt từ lockfile đều nhận được chính xác cùng một bộ package.

```bash
# uv tự động tạo uv.lock khi dùng uv add
uv add numpy

# Cách tiếp cận pip-tools
uv pip compile pyproject.toml -o requirements.lock
uv pip install -r requirements.lock
```

Hãy commit lockfile của bạn vào git. Khi ai đó clone repo, họ sẽ cài đặt từ lockfile và nhận được đúng các phiên bản giống hệt nhau.

## Các lỗi thường gặp

### 1. Cài đặt global

```bash
pip install torch  # SAI: cài vào system Python

source .venv/bin/activate
pip install torch  # ĐÚNG: cài vào virtual environment
```

Kiểm tra xem package của bạn đang được cài vào đâu:

```bash
which python       # nên hiển thị .venv/bin/python, không phải /usr/bin/python
which pip           # nên hiển thị .venv/bin/pip
```

### 2. Trộn lẫn pip và conda

```bash
conda create -n myenv python=3.12
conda activate myenv
conda install pytorch -c pytorch
pip install some-other-package   # SAI: có thể phá vỡ dependency tracking của conda
conda install some-other-package # ĐÚNG: để conda quản lý mọi thứ
```

Nếu bắt buộc phải dùng pip bên trong conda (một số package chỉ có trên pip), hãy cài toàn bộ package conda trước, rồi mới cài package pip sau cùng.

### 3. Quên activate

```bash
python train.py           # dùng system Python, thiếu package
source .venv/bin/activate
python train.py           # dùng Python của project, tìm thấy package
```

Shell prompt của bạn nên hiển thị tên môi trường:

```
(.venv) $ python train.py
```

### 4. Commit .venv vào git

```bash
echo ".venv/" >> .gitignore
```

Virtual environment có dung lượng từ 200MB đến 2GB. Chúng chỉ mang tính cục bộ (local), không thể di chuyển giữa các máy. Hãy commit `pyproject.toml` và lockfile thay vào đó.

### 5. Xung đột phiên bản CUDA

```bash
nvidia-smi                # hiển thị phiên bản CUDA của driver (ví dụ: 12.4)
python -c "import torch; print(torch.version.cuda)"  # hiển thị phiên bản CUDA của PyTorch

# Hai phiên bản này phải tương thích với nhau.
# Phiên bản CUDA của PyTorch phải <= phiên bản CUDA của driver.
```

## Thực hành

Chạy script setup để tạo môi trường cho khóa học của bạn:

```bash
bash phases/00-setup-and-tooling/06-python-environments/code/env_setup.sh
```

Lệnh này sẽ tạo một `.venv` tại thư mục gốc của repo với các dependency cốt lõi đã được cài đặt và xác minh.

## Bài tập

1. Chạy `env_setup.sh` và xác minh rằng mọi kiểm tra đều pass
2. Tạo một virtual environment thứ hai, cài một phiên bản numpy khác vào đó, và xác nhận rằng hai môi trường này độc lập với nhau
3. Viết một `pyproject.toml` cho một project cần cả PyTorch lẫn Anthropic SDK
4. Cố tình cài một package ở phạm vi global (không activate venv), quan sát xem nó được cài vào đâu, sau đó gỡ nó ra

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| Virtual environment | "Một venv" | Một thư mục độc lập chứa một Python interpreter và các package, tách biệt khỏi system Python |
| Lockfile | "Dependency đã được pin" | Một file liệt kê mọi package cùng phiên bản chính xác của nó, đảm bảo các lần cài đặt giống hệt nhau trên mọi máy |
| pyproject.toml | "setup.py phiên bản mới" | File cấu hình project Python theo chuẩn, thay thế setup.py/setup.cfg/requirements.txt |
| Transitive dependency | "Một dependency của dependency" | Package B phụ thuộc vào C; nếu bạn cài A mà A phụ thuộc vào B, thì C là một transitive dependency của A |
| CUDA mismatch | "GPU của tôi không hoạt động" | PyTorch được biên dịch cho một phiên bản CUDA khác với phiên bản mà driver GPU của bạn hỗ trợ |
