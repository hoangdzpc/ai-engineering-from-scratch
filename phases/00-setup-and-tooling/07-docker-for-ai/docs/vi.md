# Docker for AI (Docker cho AI)

> Container biến câu "works on my machine" (chạy được trên máy tôi) thành chuyện của quá khứ.

**Type:** Build
**Languages:** Docker
**Prerequisites:** Phase 0, Lessons 01 and 03
**Time:** ~60 phút

## Learning Objectives

- Build một Docker image hỗ trợ GPU với CUDA, PyTorch, và các thư viện AI từ một Dockerfile
- Mount thư mục trên host thành volume để giữ nguyên model, dataset, và code qua các lần rebuild container
- Cấu hình NVIDIA Container Toolkit để expose GPU vào bên trong container
- Orchestrate các ứng dụng AI nhiều service (inference server + vector database) bằng Docker Compose

## The Problem

Bạn train một model trên laptop với PyTorch 2.3, CUDA 12.4, và Python 3.12. Đồng nghiệp của bạn dùng PyTorch 2.1, CUDA 11.8, và Python 3.10. Model của bạn crash trên máy họ. Dockerfile của bạn thì chạy được trên cả hai máy.

Các dự án AI là cơn ác mộng về dependency. Một stack điển hình bao gồm Python, PyTorch, CUDA driver, cuDNN, các thư viện C ở mức hệ thống, và các package chuyên biệt như flash-attn cần đúng phiên bản compiler. Docker đóng gói tất cả những thứ này vào một image duy nhất, chạy giống hệt nhau ở mọi nơi.

## The Concept

Docker gói code, runtime, thư viện, và các công cụ hệ thống của bạn vào một đơn vị cô lập gọi là container. Hãy hình dung nó như một máy ảo (virtual machine) nhẹ, chỉ khác là nó dùng chung kernel của hệ điều hành host thay vì chạy kernel riêng, nên nó khởi động trong vài giây thay vì vài phút.

```mermaid
graph TD
    subgraph without["Without Docker"]
        A1["Your machine<br/>Python 3.12<br/>CUDA 12.4<br/>PyTorch 2.3"] -->|crashes| X1["???"]
        A2["Their machine<br/>Python 3.10<br/>CUDA 11.8<br/>PyTorch 2.1"] -->|crashes| X2["???"]
        A3["Server<br/>Python 3.11<br/>CUDA 12.1<br/>PyTorch 2.2"] -->|crashes| X3["???"]
    end

    subgraph with_docker["With Docker — Same image everywhere"]
        B1["Your machine<br/>Python 3.12 | CUDA 12.4<br/>PyTorch 2.3 | Your code"]
        B2["Their machine<br/>Python 3.12 | CUDA 12.4<br/>PyTorch 2.3 | Your code"]
        B3["Server<br/>Python 3.12 | CUDA 12.4<br/>PyTorch 2.3 | Your code"]
    end
```

### Vì sao dự án AI cần Docker hơn hầu hết dự án khác

1. **GPU driver rất dễ vỡ.** Code viết cho CUDA 12.4 không chạy được trên CUDA 11.8. Docker cô lập CUDA toolkit bên trong container, trong khi vẫn dùng chung GPU driver của host thông qua NVIDIA Container Toolkit.

2. **Model weight rất nặng.** Một model 7B tham số nặng 14 GB ở fp16. Bạn không muốn phải tải lại nó mỗi lần rebuild. Docker volume cho phép bạn mount một thư mục models từ host vào.

3. **Kiến trúc nhiều service là chuyện bình thường.** Một ứng dụng AI thực tế không chỉ là một script Python. Nó là một inference server, một vector database cho RAG, có khi thêm cả một web frontend. Docker Compose orchestrate tất cả những thứ này chỉ bằng một lệnh.

### Từ vựng cốt lõi

| Term | What it means |
|------|---------------|
| Image | Một template chỉ đọc (read-only). Là "công thức" của bạn. Được build từ một Dockerfile. |
| Container | Một instance đang chạy của một image. Là "căn bếp" của bạn. |
| Dockerfile | Các chỉ dẫn để build một image. Từng layer một. |
| Volume | Bộ nhớ lưu trữ bền vững (persistent), tồn tại qua các lần container restart. |
| docker-compose | Một công cụ để định nghĩa ứng dụng nhiều container bằng YAML. |

### Các pattern container phổ biến trong AI

```
Dev Container
  Full toolkit. Editor support. Jupyter. Debugging tools.
  Used during development and experimentation.

Training Container
  Minimal. Just the training script and dependencies.
  Runs on GPU clusters. No editor, no Jupyter.

Inference Container
  Optimized for serving. Small image. Fast cold start.
  Runs behind a load balancer in production.
```

## Build It

### Step 1: Cài đặt Docker

```bash
# macOS
brew install --cask docker
open /Applications/Docker.app

# Ubuntu
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
# Log out and back in for group change to take effect
```

Kiểm tra:

```bash
docker --version
docker run hello-world
```

### Step 2: Cài đặt NVIDIA Container Toolkit (Linux có GPU NVIDIA)

Bước này cho phép Docker container truy cập GPU của bạn. Người dùng macOS và Windows (WSL2) có thể bỏ qua bước này; Docker Desktop xử lý GPU passthrough theo cách khác trên các nền tảng đó.

```bash
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Kiểm tra khả năng truy cập GPU bên trong container:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Nếu bạn thấy thông tin GPU của mình hiện ra, nghĩa là toolkit đang hoạt động.

### Step 3: Hiểu về base image

Chọn đúng base image sẽ giúp bạn tiết kiệm hàng giờ debug.

```
nvidia/cuda:12.4.1-devel-ubuntu22.04
  Full CUDA toolkit. Compilers included.
  Use for: building packages that need nvcc (flash-attn, bitsandbytes)
  Size: ~4 GB

nvidia/cuda:12.4.1-runtime-ubuntu22.04
  CUDA runtime only. No compilers.
  Use for: running pre-built code
  Size: ~1.5 GB

pytorch/pytorch:2.3.1-cuda12.4-cudnn9-runtime
  PyTorch pre-installed on top of CUDA.
  Use for: skipping the PyTorch install step
  Size: ~6 GB

python:3.12-slim
  No CUDA. CPU only.
  Use for: inference on CPU, lightweight tools
  Size: ~150 MB
```

### Step 4: Viết một Dockerfile cho môi trường phát triển AI

Đây là Dockerfile trong `code/Dockerfile`. Cùng đi qua từng phần:

```dockerfile
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    python3-pip \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

RUN python -m pip install --no-cache-dir \
    torch==2.3.1 \
    torchvision==0.18.1 \
    torchaudio==2.3.1 \
    --index-url https://download.pytorch.org/whl/cu124

RUN python -m pip install --no-cache-dir \
    numpy \
    pandas \
    scikit-learn \
    matplotlib \
    jupyter \
    transformers \
    datasets \
    accelerate \
    safetensors

WORKDIR /workspace

VOLUME ["/workspace", "/models"]

EXPOSE 8888

CMD ["python"]
```

Build nó:

```bash
docker build -t ai-dev -f phases/00-setup-and-tooling/07-docker-for-ai/code/Dockerfile .
```

Lần đầu tiên sẽ mất một lúc (do phải tải CUDA base image + PyTorch). Các lần build sau sẽ dùng lại layer đã cache.

Chạy nó:

```bash
docker run --rm -it --gpus all \
    -v $(pwd):/workspace \
    -v ~/models:/models \
    ai-dev python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

Chạy Jupyter bên trong container:

```bash
docker run --rm -it --gpus all \
    -v $(pwd):/workspace \
    -v ~/models:/models \
    -p 8888:8888 \
    ai-dev jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

### Step 5: Mount volume cho data và model

Mount volume có vai trò then chốt trong công việc AI. Không có nó, model 14 GB bạn tải về sẽ biến mất khi container dừng.

```bash
# Mount your code
-v $(pwd):/workspace

# Mount a shared models directory
-v ~/models:/models

# Mount datasets
-v ~/datasets:/data
```

Bên trong training script, load model từ đường dẫn đã mount:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("/models/llama-7b")
```

Model nằm trên filesystem của host. Bạn có thể rebuild container thoải mái bao nhiêu lần tùy ý mà không phải tải lại.

### Step 6: Docker Compose cho ứng dụng AI nhiều service

Một ứng dụng RAG thực tế cần một inference server và một vector database. Docker Compose chạy cả hai chỉ bằng một lệnh.

Xem `code/docker-compose.yml`:

```yaml
services:
  ai-dev:
    build:
      context: .
      dockerfile: Dockerfile
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    volumes:
      - ../../../:/workspace
      - ~/models:/models
      - ~/datasets:/data
    ports:
      - "8888:8888"
    stdin_open: true
    tty: true
    command: jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root

  qdrant:
    image: qdrant/qdrant:v1.12.5
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  qdrant_data:
```

Khởi động toàn bộ hệ thống:

```bash
cd phases/00-setup-and-tooling/07-docker-for-ai/code
docker compose up -d
```

Giờ đây, container dev AI của bạn có thể truy cập vector database tại `http://qdrant:6333` thông qua tên service. Docker Compose tự động tạo một network dùng chung.

Kiểm tra kết nối từ bên trong container AI:

```python
from qdrant_client import QdrantClient

client = QdrantClient(host="qdrant", port=6333)
print(client.get_collections())
```

Dừng toàn bộ hệ thống:

```bash
docker compose down
```

Thêm `-v` để đồng thời xóa luôn volume của qdrant:

```bash
docker compose down -v
```

### Step 7: Các lệnh Docker hữu ích cho công việc AI

```bash
# List running containers
docker ps

# List all images and their sizes
docker images

# Remove unused images (reclaim disk space)
docker system prune -a

# Check GPU usage inside a running container
docker exec -it <container_id> nvidia-smi

# Copy a file from container to host
docker cp <container_id>:/workspace/results.csv ./results.csv

# View container logs
docker logs -f <container_id>
```

## Use It

Giờ bạn đã có một môi trường phát triển AI có thể tái lập (reproducible). Trong suốt phần còn lại của khóa học:

- Dùng `docker compose up` để khởi động môi trường dev và vector database cùng lúc
- Mount code, model, và data của bạn thành volume để không mất gì giữa các lần rebuild
- Khi một bài học yêu cầu thêm package Python mới, hãy thêm nó vào Dockerfile rồi rebuild
- Chia sẻ Dockerfile của bạn với đồng đội. Họ sẽ có được đúng môi trường y hệt.

### Không có GPU?

Bỏ flag `--gpus all` và block deploy của NVIDIA. Container vẫn hoạt động bình thường cho các bài học chạy trên CPU. PyTorch sẽ tự phát hiện việc không có CUDA và tự động chuyển sang chạy trên CPU.

## Exercises

1. Build Dockerfile và chạy `python -c "import torch; print(torch.__version__)"` bên trong container
2. Khởi động stack docker-compose và xác nhận Qdrant có thể truy cập được từ container AI tại `http://qdrant:6333/collections`
3. Thêm `flask` vào Dockerfile, rebuild, rồi chạy một API server đơn giản trên port 5000. Map port bằng `-p 5000:5000`
4. Đo kích thước image bằng `docker images`. Thử đổi base image từ `devel` sang `runtime` và so sánh kích thước

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| Container | "Lightweight VM" | Một process cô lập dùng chung kernel của host, có filesystem và network riêng |
| Image layer | "Cached step" | Mỗi chỉ dẫn trong Dockerfile tạo ra một layer. Layer nào không đổi sẽ được cache, nên việc rebuild diễn ra nhanh. |
| NVIDIA Container Toolkit | "GPU in Docker" | Một runtime hook expose GPU của host vào container thông qua flag `--gpus` |
| Volume mount | "Shared folder" | Một thư mục trên host được map vào bên trong container. Thay đổi vẫn tồn tại sau khi container dừng. |
| Base image | "Starting point" | Image được khai báo trong `FROM` mà Dockerfile của bạn build dựa trên đó. Quyết định những gì được cài sẵn. |
