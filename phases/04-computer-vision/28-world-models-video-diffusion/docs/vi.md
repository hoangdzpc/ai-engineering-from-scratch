# World Models & Video Diffusion

> Một video model dự đoán được vài giây tiếp theo của một cảnh chính là một world simulator. Điều kiện hóa dự đoán đó theo action, bạn có một learned game engine.

**Loại:** Learn + Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 4 Lesson 10 (Diffusion), Phase 4 Lesson 12 (Video Understanding), Phase 4 Lesson 23 (DiT + Rectified Flow)
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Giải thích sự khác biệt giữa một pure video generation model (Sora 2) và một action-conditioned world model (Genie 3, DreamerV3)
- Mô tả một video DiT: spatio-temporal patches, 3D position encoding, joint attention trên các token (T, H, W)
- Truy vết cách một world model gắn vào robotics: VLM lập kế hoạch → video model mô phỏng → inverse dynamics phát ra action
- Chọn giữa Sora 2, Genie 3, Runway GWM-1 Worlds, Wan-Video, và HunyuanVideo cho một use case cụ thể (creative video, interactive sim, autonomous-driving synthesis)

## Vấn đề

Video generation và world modelling đã hội tụ vào năm 2026. Một model có thể tạo ra một phút video mạch lạc, theo một nghĩa nào đó, đã học được cách thế giới vận động: object permanence (tính bền vững của vật thể), trọng lực, quan hệ nhân quả, phong cách. Nếu bạn điều kiện hóa dự đoán đó theo action (đi sang trái, mở cửa), video model trở thành một simulator có thể học được, có khả năng thay thế một game engine, một driving simulator, hoặc một robotics environment.

Mức độ quan trọng ở đây rất cụ thể. Genie 3 tạo ra các environment có thể chơi được từ một ảnh duy nhất. Runway GWM-1 Worlds tổng hợp các cảnh có thể khám phá vô hạn. Sora 2 tạo ra các video dài một phút với âm thanh đồng bộ và vật lý được mô hình hóa. NVIDIA Cosmos-Drive, Wayve Gaia-2, và Tesla DrivingWorld tạo ra video lái xe chân thực cho dữ liệu huấn luyện autonomous-vehicle. Paradigm world-model đang âm thầm tiếp quản sim-to-real cho robotics.

Bài học này là bài "bức tranh lớn" của Phase 4. Nó kết nối image generation, video understanding, và agentic reasoning thành một mẫu hình kiến trúc mà nghiên cứu chủ đạo đang hướng tới.

## Khái niệm

### Ba nhóm world-modelling

```mermaid
flowchart LR
    subgraph GEN["Pure video generation"]
        G1["Text / image prompt"] --> G2["Video DiT"] --> G3["Video frames"]
    end
    subgraph ACTION["Action-conditioned world model"]
        A1["Past frames + action"] --> A2["Latent-action video DiT"] --> A3["Next frames"]
        A3 --> A1
    end
    subgraph RL["World models for RL (DreamerV3)"]
        R1["State + action"] --> R2["Latent transition model"] --> R3["Next latent + reward"]
        R3 --> R1
    end

    style GEN fill:#dbeafe,stroke:#2563eb
    style ACTION fill:#fef3c7,stroke:#d97706
    style RL fill:#dcfce7,stroke:#16a34a
```

- **Sora 2** là pure video generation được điều kiện hóa theo prompt. Không có action interface. Bạn không thể "lái" nó giữa chừng rollout.
- **Genie 3**, **GWM-1 Worlds**, **Mirage / Magica** là các action-conditioned world model. Suy luận latent action từ video quan sát được, sau đó điều kiện hóa dự đoán frame tương lai theo action. Có tính tương tác, bạn nhấn phím hoặc di chuyển camera và cảnh phản hồi lại.
- **DreamerV3** và họ world-model RL cổ điển dự đoán trong không gian latent với điều kiện hóa action tường minh, được huấn luyện trên một tín hiệu reward. Ít mang tính hình ảnh hơn, hữu ích hơn cho sample-efficient RL.

### Kiến trúc Video DiT

```
Video latent:          (C, T, H, W)
Patchify (spatial):    grid of P_h x P_w patches per frame
Patchify (temporal):   group P_t frames into a temporal patch
Resulting tokens:      (T / P_t) * (H / P_h) * (W / P_w) tokens
```

Positional encoding là 3D: một rotary hoặc learned embedding cho mỗi tọa độ (t, h, w). Attention có thể là:

- **Full joint**, tất cả token attend đến tất cả token. O(N^2) với N token. Bất khả thi với video dài.
- **Divided**, luân phiên temporal attention (cùng vị trí spatial, xuyên suốt thời gian: `(H*W) * T^2`) và spatial attention (cùng timestep, xuyên suốt không gian: `T * (H*W)^2`). Được TimeSformer và hầu hết video DiT sử dụng.
- **Window**, các window cục bộ trong (t, h, w). Được Video Swin sử dụng.

Mọi video diffusion model năm 2026 đều dùng một trong ba pattern này cộng với AdaLN conditioning (Lesson 23) và rectified flow.

### Điều kiện hóa theo action: latent action model

Genie học một **latent action** cho mỗi frame bằng cách dự đoán một cách phân biệt (discriminatively) action giữa một cặp frame liên tiếp. Decoder của model sau đó điều kiện hóa theo latent action được suy luận, chứ không phải theo phím bấm tường minh. Tại thời điểm inference, người dùng có thể chỉ định một latent action (hoặc lấy mẫu một cái từ một prior mới) và model tạo ra frame tiếp theo nhất quán với action đó.

Sora bỏ qua hoàn toàn action interface. Decoder của nó dự đoán các spacetime token tiếp theo từ các spacetime token trong quá khứ. Prompt điều kiện hóa điểm bắt đầu; không có gì lái nó giữa chừng quá trình tạo sinh.

### Tính hợp lý vật lý (Physical plausibility)

Bản phát hành Sora 2 năm 2026 quảng bá rõ ràng về **physical plausibility**: trọng lượng, cân bằng, object permanence, quan hệ nhân quả. Được đo bằng điểm plausibility do đội ngũ chấm thủ công; model cải thiện rõ rệt ở các tình huống vật thể rơi, nhân vật va chạm, và các thất bại có chủ đích (một cú nhảy hụt) so với Sora 1.

Plausibility vẫn là failure mode chủ đạo. Các video 2024-2025 về người ăn mì spaghetti hoặc uống nước từ cốc đã bộc lộ việc model thiếu một biểu diễn vật thể bền vững (persistent object representation). Các model 2026 (Sora 2, Runway Gen-5, HunyuanVideo) giảm bớt nhưng không loại bỏ hoàn toàn những vấn đề này.

### World model cho lái xe tự động

Các driving world model tạo ra các cảnh đường xá chân thực được điều kiện hóa theo quỹ đạo, bounding box, hoặc bản đồ điều hướng. Cách sử dụng:

- **Cosmos-Drive-Dreams** (NVIDIA), tạo ra hàng phút video lái xe cho huấn luyện RL.
- **Gaia-2** (Wayve), tổng hợp cảnh được điều kiện hóa theo quỹ đạo để đánh giá policy.
- **DrivingWorld** (Tesla), mô phỏng nhiều điều kiện thời tiết, thời điểm trong ngày, tình trạng giao thông khác nhau.
- **Vista** (ByteDance), tổng hợp cảnh lái xe mang tính phản ứng (reactive).

Chúng thay thế việc thu thập dữ liệu thực tế tốn kém cho các corner case, người đi bộ băng qua đường ban đêm, giao lộ đóng băng, các loại xe bất thường, những trường hợp mà nếu không có chúng sẽ cần hàng triệu dặm lái xe thực tế.

### Stack robotics: VLM + video model + inverse dynamics

Vòng lặp robotics gồm ba thành phần đang nổi lên:

1. **VLM** phân tích mục tiêu ("nhặt cái cốc đỏ"), lập kế hoạch một chuỗi action cấp cao.
2. **Video generation model** mô phỏng việc thực thi mỗi action sẽ trông như thế nào, dự đoán các quan sát N frame về sau.
3. **Inverse dynamics model** trích xuất các lệnh điều khiển động cơ cụ thể sẽ tạo ra những quan sát đó.

Điều này thay thế reward shaping và RL tốn nhiều mẫu. World model đảm nhiệm phần "tưởng tượng"; inverse dynamics khép kín vòng lặp ở khâu truyền động (actuation). Genie Envisioner là một hiện thân của cấu trúc này; nhiều nhóm nghiên cứu đang hội tụ về cấu trúc đó.

### Đánh giá

- **Chất lượng hình ảnh**, FVD (Fréchet Video Distance), user studies.
- **Mức độ khớp với prompt**, CLIPScore theo từng frame, đánh giá kiểu VQA.
- **Tính hợp lý vật lý**, chấm thủ công trên một bộ benchmark (benchmark nội bộ của Sora 2, VBench).
- **Khả năng điều khiển** (đối với interactive world model), tính nhất quán action → observation; bạn có thể quay lại một trạng thái trước đó không?

### Bức tranh model năm 2026

| Model | Công dụng | Tham số | Đầu ra | Giấy phép |
|-------|-----|------------|--------|---------|
| Sora 2 | text-to-video, audio | - | 1-min 1080p + audio | Chỉ qua API |
| Runway Gen-5 | text/image-to-video | - | Clip 10s | API |
| Runway GWM-1 Worlds | interactive world | - | Rollout 3D vô hạn | API |
| Genie 3 | interactive world từ ảnh | 11B+ | Frame chơi được | research preview |
| Wan-Video 2.1 | open text-to-video | 14B | Clip chất lượng cao | phi thương mại |
| HunyuanVideo | open text-to-video | 13B | Clip 10s | permissive |
| Cosmos / Cosmos-Drive | mô phỏng lái xe tự động | 7-14B | Cảnh lái xe | NVIDIA open |
| Magica / Mirage 2 | AI-native game engine | - | Thế giới có thể chỉnh sửa | product |

## Build It

### Bước 1: 3D patchify cho video

```python
import torch
import torch.nn as nn


class VideoPatch3D(nn.Module):
    def __init__(self, in_channels=4, dim=64, patch_t=2, patch_h=2, patch_w=2):
        super().__init__()
        self.proj = nn.Conv3d(
            in_channels, dim,
            kernel_size=(patch_t, patch_h, patch_w),
            stride=(patch_t, patch_h, patch_w),
        )
        self.patch_t = patch_t
        self.patch_h = patch_h
        self.patch_w = patch_w

    def forward(self, x):
        # x: (N, C, T, H, W)
        x = self.proj(x)
        n, c, t, h, w = x.shape
        tokens = x.reshape(n, c, t * h * w).transpose(1, 2)
        return tokens, (t, h, w)
```

Một conv 3D với stride bằng kernel đóng vai trò là bộ patchifier spatio-temporal. `(T, H, W) -> (T/2, H/2, W/2)` grid của các token.

### Bước 2: 3D rotary position encoding

Rotary Position Embeddings (RoPE) được áp dụng riêng biệt trên các trục `t`, `h`, `w`:

```python
def rope_3d(tokens, t_dim, h_dim, w_dim, grid):
    """
    tokens: (N, T*H*W, D)
    grid: (T, H, W) sizes
    t_dim + h_dim + w_dim == D
    """
    T, H, W = grid
    n, seq, d = tokens.shape
    if t_dim + h_dim + w_dim != d:
        raise ValueError(f"t_dim+h_dim+w_dim ({t_dim}+{h_dim}+{w_dim}) must equal D={d}")
    assert seq == T * H * W
    t_idx = torch.arange(T, device=tokens.device).repeat_interleave(H * W)
    h_idx = torch.arange(H, device=tokens.device).repeat_interleave(W).repeat(T)
    w_idx = torch.arange(W, device=tokens.device).repeat(T * H)
    # Simplified: just scale channels by frequencies. Real RoPE rotates pairs.
    freqs_t = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(t_dim // 2, device=tokens.device) / (t_dim // 2))
    freqs_h = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(h_dim // 2, device=tokens.device) / (h_dim // 2))
    freqs_w = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(w_dim // 2, device=tokens.device) / (w_dim // 2))
    emb_t = torch.cat([torch.sin(t_idx[:, None] * freqs_t), torch.cos(t_idx[:, None] * freqs_t)], dim=-1)
    emb_h = torch.cat([torch.sin(h_idx[:, None] * freqs_h), torch.cos(h_idx[:, None] * freqs_h)], dim=-1)
    emb_w = torch.cat([torch.sin(w_idx[:, None] * freqs_w), torch.cos(w_idx[:, None] * freqs_w)], dim=-1)
    return tokens + torch.cat([emb_t, emb_h, emb_w], dim=-1)
```

Dạng cộng (additive) đơn giản hóa. RoPE thực sự xoay các cặp channel; thông tin vị trí là như nhau.

### Bước 3: Divided attention block

```python
class DividedAttentionBlock(nn.Module):
    def __init__(self, dim=64, heads=2):
        super().__init__()
        self.time_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.space_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ln3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, grid):
        T, H, W = grid
        n, seq, d = x.shape
        # time attention: same (h, w), across t
        xt = x.view(n, T, H * W, d).permute(0, 2, 1, 3).reshape(n * H * W, T, d)
        a, _ = self.time_attn(self.ln1(xt), self.ln1(xt), self.ln1(xt), need_weights=False)
        xt = (xt + a).reshape(n, H * W, T, d).permute(0, 2, 1, 3).reshape(n, seq, d)
        # space attention: same t, across (h, w)
        xs = xt.view(n, T, H * W, d).reshape(n * T, H * W, d)
        a, _ = self.space_attn(self.ln2(xs), self.ln2(xs), self.ln2(xs), need_weights=False)
        xs = (xs + a).reshape(n, T, H * W, d).reshape(n, seq, d)
        xs = xs + self.mlp(self.ln3(xs))
        return xs
```

Time attention attend trong phạm vi mỗi vị trí spatial xuyên suốt thời gian; space attention attend trong phạm vi mỗi frame xuyên suốt các vị trí. Hai phép toán O(T^2 + (HW)^2) thay vì một phép toán O((THW)^2). Đây là cốt lõi của TimeSformer và mọi video DiT hiện đại.

### Bước 4: Ghép thành một video DiT nhỏ

```python
class TinyVideoDiT(nn.Module):
    def __init__(self, in_channels=4, dim=64, depth=2, heads=2):
        super().__init__()
        self.patch = VideoPatch3D(in_channels=in_channels, dim=dim, patch_t=2, patch_h=2, patch_w=2)
        self.blocks = nn.ModuleList([DividedAttentionBlock(dim, heads) for _ in range(depth)])
        self.out = nn.Linear(dim, in_channels * 2 * 2 * 2)

    def forward(self, x):
        tokens, grid = self.patch(x)
        for blk in self.blocks:
            tokens = blk(tokens, grid)
        return self.out(tokens), grid
```

Không phải một video generator thực sự hoạt động; đây là một bản demo cấu trúc để cho thấy mọi mảnh ghép đều đúng shape.

### Bước 5: Kiểm tra shape

```python
vid = torch.randn(1, 4, 8, 16, 16)  # (N, C, T, H, W)
model = TinyVideoDiT()
out, grid = model(vid)
print(f"input  {tuple(vid.shape)}")
print(f"tokens grid {grid}")
print(f"output {tuple(out.shape)}")
```

Kỳ vọng `grid = (4, 8, 8)` và `out = (1, 256, 32)` sau khi patch; head sau đó chiếu (project) thành các patch spatio-temporal theo từng token, sẵn sàng để un-patchify trở lại thành video.

## Use It

Các cách tiếp cận truy cập sản xuất cho năm 2026:

- **Sora 2 API** (OpenAI), text-to-video, âm thanh đồng bộ. Giá cao cấp.
- **Runway Gen-5 / GWM-1** (Runway), image-to-video, các world tương tác.
- **Wan-Video 2.1 / HunyuanVideo**, open-source, tự host.
- **Cosmos / Cosmos-Drive** (NVIDIA), mô phỏng lái xe, open weights.
- **Genie 3**, research preview, cần xin quyền truy cập.

Để xây dựng một demo interactive world-model: bắt đầu với Wan-Video vì chất lượng, sau đó xếp thêm một latent-action adapter để tạo tính tương tác. Để mô phỏng lái xe tự động: Cosmos-Drive là điểm tham chiếu open của năm 2026.

Đối với robotics, stack thực tế đang được dùng:

1. Mục tiêu bằng ngôn ngữ -> VLM (Qwen3-VL) -> kế hoạch cấp cao.
2. Kế hoạch -> latent-action video model -> rollout tưởng tượng.
3. Rollout -> inverse dynamics model -> action cấp thấp.
4. Action được thực thi -> quan sát được đưa ngược lại bước 1.

## Ship It

Bài học này tạo ra:

- `outputs/prompt-video-model-picker.md`, chọn giữa Sora 2 / Runway / Wan / HunyuanVideo / Cosmos dựa trên task, giấy phép, và độ trễ.
- `outputs/skill-physical-plausibility-checks.md`, một skill định nghĩa các kiểm tra tự động (object permanence, trọng lực, tính liên tục) để chạy trên bất kỳ video được tạo nào trước khi đưa vào sản xuất.

## Bài tập

1. **(Dễ)** Tính số lượng token cho một video 360p dài 5 giây với patch-t=2, patch-h=8, patch-w=8. Suy luận về mức tiêu thụ bộ nhớ cho attention ở kích thước này.
2. **(Trung bình)** Thay divided attention block ở trên bằng một full joint attention block và đo shape cùng số lượng tham số. Giải thích tại sao divided attention là cần thiết đối với các video model thực tế.
3. **(Khó)** Xây dựng một minimal latent-action video model: lấy một dataset gồm các bộ ba (frame_t, action_t, frame_{t+1}) (bất kỳ game 2D đơn giản nào), huấn luyện một video DiT nhỏ được điều kiện hóa theo action embedding, và chứng minh rằng các action khác nhau tạo ra các frame tiếp theo khác nhau.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| World model | "Simulator đã học" | Một model dự đoán quan sát tương lai dựa trên state và action |
| Video DiT | "Spacetime transformer" | Diffusion transformer với 3D patchification và divided attention |
| Latent action | "Điều khiển được suy luận" | Latent action rời rạc hoặc liên tục được suy luận từ các cặp frame; dùng để điều kiện hóa việc tạo frame tiếp theo |
| Divided attention | "Thời gian rồi đến không gian" | Hai phép attention trong mỗi block, xuyên suốt thời gian rồi xuyên suốt không gian, để giữ O(N^2) trong tầm kiểm soát |
| Object permanence | "Vật thể vẫn tồn tại thực" | Thuộc tính của cảnh mà video model phải học được; failure mode kinh điển với thức ăn, đồ thủy tinh |
| FVD | "Fréchet Video Distance" | Tương đương video của FID; metric chất lượng hình ảnh chính |
| Inverse dynamics model | "Quan sát thành action" | Cho (state, next state), xuất ra action nối liền chúng; khép kín vòng lặp robotics |
| Cosmos-Drive | "Sim lái xe của NVIDIA" | Open-weights world model lái xe tự động cho RL và đánh giá |

## Đọc thêm

- [Sora technical report (OpenAI)](https://openai.com/index/video-generation-models-as-world-simulators/)
- [Genie: Generative Interactive Environments (Bruce et al., 2024)](https://arxiv.org/abs/2402.15391), latent action world model
- [TimeSformer (Bertasius et al., 2021)](https://arxiv.org/abs/2102.05095), divided attention cho video transformer
- [DreamerV3 (Hafner et al., 2023)](https://arxiv.org/abs/2301.04104), world model cho RL
- [Cosmos-Drive-Dreams (NVIDIA, 2025)](https://research.nvidia.com/labs/toronto-ai/cosmos-drive-dreams/), driving world model
- [Top 10 Video Generation Models 2026 (DataCamp)](https://www.datacamp.com/blog/top-video-generation-models)
- [From Video Generation to World Model, survey repo](https://github.com/ziqihuangg/Awesome-From-Video-Generation-to-World-Model/)
