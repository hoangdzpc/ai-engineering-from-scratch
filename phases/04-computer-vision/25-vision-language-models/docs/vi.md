# Vision-Language Models, Mẫu hình ViT-MLP-LLM

> Một vision encoder chuyển một ảnh thành các token. Một MLP projector ánh xạ các token đó vào embedding space của LLM. Một language model lo phần còn lại. Mẫu hình đó, ViT-MLP-LLM, chính là kiến trúc nền của mọi VLM sản xuất năm 2026.

**Loại:** Learn + Use
**Ngôn ngữ:** Python
**Kiến thức cần có trước:** Phase 4 Lesson 14 (ViT), Phase 4 Lesson 18 (CLIP), Phase 7 Lesson 02 (Self-Attention)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Trình bày được kiến trúc ViT-MLP-LLM và giải thích được từng thành phần trong ba thành phần đó đóng góp gì
- So sánh Qwen3-VL, InternVL3.5, LLaVA-Next, và GLM-4.6V về số tham số, độ dài context, và hiệu năng benchmark
- Giải thích DeepStack: vì sao đặc trưng ViT đa cấp (multi-level) lại giúp siết chặt alignment giữa vision và language tốt hơn so với chỉ dùng đặc trưng ở layer cuối cùng
- Đo hallucination của VLM trong production bằng Cross-Modal Error Rate (CMER) và hành động dựa trên tín hiệu đó

## Vấn đề

CLIP (Phase 4 Lesson 18) cho bạn một embedding space chung cho ảnh và văn bản, đủ để làm zero-shot classification và retrieval. Nhưng nó không thể trả lời câu hỏi "có bao nhiêu xe màu đỏ trong ảnh này?" vì CLIP không sinh văn bản, nó chỉ chấm điểm độ tương đồng.

Vision-Language Models (VLM), Qwen3-VL, InternVL3.5, LLaVA-Next, GLM-4.6V, gắn một image encoder thuộc họ CLIP vào một language model đầy đủ. Model nhìn thấy một ảnh cộng với một câu hỏi rồi sinh ra câu trả lời. Vào năm 2026, các VLM mã nguồn mở đã sánh ngang hoặc vượt qua GPT-5 và Gemini-2.5-Pro trên các benchmark đa phương thức (MMMU, MMBench, DocVQA, ChartQA, MathVista, OSWorld).

Bộ ba thành phần (ViT, projector, LLM) là chuẩn chung. Sự khác biệt giữa các model nằm ở việc dùng ViT nào, projector nào, LLM nào, dữ liệu huấn luyện, và công thức alignment. Một khi đã hiểu mẫu hình này, việc thay thế bất kỳ thành phần nào cũng chỉ là việc cơ học.

## Khái niệm

### Kiến trúc ViT-MLP-LLM

```mermaid
flowchart LR
    IMG["Image<br/>(H x W x 3)"] --> ViT["Vision encoder<br/>(ViT, CLIP-L,<br/>SigLIP, DINOv3)"]
    ViT --> FEATS["Image tokens<br/>(N, d_vit)"]
    FEATS --> PROJ["Projector<br/>(2-4 layer MLP<br/>or Q-former)"]
    PROJ --> VTOK["Image tokens<br/>in LLM space<br/>(N, d_llm)"]
    TXT["Text prompt"] --> TOK["LLM tokenizer"]
    TOK --> TTOK["Text tokens<br/>(M, d_llm)"]
    VTOK --> CONCAT["Interleave<br/>or concat"]
    TTOK --> CONCAT
    CONCAT --> LLM["Decoder LLM<br/>(Qwen3, LLaMA, etc.)"]
    LLM --> OUT["Text answer"]

    style ViT fill:#dbeafe,stroke:#2563eb
    style PROJ fill:#fef3c7,stroke:#d97706
    style LLM fill:#dcfce7,stroke:#16a34a
```

1. **Vision encoder**, một ViT đã pretrained (CLIP-L/14, SigLIP, DINOv3, hoặc một biến thể được fine-tune). Sinh ra các patch token.
2. **Projector**, một module nhỏ (MLP 2-4 layer, hoặc một Q-former) ánh xạ vision token vào chiều embedding của LLM. Đây là nơi phần lớn việc fine-tuning diễn ra.
3. **LLM**, một language model kiểu decoder-only (Qwen3, Llama, Mistral, GLM, InternLM). Đọc tuần tự các token vision + text, rồi sinh văn bản.

Cả ba thành phần đều có thể huấn luyện được về mặt nguyên tắc. Trong thực tế, vision encoder và LLM phần lớn được giữ đóng băng (frozen) trong khi projector được huấn luyện, một khối tín hiệu vài tỷ tham số với chi phí rẻ.

### DeepStack

Cách project thông thường chỉ dùng đặc trưng ở layer cuối cùng của ViT. DeepStack (Qwen3-VL) lấy mẫu đặc trưng từ nhiều độ sâu khác nhau của ViT rồi xếp chồng chúng lại. Các layer sâu hơn mang ngữ nghĩa cấp cao; các layer nông hơn mang thông tin không gian và kết cấu chi tiết. Đưa cả hai loại này vào LLM giúp thu hẹp khoảng cách giữa "ảnh chứa gì" (ngữ nghĩa) và "ở đúng vị trí nào" (spatial grounding).

### Ba giai đoạn huấn luyện

Các VLM hiện đại được huấn luyện theo từng giai đoạn:

1. **Alignment**, đóng băng ViT và LLM. Chỉ huấn luyện projector trên các cặp ảnh-caption. Dạy cho projector cách ánh xạ vision space sang language space.
2. **Pre-training**, mở đóng băng toàn bộ. Huấn luyện trên dữ liệu ảnh-văn bản xen kẽ ở quy mô lớn (hơn 500 triệu cặp). Xây dựng kiến thức thị giác của model.
3. **Instruction tuning**, fine-tune trên các bộ ba (ảnh, câu hỏi, câu trả lời) đã được tuyển chọn. Dạy hành vi hội thoại và các định dạng tác vụ. Đây chính là bước biến một "LM biết nhìn" thành một trợ lý dùng được.

Hầu hết các lần fine-tune bằng LoRA đều nhắm vào giai đoạn 3 với một tập dữ liệu gán nhãn nhỏ.

### So sánh các họ model (đầu năm 2026)

| Model | Params | Vision encoder | LLM | Context | Strengths |
|-------|--------|----------------|-----|---------|-----------|
| Qwen3-VL-235B-A22B (MoE) | 235B (22B active) | custom ViT + DeepStack | Qwen3 | 256K | General SOTA, GUI agent |
| Qwen3-VL-30B-A3B (MoE) | 30B (3B active) | custom ViT + DeepStack | Qwen3 | 256K | Smaller MoE alternative |
| Qwen3-VL-8B (dense) | 8B | custom ViT | Qwen3 | 128K | Production dense default |
| InternVL3.5-38B | 38B | InternViT-6B | Qwen3 + GPT-OSS | 128K | Strong MMBench / MMVet |
| InternVL3.5-241B-A28B | 241B (28B active) | InternViT-6B | Qwen3 | 128K | Competitive with GPT-4o |
| LLaVA-Next 72B | 72B | SigLIP | Llama-3 | 32K | Open, easy to fine-tune |
| GLM-4.6V | ~70B | custom | GLM | 64K | Open-source, strong OCR |
| MiniCPM-V-2.6 | 8B | SigLIP | MiniCPM | 32K | Edge-friendly |

### Visual agents

Qwen3-VL-235B đạt hiệu năng thuộc top đầu thế giới trên OSWorld, một benchmark cho **visual agent**, tức là các agent thao tác GUI (desktop, mobile, web). Model nhìn thấy một screenshot, hiểu giao diện, và sinh ra các hành động (click, gõ chữ, cuộn). Kết hợp với các tool, nó khép kín được vòng lặp cho các tác vụ desktop thông thường. Đây chính là thứ chạy phía sau hầu hết các demo "AI PC" năm 2026.

### Năng lực agentic + các biến thể RoPE

Các VLM cần biết **khi nào** một frame xuất hiện trong video. Qwen3-VL đã tiến hóa từ T-RoPE (temporal rotary position embeddings) sang **căn chỉnh thời gian dựa trên văn bản** (text-based time alignment), tức là các token văn bản timestamp tường minh được xen kẽ với các frame video. Model nhìn thấy "`<timestamp 00:32>` frame, prompt" và có thể suy luận về các quan hệ thời gian.

### Vấn đề alignment

12% các cặp ảnh-văn bản trong một dataset thu thập từ web chứa mô tả không được grounded đầy đủ vào ảnh. Một VLM được huấn luyện trên dữ liệu này sẽ âm thầm học cách hallucinate, tức là bịa đặt vật thể, đọc sai con số, tưởng tượng ra các mối quan hệ không có thật. Trong production, đây là chế độ lỗi phổ biến nhất.

Skywork.ai đã giới thiệu **Cross-Modal Error Rate (CMER)** để theo dõi vấn đề này:

```
CMER = tỷ lệ các output mà độ tự tin của văn bản cao nhưng độ tương đồng ảnh-văn bản (đo qua một bộ kiểm tra thuộc họ CLIP) lại thấp
```

CMER cao nghĩa là model đang tự tin phát biểu những điều không được grounded vào ảnh. Việc giám sát CMER và coi nó là một KPI của production đã giúp giảm tỷ lệ hallucination khoảng 35% trong triển khai của họ. Bí quyết không phải là "sửa model" mà là "chuyển các output có CMER cao sang cho con người review."

### Fine-tuning bằng LoRA / QLoRA

Fine-tune toàn bộ một VLM 70B nằm ngoài tầm với của hầu hết các team. LoRA (rank 16-64) trên các layer attention + projector, hoặc QLoRA với trọng số nền 4-bit, có thể chạy vừa trên một A100 / H100 đơn lẻ. Chi phí: 5.000-50.000 mẫu, 100-5.000 đô la tiền compute, 2-10 giờ huấn luyện.

### Spatial reasoning vẫn còn yếu

Các VLM hiện tại đạt 50-60% trên các benchmark spatial reasoning (trên-dưới, trái-phải, đếm số lượng, khoảng cách). Nếu use case của bạn phụ thuộc vào việc xác định "vật nào nằm trên vật nào," hãy validate kỹ lưỡng, vì hiệu năng của VLM tổng quát vẫn thấp hơn con người. Các lựa chọn thay thế tốt hơn VLM cho các tác vụ spatial thuần túy: một bộ ước lượng keypoint / pose chuyên biệt, một model depth, hoặc một model detection với hình học bounding box được xử lý hậu kỳ.

## Xây dựng nó (Build It)

### Bước 1: Projector

Phần bạn sẽ huấn luyện thường xuyên nhất. MLP 2-4 layer với GELU.

```python
import torch
import torch.nn as nn


class Projector(nn.Module):
    def __init__(self, vit_dim=768, llm_dim=4096, hidden=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vit_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, llm_dim),
        )

    def forward(self, x):
        return self.net(x)
```

Đầu vào là một tensor token `(N_patches, d_vit)`. Đầu ra là `(N_patches, d_llm)`. LLM xử lý mỗi hàng đầu ra như một token bất kỳ khác.

### Bước 2: Lắp ráp ViT-MLP-LLM đầu-cuối (end-to-end)

Khung sườn của forward pass cho một VLM tối giản. Code thực tế dùng `transformers`; đây là bố cục mang tính khái niệm.

```python
class MinimalVLM(nn.Module):
    def __init__(self, vit, projector, llm, image_token_id):
        super().__init__()
        self.vit = vit
        self.projector = projector
        self.llm = llm
        self.image_token_id = image_token_id  # placeholder token in text prompt

    def forward(self, image, input_ids, attention_mask):
        # 1. vision features
        vision_tokens = self.vit(image)                     # (B, N_patches, d_vit)
        vision_embeds = self.projector(vision_tokens)       # (B, N_patches, d_llm)

        # 2. text embeddings
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # (B, M, d_llm)

        # 3. replace image placeholder tokens with vision embeds
        merged = self._merge(text_embeds, vision_embeds, input_ids)

        # 4. run LLM
        return self.llm(inputs_embeds=merged, attention_mask=attention_mask)

    def _merge(self, text_embeds, vision_embeds, input_ids):
        out = text_embeds.clone()
        expected = vision_embeds.size(1)
        for b in range(input_ids.size(0)):
            positions = (input_ids[b] == self.image_token_id).nonzero(as_tuple=True)[0]
            if len(positions) != expected:
                raise ValueError(
                    f"batch item {b} has {len(positions)} image tokens but vision_embeds has {expected} patches."
                    " Every sample in the batch must be pre-padded to the same number of image placeholder tokens.")
            out[b, positions] = vision_embeds[b]
        return out
```

Token placeholder `<image>` trong văn bản được thay thế bằng embedding ảnh thật, cùng một mẫu hình mà LLaVA, Qwen-VL, và InternVL đều dùng.

### Bước 3: Tính CMER

Một kiểm tra runtime nhẹ nhàng.

```python
import torch.nn.functional as F


def cross_modal_error_rate(image_emb, text_emb, text_confidence, sim_threshold=0.25, conf_threshold=0.8):
    """
    image_emb, text_emb: embeddings of image and generated text (normalised internally)
    text_confidence:     mean per-token probability in [0, 1]
    Returns:             fraction of high-confidence outputs with low image-text alignment
    """
    image_emb = F.normalize(image_emb, dim=-1)
    text_emb = F.normalize(text_emb, dim=-1)
    sim = (image_emb * text_emb).sum(dim=-1)        # cosine similarity
    high_conf_low_sim = (text_confidence > conf_threshold) & (sim < sim_threshold)
    return high_conf_low_sim.float().mean().item()
```

Hãy coi CMER là một KPI của production. Giám sát nó theo từng endpoint, từng loại prompt, từng khách hàng. CMER tăng cho thấy model đang bắt đầu hallucinate trên một phân bố dữ liệu đầu vào nào đó.

### Bước 4: Toy VLM classifier (chạy được)

Minh họa việc projector có huấn luyện được. "Đặc trưng ViT" giả được đưa vào; một token kiểu LLM nhỏ xíu dự đoán một class.

```python
class ToyVLM(nn.Module):
    def __init__(self, vit_dim=32, llm_dim=64, num_classes=5):
        super().__init__()
        self.projector = Projector(vit_dim, llm_dim, hidden=64)
        self.head = nn.Linear(llm_dim, num_classes)

    def forward(self, vision_tokens):
        projected = self.projector(vision_tokens)
        pooled = projected.mean(dim=1)
        return self.head(pooled)
```

Ta có thể fit cái này trên các cặp (feature, class) tổng hợp trong chưa đầy 200 step, đủ để chứng minh mẫu hình projector hoạt động.

## Dùng nó (Use It)

Ba cách các team production dùng VLM năm 2026:

- **Hosted API**, OpenAI Vision, Anthropic Claude Vision, Google Gemini Vision. Không cần hạ tầng, nhưng có rủi ro phụ thuộc nhà cung cấp.
- **Tự host mã nguồn mở**, Qwen3-VL hoặc InternVL3.5 qua `transformers` và `vllm`. Toàn quyền kiểm soát, nhưng chi phí ban đầu cao hơn.
- **Fine-tune theo domain**, load Qwen2.5-VL-7B hoặc LLaVA-1.6-7B, LoRA trên 5k-50k mẫu tùy chỉnh, serve bằng `vllm` hoặc `TGI`.

```python
from transformers import AutoProcessor, AutoModelForVision2Seq
import torch
from PIL import Image

model_id = "Qwen/Qwen3-VL-8B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForVision2Seq.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": Image.open("plot.png")},
        {"type": "text", "text": "What does this chart show?"},
    ],
}]
inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
generated = model.generate(**inputs, max_new_tokens=256)
answer = processor.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
```

`apply_chat_template` che giấu bước token hóa placeholder `<image>`; model tự xử lý việc gộp (merge) này ở bên trong.

## Vận dụng nó (Ship It)

Bài học này tạo ra:

- `outputs/prompt-vlm-selector.md`, chọn giữa Qwen3-VL / InternVL3.5 / LLaVA-Next / API dựa trên độ chính xác, độ trễ, độ dài context, và ngân sách.
- `outputs/skill-cmer-monitor.md`, sinh code để trang bị cho một endpoint VLM production khả năng đo cross-modal error rate, dashboard theo từng endpoint, và các ngưỡng cảnh báo.

## Bài tập

1. **(Dễ)** Chạy ba prompt ("đây là gì?", "đếm số vật thể", "mô tả cảnh này") qua bất kỳ VLM mã nguồn mở nào trên năm ảnh. Chấm điểm từng câu trả lời là đúng / đúng một phần / hallucinated bằng tay. Tính một tỷ lệ kiểu CMER ở lượt đầu tiên.
2. **(Trung bình)** Fine-tune Qwen2.5-VL-3B hoặc LLaVA-1.6-7B bằng LoRA (rank 16) trên 500 ảnh thuộc một domain mục tiêu kèm caption. So sánh độ chính xác kiểu MMBench giữa zero-shot và sau khi fine-tune.
3. **(Khó)** Thay image encoder của VLM bằng DINOv3 thay vì SigLIP/CLIP mặc định. Chỉ huấn luyện lại projector (LLM và DINOv3 đều đóng băng). Đo xem các tác vụ dense-prediction (đếm, spatial reasoning) có cải thiện không.

## Thuật ngữ chính

| Term | What people say | What it actually means |
|------|----------------|----------------------|
| ViT-MLP-LLM | "The VLM pattern" | Vision encoder + projector + language model; mẫu hình nền của mọi VLM năm 2026 |
| Projector | "The bridge" | MLP 2-4 layer (hoặc Q-former) ánh xạ vision token vào embedding space của LLM |
| DeepStack | "Qwen3-VL feature trick" | Đặc trưng ViT đa cấp được xếp chồng thay vì chỉ dùng layer cuối |
| Image token | "<image> placeholder" | Token đặc biệt trong luồng văn bản, được thay thế bằng vision embedding đã project |
| CMER | "Hallucination KPI" | Cross-Modal Error Rate; cao khi độ tự tin của văn bản cao nhưng độ tương đồng ảnh-văn bản lại thấp |
| Visual agent | "VLM that clicks" | VLM thao tác GUI (OSWorld, mobile, web) bằng các lệnh gọi tool |
| Q-former | "Fixed-count token bridge" | Projector kiểu BLIP-2, sinh ra một số lượng cố định các visual query token |
| Alignment / pre-training / instruction tuning | "Three stages" | Pipeline huấn luyện VLM chuẩn |

## Đọc thêm

- [Qwen3-VL Technical Report (arXiv 2511.21631)](https://arxiv.org/abs/2511.21631)
- [InternVL3.5 Advancing Open-Source Multimodal Models (arXiv 2508.18265)](https://arxiv.org/html/2508.18265v1)
- [LLaVA-Next series](https://llava-vl.github.io/blog/2024-05-10-llava-next-stronger-llms/)
- [BentoML: Best Open-Source VLMs 2026](https://www.bentoml.com/blog/multimodal-ai-a-guide-to-open-source-vision-language-models)
- [MMMU: Multi-discipline Multimodal Understanding benchmark](https://mmmu-benchmark.github.io/)
- [VLMs in manufacturing (Robotics Tomorrow, March 2026)](https://www.roboticstomorrow.com/story/2026/03/when-machines-learn-to-see-like-experts-the-rise-of-vision-language-models-in-manufacturing/26335/)
