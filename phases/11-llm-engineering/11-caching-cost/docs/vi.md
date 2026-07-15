# Caching, Rate Limiting & Tối Ưu Chi Phí

> Phần lớn các startup AI không chết vì model tệ. Chúng chết vì unit economics tồi. Một lần gọi GPT-4o chỉ tốn một phần rất nhỏ của một cent. Nhưng mười nghìn user, mỗi người gọi mười lần một ngày, sẽ tốn $250 chỉ riêng cho input tokens, trước khi bạn thu được một đồng nào từ khách hàng. Những công ty sống sót là những công ty coi mỗi API call như một giao dịch tài chính, chứ không phải một lời gọi hàm bình thường.

**Loại:** Build
**Ngôn ngữ:** Python
**Yêu cầu trước:** Phase 11 Lesson 09 (Function Calling)
**Thời gian:** ~45 phút
**Liên quan:** Phase 11 · 15 (Prompt Caching), bài học này tập trung vào caching ở tầng application (semantic cache, exact hash cache, model routing). Lesson 15 tập trung vào prompt caching ở tầng provider (cache_control của Anthropic, automatic caching của OpenAI, CachedContent của Gemini). Kết hợp cả hai để giảm 50-95% chi phí.

## Learning Objectives

- Triển khai semantic caching để phục vụ các truy vấn lặp lại hoặc tương tự từ cache thay vì gọi API mới
- Tính toán chi phí cho mỗi request trên nhiều provider, đồng thời triển khai rate limiting theo token và cảnh báo ngân sách (budget alerts)
- Xây dựng một lớp tối ưu chi phí gồm prompt compression, model routing (model đắt vs model rẻ) và response caching
- Thiết kế chiến lược caching theo nhiều tầng, dùng exact match, semantic similarity và prefix caching cho từng loại truy vấn khác nhau

## The Problem

Bạn xây một chatbot RAG. Nó chạy rất mượt. Người dùng thích nó.

Rồi hóa đơn tới.

GPT-5 tốn $5 cho mỗi triệu input token và $15 cho output. Claude Opus 4.7 tốn $15 input / $75 output. Gemini 3 Pro tốn $1.25 input / $5 output. GPT-5-mini là $0.25/$2. Các mức giá bên dưới chỉ mang tính minh họa, luôn kiểm tra trang giá hiện hành của provider.

Đây là phép tính có thể giết chết một startup:

- 10,000 daily active users
- 10 truy vấn mỗi user mỗi ngày
- 1,000 input token mỗi truy vấn (system prompt + context + tin nhắn user)
- 500 output token mỗi phản hồi

**Chi phí input hàng ngày:** 10,000 x 10 x 1,000 / 1,000,000 x $2.50 = **$250/ngày**
**Chi phí output hàng ngày:** 10,000 x 10 x 500 / 1,000,000 x $10.00 = **$500/ngày**
**Tổng hàng tháng:** **$22,500/tháng**

Đó mới chỉ là chi phí LLM. Cộng thêm embeddings, hạ tầng vector database, hạ tầng nói chung. Bạn đang đối mặt với $30,000/tháng cho một chatbot.

Điều tàn nhẫn là: 40-60% các truy vấn đó gần như trùng lặp nhau. Người dùng hỏi cùng một câu, chỉ diễn đạt khác đi một chút. System prompt của bạn, vốn giống hệt nhau ở mọi request, vẫn bị tính phí ở mỗi lần gọi. Các tài liệu context được RAG lấy về cũng lặp lại giữa những người dùng hỏi về cùng một chủ đề.

Bạn đang trả giá đầy đủ cho những phép tính toán dư thừa.

## The Concept

### Cấu Trúc Chi Phí Của Một Lệnh Gọi LLM

Mỗi API call đều có năm thành phần chi phí.

```mermaid
graph LR
    A[User Query] --> B[System Prompt<br/>500-2000 tokens]
    A --> C[Retrieved Context<br/>500-4000 tokens]
    A --> D[User Message<br/>50-500 tokens]
    B --> E[Input Cost<br/>$2.50/1M tokens]
    C --> E
    D --> E
    E --> F[Model Processing]
    F --> G[Output Cost<br/>$10.00/1M tokens]
```

System prompt là kẻ sát nhân thầm lặng. Một system prompt 1,500 token được gửi kèm mỗi request tốn $3.75 cho mỗi triệu request chỉ riêng cho phần prefix cố định này. Ở mức 100K request mỗi ngày, đó là $375/ngày, tức $11,250/tháng, cho một đoạn text không bao giờ thay đổi.

### Provider Caching: Chiết Khấu Sẵn Có

Cả ba provider lớn đều cung cấp prompt caching phía provider vào năm 2026, nhưng cơ chế hoạt động khác nhau. Xem Phase 11 · 15 để tìm hiểu sâu hơn.

| Provider | Cơ chế | Chiết khấu | Ngưỡng tối thiểu | Thời gian lưu cache |
|----------|-----------|----------|---------|----------------|
| Anthropic | Đánh dấu cache_control tường minh | 90% khi cache hit (trả thêm 25% khi ghi cache) | 1,024 token (Sonnet/Opus), 2,048 (Haiku) | 5 phút mặc định; mở rộng 1 giờ (phụ trội ghi gấp 2x) |
| OpenAI | Tự động khớp prefix | 50% khi cache hit | 1,024 token | Cố gắng tối đa (best-effort) trong vòng 1 giờ |
| Google Gemini | API CachedContent tường minh | Giảm khoảng 75% (cộng phí lưu trữ) | 4,096 (Flash) / 32,768 (Pro) | TTL do người dùng cấu hình |

**Cách tiếp cận của Anthropic** là tường minh. Bạn đánh dấu các đoạn trong prompt bằng `cache_control: {"type": "ephemeral"}`. Request đầu tiên phải trả thêm 25% phí ghi. Các request sau, có cùng phần prefix, sẽ được chiết khấu 90%. Một system prompt 2,000 token thường tốn $0.005, nhưng chỉ tốn $0.000625 khi cache hit. Trên 100K request, điều này tiết kiệm $437.50/ngày.

**Cách tiếp cận của OpenAI** là tự động. Bất kỳ phần prefix nào của prompt khớp với một request trước đó sẽ được chiết khấu 50%. Không cần đánh dấu gì cả. Đánh đổi là: chiết khấu ít hơn, kiểm soát ít hơn, nhưng gần như không tốn công triển khai.

### Semantic Caching: Lớp Cache Tùy Chỉnh Của Riêng Bạn

Provider caching chỉ hoạt động khi phần prefix giống hệt nhau. Semantic caching xử lý trường hợp khó hơn: các truy vấn khác nhau về câu chữ nhưng cùng ý nghĩa.

"What is the return policy?" và "How do I return an item?" là hai chuỗi khác nhau nhưng cùng một ý định (intent). Semantic cache sẽ embed cả hai truy vấn, tính cosine similarity, và trả về response đã cache nếu độ tương đồng vượt một ngưỡng nhất định (thường là 0.92-0.95).

```mermaid
flowchart TD
    A[User Query] --> B[Embed Query]
    B --> C{Similar query<br/>in cache?}
    C -->|sim > 0.95| D[Return Cached Response]
    C -->|sim < 0.95| E[Call LLM API]
    E --> F[Cache Response<br/>with Embedding]
    F --> G[Return Response]
    D --> G
```

Chi phí embedding gần như không đáng kể. text-embedding-3-small của OpenAI chỉ tốn $0.02 cho mỗi triệu token. Việc kiểm tra cache gần như miễn phí so với một lần gọi LLM đầy đủ.

### Exact Caching: Hash Và So Khớp

Với các lệnh gọi mang tính tất định (deterministic, temperature=0, cùng model, cùng prompt), exact caching đơn giản và nhanh hơn. Hash toàn bộ prompt, kiểm tra cache, và trả về nếu tìm thấy.

Cách này hoạt động hoàn hảo cho:
- System prompt + context cố định + truy vấn user giống hệt nhau
- Function calling với cùng bộ định nghĩa tool
- Xử lý theo batch khi cùng một tài liệu được xử lý nhiều lần

### Rate Limiting: Bảo Vệ Ngân Sách Của Bạn

Rate limiting không chỉ là chuyện công bằng. Đó là chuyện sống còn.

**Thuật toán token bucket:** mỗi user có một "xô" (bucket) chứa N token, được nạp lại với tốc độ R token mỗi giây. Mỗi request tiêu tốn token từ bucket đó. Nếu bucket rỗng, request bị từ chối. Cơ chế này cho phép burst (dùng hết cả bucket cùng lúc) trong khi vẫn duy trì một tốc độ trung bình ổn định.

**Hạn mức theo user (per-user quotas):** đặt giới hạn token theo ngày/tháng cho từng tier người dùng.

| Tier | Giới hạn token/ngày | Số request tối đa/phút | Quyền truy cập model |
|------|------------------|------------------|-------------|
| Free | 50,000 | 10 | Chỉ GPT-4o-mini |
| Pro | 500,000 | 60 | GPT-4o, Claude Sonnet |
| Enterprise | 5,000,000 | 300 | Toàn bộ model |

### Model Routing: Đúng Model Cho Đúng Việc

Không phải truy vấn nào cũng cần đến GPT-4o.

"What time does the store close?" không cần đến một model có giá output $10/M. GPT-4o-mini với giá $0.60/M output xử lý tốt câu này. Claude Haiku với giá $1.25/M output cũng làm được. Một bộ phân loại (classifier) đơn giản sẽ định tuyến truy vấn rẻ tới model rẻ, và truy vấn phức tạp tới model đắt.

```mermaid
flowchart TD
    A[User Query] --> B[Complexity Classifier]
    B -->|Simple: lookup, FAQ| C[GPT-4o-mini<br/>$0.15/$0.60 per 1M]
    B -->|Medium: analysis, summary| D[Claude Sonnet<br/>$3.00/$15.00 per 1M]
    B -->|Complex: reasoning, code| E[GPT-4o / Claude Opus<br/>$2.50/$10.00+]
```

Một bộ router được tinh chỉnh tốt có thể tiết kiệm 40-70% chi phí model chỉ riêng bằng cách này.

### Cost Tracking: Biết Tiền Chảy Đi Đâu

Bạn không thể tối ưu thứ mà bạn không đo lường. Ghi log mỗi API call kèm theo:

- Timestamp
- Tên model
- Số input token
- Số output token
- Latency (ms)
- Chi phí đã tính toán ($)
- User ID
- Cache hit/miss
- Loại request (category)

Dữ liệu này cho thấy tính năng nào đang tốn kém, người dùng nào đang tiêu thụ nhiều tài nguyên nhất, và caching mang lại tác động lớn nhất ở đâu.

### Batching: Chiết Khấu Số Lượng Lớn

Batch API của OpenAI xử lý request bất đồng bộ (asynchronously) với mức chiết khấu 50%. Bạn nộp một batch lên tới 50,000 request, và kết quả sẽ trả về trong vòng 24 giờ.

Dùng batching cho:
- Xử lý tài liệu ban đêm
- Phân loại hàng loạt
- Chạy evaluation
- Pipeline làm giàu dữ liệu (data enrichment)

Không dùng cho: các truy vấn phục vụ người dùng theo thời gian thực (vì latency là yếu tố quan trọng).

### Budget Alerts và Circuit Breaker

Circuit breaker sẽ dừng việc chi tiêu khi bạn chạm tới một giới hạn nào đó. Nếu không có nó, một lỗi hoặc một hành vi lạm dụng có thể đốt hết ngân sách hàng tháng của bạn chỉ trong vài giờ.

Đặt ba ngưỡng:
1. **Cảnh báo (Warning)** (70% ngân sách): gửi một alert
2. **Giảm tải (Throttle)** (85% ngân sách): chuyển sang chỉ dùng model rẻ hơn
3. **Dừng (Stop)** (95% ngân sách): từ chối request mới, chỉ trả về response đã cache

### Ngăn Xếp Tối Ưu (The Optimization Stack)

Áp dụng các kỹ thuật sau theo thứ tự. Mỗi lớp sẽ cộng dồn tác dụng lên các lớp trước đó.

| Lớp | Kỹ thuật | Mức tiết kiệm điển hình | Công sức triển khai |
|-------|-----------|----------------|----------------------|
| 1 | Provider prompt caching | 30-50% | Thấp (thêm cache marker) |
| 2 | Exact caching | 10-20% | Thấp (hash + dict) |
| 3 | Semantic caching | 15-30% | Trung bình (embeddings + similarity) |
| 4 | Model routing | 40-70% | Trung bình (classifier) |
| 5 | Rate limiting | Bảo vệ ngân sách | Thấp (token bucket) |
| 6 | Prompt compression | 10-30% | Trung bình (viết lại prompt) |
| 7 | Batching | 50% với các trường hợp phù hợp | Thấp (batch API) |

Một ứng dụng RAG áp dụng các lớp 1-5 thường có thể giảm chi phí từ $22,500/tháng xuống còn $4,000-6,000/tháng. Đó là khoảng cách giữa việc đốt hết runway và việc xây được một doanh nghiệp thực sự.

### Tiết Kiệm Thực Tế: Trước Và Sau

Đây là một breakdown thực tế cho một chatbot RAG phục vụ 10,000 DAU.

| Chỉ số | Trước Tối Ưu | Sau Tối Ưu | Tiết kiệm |
|--------|--------------------|--------------------|---------|
| Chi phí LLM hàng tháng | $22,500 | $5,200 | 77% |
| Chi phí trung bình/truy vấn | $0.0075 | $0.0017 | 77% |
| Tỷ lệ cache hit | 0% | 52% | -- |
| Tỷ lệ truy vấn định tuyến sang model mini | 0% | 65% | -- |
| P95 latency | 2,800ms | 900ms (cache hit: 50ms) | 68% |
| Chi phí embedding hàng tháng | $0 | $180 | (chi phí mới) |
| Tổng chi phí hàng tháng | $22,500 | $5,380 | 76% |

Chi phí embedding cho semantic caching ($180/tháng) tự bù đắp lại chính nó chỉ trong giờ đầu tiên có cache hit.

## Build It

### Step 1: Bộ Tính Chi Phí (Cost Calculator)

Xây dựng một bộ tính chi phí token biết được mức giá hiện hành của các model chính.

```python
import hashlib
import time
import json
import math
from dataclasses import dataclass, field


MODEL_PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00, "cached_input": 1.25},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60, "cached_input": 0.075},
    "gpt-4.1": {"input": 2.00, "output": 8.00, "cached_input": 0.50},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60, "cached_input": 0.10},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40, "cached_input": 0.025},
    "o3": {"input": 2.00, "output": 8.00, "cached_input": 0.50},
    "o3-mini": {"input": 1.10, "output": 4.40, "cached_input": 0.55},
    "o4-mini": {"input": 1.10, "output": 4.40, "cached_input": 0.275},
    "claude-opus-4": {"input": 15.00, "output": 75.00, "cached_input": 1.50},
    "claude-sonnet-4": {"input": 3.00, "output": 15.00, "cached_input": 0.30},
    "claude-haiku-3.5": {"input": 0.80, "output": 4.00, "cached_input": 0.08},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00, "cached_input": 0.3125},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60, "cached_input": 0.0375},
}


def calculate_cost(model, input_tokens, output_tokens, cached_input_tokens=0):
    if model not in MODEL_PRICING:
        return {"error": f"Unknown model: {model}"}
    pricing = MODEL_PRICING[model]
    non_cached = input_tokens - cached_input_tokens
    input_cost = (non_cached / 1_000_000) * pricing["input"]
    cached_cost = (cached_input_tokens / 1_000_000) * pricing["cached_input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]
    total = input_cost + cached_cost + output_cost
    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_input_tokens,
        "input_cost": round(input_cost, 6),
        "cached_input_cost": round(cached_cost, 6),
        "output_cost": round(output_cost, 6),
        "total_cost": round(total, 6),
    }
```

### Step 2: Exact Cache

Hash toàn bộ prompt và trả về response đã cache cho các request giống hệt nhau.

```python
class ExactCache:
    def __init__(self, max_size=1000, ttl_seconds=3600):
        self.cache = {}
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def _hash(self, model, messages, temperature):
        key_data = json.dumps({"model": model, "messages": messages, "temperature": temperature}, sort_keys=True)
        return hashlib.sha256(key_data.encode()).hexdigest()

    def get(self, model, messages, temperature=0.0):
        if temperature > 0:
            self.misses += 1
            return None
        key = self._hash(model, messages, temperature)
        if key in self.cache:
            entry = self.cache[key]
            if time.time() - entry["timestamp"] < self.ttl:
                self.hits += 1
                entry["access_count"] += 1
                return entry["response"]
            del self.cache[key]
        self.misses += 1
        return None

    def put(self, model, messages, temperature, response):
        if temperature > 0:
            return
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.cache, key=lambda k: self.cache[k]["timestamp"])
            del self.cache[oldest_key]
        key = self._hash(model, messages, temperature)
        self.cache[key] = {
            "response": response,
            "timestamp": time.time(),
            "access_count": 1,
        }

    def stats(self):
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0,
            "cache_size": len(self.cache),
        }
```

### Step 3: Semantic Cache

Embed các truy vấn và trả về response đã cache khi độ tương đồng vượt qua một ngưỡng nhất định.

```python
def simple_embed(text):
    words = text.lower().split()
    vocab = {}
    for w in words:
        vocab[w] = vocab.get(w, 0) + 1
    norm = math.sqrt(sum(v * v for v in vocab.values()))
    if norm == 0:
        return {}
    return {k: v / norm for k, v in vocab.items()}


def cosine_similarity(a, b):
    if not a or not b:
        return 0.0
    all_keys = set(a) | set(b)
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in all_keys)
    return dot


class SemanticCache:
    def __init__(self, similarity_threshold=0.85, max_size=500, ttl_seconds=3600):
        self.entries = []
        self.threshold = similarity_threshold
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    def get(self, query):
        query_embedding = simple_embed(query)
        now = time.time()
        best_match = None
        best_sim = 0.0
        for entry in self.entries:
            if now - entry["timestamp"] > self.ttl:
                continue
            sim = cosine_similarity(query_embedding, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_match = entry
        if best_match and best_sim >= self.threshold:
            self.hits += 1
            best_match["access_count"] += 1
            return {"response": best_match["response"], "similarity": round(best_sim, 4), "original_query": best_match["query"]}
        self.misses += 1
        return None

    def put(self, query, response):
        if len(self.entries) >= self.max_size:
            self.entries.sort(key=lambda e: e["timestamp"])
            self.entries.pop(0)
        self.entries.append({
            "query": query,
            "embedding": simple_embed(query),
            "response": response,
            "timestamp": time.time(),
            "access_count": 1,
        })

    def stats(self):
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0,
            "cache_size": len(self.entries),
        }
```

### Step 4: Rate Limiter

Rate limiter dạng token bucket với hạn mức theo từng user.

```python
class TokenBucketRateLimiter:
    def __init__(self):
        self.buckets = {}
        self.tiers = {
            "free": {"capacity": 50_000, "refill_rate": 500, "max_requests_per_min": 10},
            "pro": {"capacity": 500_000, "refill_rate": 5_000, "max_requests_per_min": 60},
            "enterprise": {"capacity": 5_000_000, "refill_rate": 50_000, "max_requests_per_min": 300},
        }

    def _get_bucket(self, user_id, tier="free"):
        if user_id not in self.buckets:
            tier_config = self.tiers.get(tier, self.tiers["free"])
            self.buckets[user_id] = {
                "tokens": tier_config["capacity"],
                "capacity": tier_config["capacity"],
                "refill_rate": tier_config["refill_rate"],
                "last_refill": time.time(),
                "request_timestamps": [],
                "max_rpm": tier_config["max_requests_per_min"],
                "tier": tier,
                "total_tokens_used": 0,
            }
        return self.buckets[user_id]

    def _refill(self, bucket):
        now = time.time()
        elapsed = now - bucket["last_refill"]
        refill = int(elapsed * bucket["refill_rate"])
        if refill > 0:
            bucket["tokens"] = min(bucket["capacity"], bucket["tokens"] + refill)
            bucket["last_refill"] = now

    def check(self, user_id, tokens_needed, tier="free"):
        bucket = self._get_bucket(user_id, tier)
        self._refill(bucket)
        now = time.time()
        bucket["request_timestamps"] = [t for t in bucket["request_timestamps"] if now - t < 60]
        if len(bucket["request_timestamps"]) >= bucket["max_rpm"]:
            return {"allowed": False, "reason": "rate_limit", "retry_after_seconds": 60 - (now - bucket["request_timestamps"][0])}
        if bucket["tokens"] < tokens_needed:
            deficit = tokens_needed - bucket["tokens"]
            wait = deficit / bucket["refill_rate"]
            return {"allowed": False, "reason": "token_limit", "tokens_available": bucket["tokens"], "retry_after_seconds": round(wait, 1)}
        return {"allowed": True, "tokens_available": bucket["tokens"]}

    def consume(self, user_id, tokens_used, tier="free"):
        bucket = self._get_bucket(user_id, tier)
        bucket["tokens"] -= tokens_used
        bucket["request_timestamps"].append(time.time())
        bucket["total_tokens_used"] += tokens_used

    def get_usage(self, user_id):
        if user_id not in self.buckets:
            return {"error": "User not found"}
        b = self.buckets[user_id]
        return {
            "user_id": user_id,
            "tier": b["tier"],
            "tokens_remaining": b["tokens"],
            "capacity": b["capacity"],
            "total_tokens_used": b["total_tokens_used"],
            "utilization": round(b["total_tokens_used"] / b["capacity"], 4) if b["capacity"] else 0,
        }
```

### Step 5: Cost Tracker

Ghi log mỗi lệnh gọi và tính tổng chi phí lũy kế.

```python
class CostTracker:
    def __init__(self, monthly_budget=1000.0):
        self.logs = []
        self.monthly_budget = monthly_budget
        self.alerts = []

    def log_call(self, model, input_tokens, output_tokens, cached_input_tokens=0, latency_ms=0, user_id="anonymous", cache_status="miss"):
        cost = calculate_cost(model, input_tokens, output_tokens, cached_input_tokens)
        entry = {
            "timestamp": time.time(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_input_tokens": cached_input_tokens,
            "latency_ms": latency_ms,
            "cost": cost["total_cost"],
            "user_id": user_id,
            "cache_status": cache_status,
        }
        self.logs.append(entry)
        self._check_budget()
        return entry

    def _check_budget(self):
        total = self.total_cost()
        pct = total / self.monthly_budget if self.monthly_budget > 0 else 0
        if pct >= 0.95 and not any(a["level"] == "stop" for a in self.alerts):
            self.alerts.append({"level": "stop", "message": f"Budget 95% consumed: ${total:.2f}/${self.monthly_budget:.2f}", "timestamp": time.time()})
        elif pct >= 0.85 and not any(a["level"] == "throttle" for a in self.alerts):
            self.alerts.append({"level": "throttle", "message": f"Budget 85% consumed: ${total:.2f}/${self.monthly_budget:.2f}", "timestamp": time.time()})
        elif pct >= 0.70 and not any(a["level"] == "warning" for a in self.alerts):
            self.alerts.append({"level": "warning", "message": f"Budget 70% consumed: ${total:.2f}/${self.monthly_budget:.2f}", "timestamp": time.time()})

    def total_cost(self):
        return round(sum(e["cost"] for e in self.logs), 6)

    def cost_by_model(self):
        by_model = {}
        for e in self.logs:
            m = e["model"]
            if m not in by_model:
                by_model[m] = {"calls": 0, "cost": 0, "input_tokens": 0, "output_tokens": 0}
            by_model[m]["calls"] += 1
            by_model[m]["cost"] = round(by_model[m]["cost"] + e["cost"], 6)
            by_model[m]["input_tokens"] += e["input_tokens"]
            by_model[m]["output_tokens"] += e["output_tokens"]
        return by_model

    def cache_savings(self):
        cache_hits = [e for e in self.logs if e["cache_status"] == "hit"]
        if not cache_hits:
            return {"saved": 0, "cache_hits": 0}
        saved = 0
        for e in cache_hits:
            full_cost = calculate_cost(e["model"], e["input_tokens"], e["output_tokens"])
            saved += full_cost["total_cost"]
        return {"saved": round(saved, 4), "cache_hits": len(cache_hits)}

    def summary(self):
        if not self.logs:
            return {"total_calls": 0, "total_cost": 0}
        total_latency = sum(e["latency_ms"] for e in self.logs)
        cache_hits = sum(1 for e in self.logs if e["cache_status"] == "hit")
        return {
            "total_calls": len(self.logs),
            "total_cost": self.total_cost(),
            "avg_cost_per_call": round(self.total_cost() / len(self.logs), 6),
            "avg_latency_ms": round(total_latency / len(self.logs), 1),
            "cache_hit_rate": round(cache_hits / len(self.logs), 4),
            "cost_by_model": self.cost_by_model(),
            "cache_savings": self.cache_savings(),
            "budget_remaining": round(self.monthly_budget - self.total_cost(), 2),
            "budget_utilization": round(self.total_cost() / self.monthly_budget, 4) if self.monthly_budget > 0 else 0,
            "alerts": self.alerts,
        }
```

### Step 6: Model Router

Định tuyến truy vấn tới model rẻ nhất có thể xử lý được.

```python
SIMPLE_KEYWORDS = ["what time", "hours", "address", "phone", "price", "return policy", "hello", "hi", "thanks", "yes", "no"]
COMPLEX_KEYWORDS = ["analyze", "compare", "explain why", "write code", "debug", "architect", "design", "trade-off", "evaluate"]


def classify_complexity(query):
    q = query.lower()
    if len(q.split()) <= 5 or any(kw in q for kw in SIMPLE_KEYWORDS):
        return "simple"
    if any(kw in q for kw in COMPLEX_KEYWORDS):
        return "complex"
    return "medium"


def route_model(query, tier="pro"):
    complexity = classify_complexity(query)
    routing_table = {
        "simple": {"free": "gpt-4.1-nano", "pro": "gpt-4o-mini", "enterprise": "gpt-4o-mini"},
        "medium": {"free": "gpt-4o-mini", "pro": "claude-sonnet-4", "enterprise": "claude-sonnet-4"},
        "complex": {"free": "gpt-4o-mini", "pro": "gpt-4o", "enterprise": "claude-opus-4"},
    }
    model = routing_table[complexity].get(tier, "gpt-4o-mini")
    return {"query": query, "complexity": complexity, "model": model, "tier": tier}
```

### Step 7: Chạy Demo

```python
def simulate_llm_call(model, query):
    input_tokens = len(query.split()) * 4 + 500
    output_tokens = 150 + (len(query.split()) * 2)
    latency = 200 + (output_tokens * 2)
    return {
        "model": model,
        "response": f"[Simulated {model} response to: {query[:50]}...]",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency,
    }


def run_demo():
    print("=" * 60)
    print("  Caching, Rate Limiting & Cost Optimization Demo")
    print("=" * 60)

    print("\n--- Model Pricing ---")
    for model, pricing in list(MODEL_PRICING.items())[:6]:
        cost_1k = calculate_cost(model, 1000, 500)
        print(f"  {model}: ${cost_1k['total_cost']:.6f} per 1K in + 500 out")

    print("\n--- Cost Comparison: 100K Requests ---")
    for model in ["gpt-4o", "gpt-4o-mini", "claude-sonnet-4", "claude-haiku-3.5"]:
        cost = calculate_cost(model, 1000 * 100_000, 500 * 100_000)
        print(f"  {model}: ${cost['total_cost']:.2f}")

    print("\n--- Anthropic Cache Savings ---")
    no_cache = calculate_cost("claude-sonnet-4", 2000, 500, 0)
    with_cache = calculate_cost("claude-sonnet-4", 2000, 500, 1500)
    saving = no_cache["total_cost"] - with_cache["total_cost"]
    print(f"  Without cache: ${no_cache['total_cost']:.6f}")
    print(f"  With 1500 cached tokens: ${with_cache['total_cost']:.6f}")
    print(f"  Savings per call: ${saving:.6f} ({saving/no_cache['total_cost']*100:.1f}%)")

    exact_cache = ExactCache(max_size=100, ttl_seconds=300)
    semantic_cache = SemanticCache(similarity_threshold=0.75, max_size=100)
    rate_limiter = TokenBucketRateLimiter()
    tracker = CostTracker(monthly_budget=100.0)

    print("\n--- Exact Cache ---")
    messages_1 = [{"role": "user", "content": "What is the return policy?"}]
    result = exact_cache.get("gpt-4o-mini", messages_1, 0.0)
    print(f"  First lookup: {'HIT' if result else 'MISS'}")
    exact_cache.put("gpt-4o-mini", messages_1, 0.0, "You can return items within 30 days.")
    result = exact_cache.get("gpt-4o-mini", messages_1, 0.0)
    print(f"  Second lookup: {'HIT' if result else 'MISS'} -> {result}")
    result = exact_cache.get("gpt-4o-mini", messages_1, 0.7)
    print(f"  With temp=0.7: {'HIT' if result else 'MISS (non-deterministic, skip cache)'}")
    print(f"  Stats: {exact_cache.stats()}")

    print("\n--- Semantic Cache ---")
    test_queries = [
        ("What is the return policy?", "Items can be returned within 30 days with receipt."),
        ("How do I return an item?", None),
        ("What are your store hours?", "We are open 9am-9pm Monday through Saturday."),
        ("When does the store open?", None),
        ("Tell me about quantum computing", "Quantum computers use qubits..."),
        ("Explain quantum mechanics", None),
    ]
    for query, response in test_queries:
        cached = semantic_cache.get(query)
        if cached:
            print(f"  '{query[:40]}' -> CACHE HIT (sim={cached['similarity']}, original='{cached['original_query'][:40]}')")
        elif response:
            semantic_cache.put(query, response)
            print(f"  '{query[:40]}' -> MISS (stored)")
        else:
            print(f"  '{query[:40]}' -> MISS (no match)")
    print(f"  Stats: {semantic_cache.stats()}")

    print("\n--- Rate Limiting ---")
    for i in range(12):
        check = rate_limiter.check("user_1", 1000, "free")
        if check["allowed"]:
            rate_limiter.consume("user_1", 1000, "free")
        status = "OK" if check["allowed"] else f"BLOCKED ({check['reason']})"
        if i < 5 or not check["allowed"]:
            print(f"  Request {i+1}: {status}")
    print(f"  Usage: {rate_limiter.get_usage('user_1')}")

    print("\n--- Model Routing ---")
    routing_queries = [
        "What time do you close?",
        "Summarize this quarterly earnings report",
        "Analyze the trade-offs between microservices and monoliths",
        "Hello",
        "Write code for a binary search tree with deletion",
    ]
    for q in routing_queries:
        route = route_model(q, "pro")
        print(f"  '{q[:50]}' -> {route['model']} ({route['complexity']})")

    print("\n--- Full Pipeline: Before vs After Optimization ---")
    queries = [
        "What is the return policy?",
        "How do I return something?",
        "What are your hours?",
        "When do you open?",
        "Explain the difference between TCP and UDP",
        "Compare TCP vs UDP protocols",
        "Hello",
        "What is your phone number?",
        "Write a Python function to sort a list",
        "Analyze the pros and cons of serverless architecture",
    ]

    print("\n  [Before: no caching, single model (gpt-4o)]")
    tracker_before = CostTracker(monthly_budget=1000.0)
    for q in queries:
        result = simulate_llm_call("gpt-4o", q)
        tracker_before.log_call("gpt-4o", result["input_tokens"], result["output_tokens"], latency_ms=result["latency_ms"], cache_status="miss")
    before = tracker_before.summary()
    print(f"  Total cost: ${before['total_cost']:.6f}")
    print(f"  Avg cost/call: ${before['avg_cost_per_call']:.6f}")
    print(f"  Avg latency: {before['avg_latency_ms']}ms")

    print("\n  [After: caching + routing + rate limiting]")
    exact_c = ExactCache()
    semantic_c = SemanticCache(similarity_threshold=0.75)
    tracker_after = CostTracker(monthly_budget=1000.0)

    for q in queries:
        messages = [{"role": "user", "content": q}]
        cached = exact_c.get("gpt-4o", messages, 0.0)
        if cached:
            tracker_after.log_call("gpt-4o-mini", 0, 0, latency_ms=5, cache_status="hit")
            continue
        sem_cached = semantic_c.get(q)
        if sem_cached:
            tracker_after.log_call("gpt-4o-mini", 0, 0, latency_ms=15, cache_status="hit")
            continue
        route = route_model(q)
        result = simulate_llm_call(route["model"], q)
        tracker_after.log_call(route["model"], result["input_tokens"], result["output_tokens"], latency_ms=result["latency_ms"], cache_status="miss")
        exact_c.put(route["model"], messages, 0.0, result["response"])
        semantic_c.put(q, result["response"])

    after = tracker_after.summary()
    print(f"  Total cost: ${after['total_cost']:.6f}")
    print(f"  Avg cost/call: ${after['avg_cost_per_call']:.6f}")
    print(f"  Avg latency: {after['avg_latency_ms']}ms")
    print(f"  Cache hit rate: {after['cache_hit_rate']:.0%}")

    if before["total_cost"] > 0:
        savings_pct = (1 - after["total_cost"] / before["total_cost"]) * 100
        print(f"\n  SAVINGS: {savings_pct:.1f}% cost reduction")
        print(f"  Latency improvement: {(1 - after['avg_latency_ms'] / before['avg_latency_ms']) * 100:.1f}% faster")

    print("\n--- Budget Alerts Demo ---")
    alert_tracker = CostTracker(monthly_budget=0.01)
    for i in range(5):
        alert_tracker.log_call("gpt-4o", 5000, 2000, latency_ms=500)
    print(f"  Total spent: ${alert_tracker.total_cost():.6f} / ${alert_tracker.monthly_budget}")
    for alert in alert_tracker.alerts:
        print(f"  ALERT [{alert['level'].upper()}]: {alert['message']}")

    print("\n--- Cost Breakdown by Model ---")
    multi_tracker = CostTracker(monthly_budget=500.0)
    for _ in range(50):
        multi_tracker.log_call("gpt-4o-mini", 800, 200, latency_ms=150)
    for _ in range(30):
        multi_tracker.log_call("claude-sonnet-4", 1500, 500, latency_ms=400)
    for _ in range(10):
        multi_tracker.log_call("gpt-4o", 2000, 800, latency_ms=600)
    for _ in range(10):
        multi_tracker.log_call("claude-opus-4", 3000, 1000, latency_ms=1200)
    breakdown = multi_tracker.cost_by_model()
    for model, data in sorted(breakdown.items(), key=lambda x: x[1]["cost"], reverse=True):
        print(f"  {model}: {data['calls']} calls, ${data['cost']:.6f}, {data['input_tokens']:,} in / {data['output_tokens']:,} out")
    print(f"  Total: ${multi_tracker.total_cost():.6f}")

    print("\n" + "=" * 60)
    print("  Demo complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()
```

## Use It

### Anthropic Prompt Caching

```python
# import anthropic
#
# client = anthropic.Anthropic()
#
# response = client.messages.create(
#     model="claude-sonnet-4-20250514",
#     max_tokens=1024,
#     system=[
#         {
#             "type": "text",
#             "text": "You are a helpful customer support agent for Acme Corp...",
#             "cache_control": {"type": "ephemeral"},
#         }
#     ],
#     messages=[{"role": "user", "content": "What is the return policy?"}],
# )
#
# print(f"Input tokens: {response.usage.input_tokens}")
# print(f"Cache creation tokens: {response.usage.cache_creation_input_tokens}")
# print(f"Cache read tokens: {response.usage.cache_read_input_tokens}")
```

Lệnh gọi đầu tiên sẽ ghi vào cache (phải trả thêm 25%). Mọi lệnh gọi sau đó, có cùng phần prefix system prompt, sẽ đọc từ cache (được chiết khấu 90%). Cache tồn tại trong 5 phút và reset lại đồng hồ đếm mỗi khi có một lần hit.

### OpenAI Automatic Caching

```python
# from openai import OpenAI
#
# client = OpenAI()
#
# response = client.chat.completions.create(
#     model="gpt-4o",
#     messages=[
#         {"role": "system", "content": "You are a helpful customer support agent..."},
#         {"role": "user", "content": "What is the return policy?"},
#     ],
# )
#
# print(f"Prompt tokens: {response.usage.prompt_tokens}")
# print(f"Cached tokens: {response.usage.prompt_tokens_details.cached_tokens}")
# print(f"Completion tokens: {response.usage.completion_tokens}")
```

OpenAI tự động cache. Bất kỳ phần prefix nào của prompt có từ 1,024 token trở lên, khớp với một request gần đây, sẽ được chiết khấu 50%. Không cần thay đổi code gì cả, chỉ cần kiểm tra `prompt_tokens_details.cached_tokens` trong response để xác nhận nó đang hoạt động.

### OpenAI Batch API

```python
# import json
# from openai import OpenAI
#
# client = OpenAI()
#
# requests = []
# for i, query in enumerate(queries):
#     requests.append({
#         "custom_id": f"request-{i}",
#         "method": "POST",
#         "url": "/v1/chat/completions",
#         "body": {
#             "model": "gpt-4o-mini",
#             "messages": [{"role": "user", "content": query}],
#         },
#     })
#
# with open("batch_input.jsonl", "w") as f:
#     for r in requests:
#         f.write(json.dumps(r) + "\n")
#
# batch_file = client.files.create(file=open("batch_input.jsonl", "rb"), purpose="batch")
# batch = client.batches.create(input_file_id=batch_file.id, endpoint="/v1/chat/completions", completion_window="24h")
# print(f"Batch ID: {batch.id}, Status: {batch.status}")
```

Batch API cho mức chiết khấu cố định 50% trên toàn bộ token. Kết quả trả về trong vòng 24 giờ. Phù hợp hoàn hảo cho các workload không yêu cầu thời gian thực: evaluation, gán nhãn dữ liệu, tóm tắt hàng loạt.

### Semantic Cache Dùng Redis Cho Production

```python
# import redis
# import numpy as np
# from openai import OpenAI
#
# r = redis.Redis()
# client = OpenAI()
#
# def get_embedding(text):
#     response = client.embeddings.create(model="text-embedding-3-small", input=text)
#     return response.data[0].embedding
#
# def semantic_cache_lookup(query, threshold=0.95):
#     query_emb = np.array(get_embedding(query))
#     keys = r.keys("cache:emb:*")
#     best_sim, best_key = 0, None
#     for key in keys:
#         stored_emb = np.frombuffer(r.get(key), dtype=np.float32)
#         sim = np.dot(query_emb, stored_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(stored_emb))
#         if sim > best_sim:
#             best_sim, best_key = sim, key
#     if best_sim >= threshold and best_key:
#         response_key = best_key.decode().replace("cache:emb:", "cache:resp:")
#         return r.get(response_key).decode()
#     return None
```

Trong môi trường production, hãy thay việc quét tuyến tính (linear scan) bằng một vector index (Redis Vector Search, Pinecone, hoặc pgvector). Linear scan chỉ phù hợp với dưới 1,000 entry. Vượt qua ngưỡng đó, hãy dùng ANN (approximate nearest neighbor) để có độ phức tạp tra cứu O(log n).

## Ship It

Bài học này tạo ra `outputs/prompt-cost-optimizer.md`, một prompt có thể tái sử dụng để phân tích ứng dụng LLM của bạn và đề xuất các tối ưu chi phí cụ thể kèm mức tiết kiệm dự kiến.

Nó cũng tạo ra `outputs/skill-cost-patterns.md`, một khung quyết định (decision framework) để chọn chiến lược caching, cấu hình rate limiting, và quy tắc model routing phù hợp cho use case của bạn.

## Exercises

1. **Triển khai LRU eviction cho semantic cache.** Thay việc loại bỏ theo kiểu "cũ nhất trước" (oldest-first) bằng kiểu "ít được dùng gần đây nhất" (least-recently-used). Theo dõi thời điểm truy cập cuối cùng của mỗi entry, và loại bỏ entry có thời điểm truy cập cũ nhất khi cache đầy. So sánh tỷ lệ hit giữa hai chiến lược này qua 100 truy vấn.

2. **Xây dựng một công cụ dự phóng chi phí (cost projection tool).** Với một log các API call (log của CostTracker), hãy dự phóng chi phí hàng tháng dựa trên trung bình 7 ngày gần nhất. Tính đến yếu tố mẫu hình ngày trong tuần/cuối tuần. Kích hoạt một alert nếu chi phí dự phóng hàng tháng vượt ngân sách hơn 20%.

3. **Triển khai semantic caching theo nhiều tầng.** Dùng hai ngưỡng tương đồng: 0.98 cho các cache hit có độ tin cậy cao (trả về ngay lập tức) và 0.90 cho các hit có độ tin cậy trung bình (trả về kèm một cảnh báo: "Based on a similar previous question..."). Theo dõi mỗi lần hit thuộc tầng nào và đo lường sự khác biệt về mức độ hài lòng của người dùng.

4. **Xây dựng một classifier cho model routing.** Thay bộ classifier dựa trên từ khóa bằng một bộ classifier dựa trên embedding. Embed 50 truy vấn đã được gán nhãn (simple/medium/complex), sau đó phân loại truy vấn mới bằng cách tìm ví dụ đã gán nhãn gần nhất. Đo độ chính xác phân loại trên một tập kiểm tra gồm 20 truy vấn.

5. **Triển khai circuit breaker với các mức độ suy giảm dịch vụ (degradation levels).** Ở mức 70% ngân sách, ghi log một cảnh báo. Ở mức 85%, tự động chuyển toàn bộ việc định tuyến sang model rẻ nhất (gpt-4o-mini). Ở mức 95%, chỉ phục vụ các response đã cache và từ chối truy vấn mới. Kiểm tra bằng cách mô phỏng 1,000 request với ngân sách $1.00 và xác nhận mỗi ngưỡng đều kích hoạt đúng.

## Key Terms

| Thuật ngữ | Người ta hay nói | Nó thực sự nghĩa là gì |
|------|----------------|----------------------|
| Prompt caching | "Cache system prompt lại" | Caching ở tầng provider, các phần prefix của prompt lặp lại sẽ được chiết khấu (90% Anthropic, 50% OpenAI), không cần đổi code với OpenAI, cần đánh dấu tường minh với Anthropic |
| Semantic caching | "Caching thông minh" | Embed truy vấn, tính độ tương đồng với các truy vấn trước đó, và trả về response đã cache nếu độ tương đồng vượt một ngưỡng, bắt được các câu diễn đạt lại (paraphrase) mà exact matching bỏ sót |
| Exact caching | "Hash caching" | Hash toàn bộ prompt (model + messages + temperature) và trả về response đã cache cho các input giống hệt nhau, chỉ hoạt động với các lệnh gọi tất định temperature=0 |
| Token bucket | "Rate limiter" | Một thuật toán trong đó mỗi user có một bucket chứa N token, được nạp lại với tốc độ R token mỗi giây, cho phép burst lên tới N trong khi vẫn duy trì tốc độ trung bình R |
| Model routing | "Định tuyến tiết kiệm" | Dùng một classifier để gửi truy vấn đơn giản tới model rẻ (GPT-4o-mini, Haiku) và truy vấn phức tạp tới model đắt (GPT-4o, Opus), tiết kiệm 40-70% chi phí model |
| Cost tracking | "Đo lường (metering)" | Ghi log mỗi API call kèm model, số token, latency, chi phí, và user ID để biết chính xác tiền đang chảy đi đâu và tính năng nào đang tốn kém |
| Circuit breaker | "Công tắc ngắt khẩn cấp" | Tự động giảm chất lượng dịch vụ (model rẻ hơn, chỉ dùng cache) hoặc dừng hẳn request khi mức chi tiêu tiệm cận giới hạn ngân sách |
| Batch API | "Chiết khấu số lượng lớn" | Xử lý bất đồng bộ của OpenAI với chiết khấu 50%, nộp tới 50,000 request, nhận kết quả trong vòng 24 giờ |
| Prompt compression | "Ăn kiêng token" | Viết lại system prompt và context để dùng ít token hơn mà vẫn giữ nguyên ý nghĩa, prompt ngắn hơn tốn ít chi phí hơn và thường cho hiệu năng tốt hơn |
| Cache hit rate | "Hiệu quả cache" | Tỷ lệ phần trăm request được phục vụ từ cache thay vì gọi LLM, 40-60% là mức điển hình cho chatbot production, tiết kiệm chi phí tương ứng |

## Further Reading

- [Anthropic Prompt Caching Guide](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching), tài liệu chính thức về cách đánh dấu cache_control tường minh của Anthropic, mức giá, và cách cache hết hạn
- [OpenAI Prompt Caching](https://platform.openai.com/docs/guides/prompt-caching), cơ chế caching tự động của OpenAI, cách kiểm tra cache hit qua các field usage, và độ dài prefix tối thiểu
- [OpenAI Batch API](https://platform.openai.com/docs/guides/batch), chiết khấu 50% cho xử lý bất đồng bộ, định dạng JSONL, cửa sổ hoàn thành 24 giờ, và giới hạn 50K request
- [GPTCache](https://github.com/zilliztech/GPTCache), thư viện semantic caching mã nguồn mở, hỗ trợ nhiều embedding backend, vector store, và chính sách eviction
- [Martian Model Router](https://docs.withmartian.com), giải pháp định tuyến model dùng trong production, tự động chọn model rẻ nhất có thể xử lý được từng truy vấn
- [Not Diamond](https://www.notdiamond.ai), model router dựa trên ML, học từ pattern lưu lượng của bạn để tối ưu đánh đổi chi phí/chất lượng giữa các provider
- [Helicone](https://www.helicone.ai), nền tảng observability cho LLM với cost tracking, caching, rate limiting, và budget alerts dưới dạng một lớp proxy
- [Dean & Barroso, "The Tail at Scale" (CACM 2013)](https://research.google/pubs/the-tail-at-scale/), về latency, throughput, các phân vị TTFT/TPOT, và hedged request, mô hình chi phí đằng sau nguyên tắc "chọn model rẻ nhất mà vẫn đạt P95"
- [Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023)](https://arxiv.org/abs/2309.06180), paper về vLLM, lý do tại sao paged KV-cache kết hợp continuous batching vượt trội hơn server thông thường 24 lần về throughput, tầng hạ tầng bên dưới "caching và cost"
- [Dao et al., "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" (ICLR 2024)](https://arxiv.org/abs/2307.08691), giảm chi phí ở tầng kernel, độc lập với prompt caching, nên đọc cùng với speculative decoding và GQA để có bức tranh đầy đủ về đường cong chi phí
