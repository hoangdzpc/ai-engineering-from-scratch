# Hybrid Memory: Vector + Graph + KV (Mem0)

> Mem0 (Chhikara et al., 2025) coi memory là ba kho lưu trữ chạy song song, vector cho độ tương đồng ngữ nghĩa (semantic similarity), KV cho tra cứu fact nhanh, graph cho suy luận quan hệ giữa các entity. Một lớp scoring hợp nhất (fuse) cả ba khi retrieval. Đây là chuẩn production năm 2026 cho external memory.

**Loại:** Build
**Ngôn ngữ:** Python (stdlib)
**Yêu cầu trước:** Phase 14 · 07 (MemGPT), Phase 14 · 08 (Letta Blocks)
**Thời gian:** ~75 phút

## Mục tiêu học tập

- Giải thích vì sao chỉ dùng một kho lưu trữ duy nhất (chỉ vector, chỉ graph, hoặc chỉ KV) là không đủ cho agent memory.
- Nêu tên ba kho lưu trữ song song của Mem0 và mỗi kho tối ưu cho việc gì.
- Mô tả fusion scoring của Mem0, relevance, importance, recency, và vì sao đó là một tổng có trọng số (weighted sum) chứ không phải một hệ thống phân cấp (hierarchy).
- Cài đặt một hệ memory ba-kho-lưu-trữ đơn giản (toy) bằng stdlib với hàm `add()` ghi vào cả ba kho và hàm `search()` hợp nhất kết quả.

## Vấn đề

Một kho lưu trữ duy nhất sẽ sai với ít nhất hai trong ba loại truy vấn:

- **Semantic similarity** , "tuần trước chúng ta đã bàn gì về agent drift?" Vector thắng; KV và graph bỏ lỡ.
- **Fact lookup** , "số điện thoại của user là gì?" KV thắng; vector thì lãng phí, graph thì quá mức cần thiết (overkill).
- **Relationship reasoning** , "những khách hàng nào chia sẻ chung một billing entity?" Graph thắng; vector và KV không thể trả lời.

Các agent production phát sinh cả ba loại truy vấn này trong cùng một phiên làm việc. Một memory chỉ dùng một kho lưu trữ luôn sai với hai trong ba loại đó. Đóng góp của Mem0 là nối cả ba kho lưu trữ đó lại phía sau một bề mặt `add`/`search` duy nhất, cùng với một hàm scoring hợp nhất chúng.

## Khái niệm

### Ba kho lưu trữ song song

Mem0 (arXiv:2504.19413, tháng 4/2025) khi gọi `add(text, user_id, metadata)`:

1. Trích xuất các fact ứng viên từ văn bản (một bước do LLM thực hiện).
2. Ghi mỗi fact vào vector store (dưới dạng embedding) để phục vụ semantic search.
3. Ghi mỗi fact vào KV store với khóa là (user_id, fact_type, entity) để tra cứu O(1).
4. Ghi mỗi fact vào graph store (Mem0g) dưới dạng các cạnh (edge) có kiểu (typed edges) để phục vụ truy vấn quan hệ.

Khi gọi `search(query, user_id)`:

1. Vector store trả về top-k theo cosine similarity của embedding.
2. KV store trả về các kết quả khớp trực tiếp dựa trên (user_id, type, entity) suy ra từ truy vấn.
3. Graph store trả về subgraph có thể tới được từ các entity trong truy vấn.
4. Một lớp scoring hợp nhất cả ba nguồn kết quả trên.

### Fusion scoring

```
score = w_relevance * relevance(q, record)
      + w_importance * importance(record)
      + w_recency * recency(record)
```

- **Relevance** , cosine của vector, khớp chính xác (exact match) của KV, trọng số đường đi (path weight) của graph.
- **Importance** , được gắn nhãn tại thời điểm ghi hoặc được học (một số fact quan trọng hơn: tên, ID, chính sách).
- **Recency** , suy giảm theo hàm mũ (exponential decay) tính từ thời điểm ghi hoặc đọc gần nhất.

Các trọng số (weight) được tinh chỉnh riêng cho từng sản phẩm. `w_recency` cao hơn cho chat agent; `w_importance` cao hơn cho compliance agent; `w_relevance` cao hơn cho retrieval agent.

### Mem0g và suy luận theo thời gian (temporal reasoning)

Mem0g bổ sung một bộ phát hiện xung đột (conflict detector). Khi một fact mới mâu thuẫn với một cạnh (edge) đã tồn tại, cạnh cũ được đánh dấu là không hợp lệ (invalid) nhưng không bị xóa. Các truy vấn theo thời gian ("thành phố của user vào tháng Ba là gì?") sẽ duyệt qua subgraph hợp lệ-tại-thời-điểm-đó (valid-at-time).

Đây chính là hành vi đạt chuẩn compliance mà pattern invalidation của Letta khái quát hóa.

### Các con số benchmark

Bài báo Mem0 báo cáo (2025):

- **LoCoMo** (long-form conversation memory): 91.6
- **LongMemEval** (long-horizon episodic memory): 93.4
- **BEAM 1M** (benchmark memory 1 triệu token): 64.1

Các baseline so sánh (LLM full-context 128k, vector store phẳng (flat), KV phẳng) đều thua kém từ 10+ điểm trở lên. Benchmark một mình nó không đủ để biện minh cho lựa chọn thiết kế, hình thái vận hành (operational shape) mới là yếu tố quyết định, nhưng các con số này cho thấy thiết kế fusion không phải là sai số làm tròn (rounding error).

### Phân loại scope (scope taxonomy)

Mem0 chia memory theo scope:

- **User memory** , tồn tại xuyên suốt các phiên, gắn khóa theo `user_id`.
- **Session memory** , chỉ tồn tại trong một thread.
- **Agent memory** , trạng thái riêng của từng agent instance.

Mỗi lần ghi phải chọn một scope. Việc retrieval có thể truy vấn xuyên các scope với trọng số riêng cho từng scope. Trộn lẫn các scope một cách tùy tiện chính là nguyên nhân dẫn đến các sự cố kiểu "assistant kể cho Alice nghe về project của Bob".

### Những điểm pattern này dễ sai

- **Embedding drift.** Kết quả vector nhìn có vẻ đúng trong vài trăm truy vấn đầu tiên sẽ suy giảm chất lượng khi corpus phình to. Hãy bổ sung việc re-embedding định kỳ cho top-N bản ghi được dùng nhiều nhất.
- **KV schema creep.** `(user_id, type, entity)` trông đơn giản cho đến khi mỗi team tự thêm `type` riêng của mình. Hãy audit tập hợp `type` này theo quý.
- **Graph explosion.** Chỉ một bộ extractor nhiễu (noisy) cũng có thể thêm 50 cạnh mỗi message. Hãy giới hạn số cạnh được ghi mỗi lần gọi `add`; loại bỏ các cạnh có độ tin cậy thấp.

## Thực hành

`code/main.py` cài đặt pattern ba-kho-lưu-trữ bằng stdlib:

- `VectorStore` , độ tương đồng dựa trên token-overlap đơn giản, đóng vai trò thay thế cho embedding.
- `KVStore` , dict với khóa `(user_id, fact_type, entity)`.
- `GraphStore` , các cạnh có kiểu (subject, relation, object, valid).
- `Mem0` , facade cấp cao nhất với `add()`, `search()`, fusion scoring, và retrieval có nhận biết scope (scope-aware).
- Một trace minh họa trên một cuộc hội thoại nhiều user, nhiều session.

Chạy thử:

```
python3 code/main.py
```

Output sẽ hiển thị ba đường truy hồi (recall path) riêng biệt cộng với top-k đã được hợp nhất. Hãy thử đổi các trọng số scoring ở đầu hàm `main()` và quan sát thứ hạng thay đổi.

## Ứng dụng thực tế

- **Mem0 (Apache 2.0)** , sẵn sàng cho production. Tự host với Postgres + Qdrant + Neo4j, hoặc dùng bản cloud được quản lý (managed).
- **Letta** , kiến trúc ba tầng core/recall/archival; tự mang theo vector và graph backend của riêng bạn.
- **Zep** , giải pháp thương mại thay thế với knowledge graph theo thời gian (temporal KG) và trích xuất fact.
- **Custom builds** , khi bạn cần kiểm soát chính xác bộ extractor (cho compliance) hoặc trọng số fusion (cho voice agent, nơi recency chiếm ưu thế).

## Triển khai

`outputs/skill-hybrid-memory.md` tạo ra một scaffold memory ba-kho-lưu-trữ với bộ fusion scorer, phân loại scope, và cơ chế invalidation theo thời gian đã được nối sẵn.

## Bài tập

1. Thay thế toy vector similarity bằng một mô hình embedding thật (sentence-transformers, Ollama, OpenAI embeddings). Đo recall@10 trên một cuộc hội thoại dài tổng hợp (synthetic). Thứ hạng có bị trôi (drift) sau 1000 lần ghi không?
2. Thêm một truy vấn theo thời gian: `search(query, as_of=timestamp)`. Chỉ trả về các bản ghi hợp lệ tại hoặc trước thời điểm đó. Kho lưu trữ nào cần nhiều công sức nhất để làm việc này?
3. Cài đặt một bộ phát hiện xung đột (conflict detector): nếu một fact mới đến mâu thuẫn với một cạnh graph, hãy vô hiệu hóa cạnh cũ và ghi log cả hai. Kiểm thử với "user lives in Berlin" -> "user lives in Lisbon."
4. Chuyển bộ fusion scorer để bao gồm thêm chiều `user_feedback` (thumbs-up trên các bản ghi được truy hồi). Làm sao để ngăn việc "chơi gian" (gaming), tức agent chỉ trả về những bản ghi mà nó đã từng được thích?
5. Đọc tài liệu Mem0 (`docs.mem0.ai`). Chuyển toy này sang dùng các lệnh gọi client `mem0`. So sánh chất lượng retrieval trên cùng bộ 20 câu truy vấn kiểm thử.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Hybrid memory | "Vector cộng graph cộng KV" | Ba kho lưu trữ được ghi song song, hợp nhất khi retrieval |
| Fact extraction | "Memory ingestion" | Bước dùng LLM để tách văn bản thành các bộ ba (entity, relation, fact) |
| Fusion scoring | "Relevance ranking" | Tổng có trọng số của relevance, importance, recency |
| Scope | "Memory namespace" | user / session / agent , quyết định ai thấy được gì |
| Mem0g | "Memory graph" | Các cạnh có kiểu, kèm tính hợp lệ theo thời gian, dùng cho truy vấn quan hệ |
| Temporal invalidation | "Soft delete" | Đánh dấu các cạnh bị mâu thuẫn là không hợp lệ; không bao giờ xóa |
| Embedding drift | "Retrieval rot" | Chất lượng vector suy giảm khi corpus phình to; cần re-embed định kỳ |

## Đọc thêm

- [Chhikara et al., Mem0 (arXiv:2504.19413)](https://arxiv.org/abs/2504.19413) , bài báo gốc
- [Mem0 docs](https://docs.mem0.ai/platform/overview) , API production, SDK, bản cloud được quản lý
- [Packer et al., MemGPT (arXiv:2310.08560)](https://arxiv.org/abs/2310.08560) , thiết kế virtual-context tiền nhiệm
- [Letta, Memory Blocks blog](https://www.letta.com/blog/memory-blocks) , thiết kế ba tầng anh em cùng dòng
