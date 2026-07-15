# Agent Economies, Token Incentives, Reputation

> Các autonomous agent hoạt động dài hạn (đường cong công việc 1 giờ đến 8 giờ của METR) cần có economic agency. **5-layer stack** đang nổi lên là: **DePIN** (physical compute) → **Identity** (W3C DIDs + reputation capital) → **Cognition** (RAG + MCP) → **Settlement** (account abstraction) → **Governance** (Agentic DAOs). Các production agent-incentive network hiện có gồm **Bittensor** (TAO subnets thưởng cho các model chuyên biệt theo task), **Fetch.ai / ASI Alliance** (ASI-1 Mini LLM + FET token), và **Gonka** (transformer-based PoW tái phân bổ compute cho các tác vụ AI có ích). Về mặt học thuật: LaMAS phi tập trung tại AAMAS 2025 dùng **Shapley-value credit attribution** để thưởng công bằng cho các agent đóng góp; bài "Mechanism design for large language models" của Google Research đề xuất **token auctions** với cơ chế trả second-price dưới monotone aggregation. Bài học này xây dựng một agent marketplace tối giản, áp dụng Shapley-value credit attribution cho một multi-agent pipeline, và chạy một second-price token auction để cơ chế lý thuyết trò chơi trở nên cụ thể, dễ hình dung.

**Type:** Learn
**Languages:** Python (stdlib)
**Prerequisites:** Phase 16 · 16 (Negotiation and Bargaining), Phase 16 · 09 (Parallel Swarm Networks)
**Time:** ~75 minutes

## Problem

Multi-agent system trở nên phức tạp khi các agent cùng tạo ra giá trị chung nhưng cần được thưởng riêng lẻ. Các cơ chế cổ điển, chẳng hạn chia đều hay "ai đóng góp cuối cùng thì lấy hết", đều không công bằng hoặc dễ bị lợi dụng. Việc thưởng theo coalition bằng Shapley value công bằng về bản chất nhưng lại tốn kém để tính toán. Các nghiên cứu năm 2025-2026 đưa ra những xấp xỉ hữu ích: Shapley sampling, auction dựa trên monotone aggregation, và reputation on-chain tích lũy từ các đóng góp đã được xác nhận.

Ngoài credit attribution, lĩnh vực này đã chuyển sang các economic agent thực sự: Bittensor TAO thưởng cho compute khai thác (mining) để fine-tune các model chuyên biệt theo subnet, Fetch.ai/ASI thưởng việc sử dụng ASI-1 Mini LLM bằng FET token, Gonka tái phân bổ transformer proof-of-work cho các tác vụ AI có ích. Các agent giao dịch tự động đã tồn tại ngay hôm nay; vấn đề còn lại là làm sao để căn chỉnh incentive cho đúng.

Bài học này coi agent economies là một họ vấn đề cụ thể, gồm credit attribution, mechanism design, và reputation, và xây dựng từng phần với lượng toán học tối thiểu để các ý tưởng thực sự đọng lại.

## Concept

### 5-layer agent-economy stack

1. **DePIN (physical compute).** Hạ tầng phi tập trung cho thuê GPU, storage, bandwidth. Bittensor subnets, Render Network, Akash. Không dành riêng cho agent, nhưng agent sử dụng nó.
2. **Identity.** W3C Decentralized Identifiers (DIDs) cho mỗi agent một ID bền vững, độc lập với bất kỳ nền tảng nào. Reputation tích lũy vào DID. Agent Network Protocol (ANP) dùng DID làm discovery layer.
3. **Cognition.** Vòng lặp reasoning của agent: LLM + RAG + MCP. Đây là phần mà các phase khác xây dựng.
4. **Settlement.** Account abstraction (ERC-4337) cho phép agent trả gas từ số dư của chính nó mà không cần giữ ETH. Agent có thể trả tiền cho dịch vụ, cho nhau, hoặc cho compute.
5. **Governance.** Agentic DAOs: cấu trúc quản trị nơi con người *và* agent cùng vote về các thay đổi giao thức, với quyền vote gắn liền với reputation.

Không phải hệ thống production nào cũng dùng đủ cả năm layer. Bittensor dùng layer 1, 2, một phần 3, một phần 4, không dùng layer 5. Các agent của OpenAI chỉ dùng layer 3. Stack này là một bản đồ tham chiếu, không phải một yêu cầu bắt buộc.

### Bittensor, Fetch.ai, Gonka, cái gì đang thực sự chạy

**Bittensor (TAO).** Subnets là các tác vụ chuyên biệt (language modeling, image generation, forecasting). Miners nộp model output. Validators xếp hạng chúng; điểm số theo stake-weighted quyết định phân phối phần thưởng TAO. Mỗi subnet có cách đánh giá riêng. Bài học kinh tế ở đây là: trả tiền cho chất lượng output theo task cụ thể, không phải theo compute đã dùng.

**Fetch.ai / ASI Alliance.** ASI-1 Mini LLM chạy trên network của Fetch.ai; người dùng trả FET token cho inference. Câu chuyện "agent như các peer" ở đây rõ nét hơn: một agent trên Fetch có thể gọi agent khác để làm một task và trả bằng FET.

**Gonka.** Transformer proof-of-work: "công việc" ở đây là các forward pass của transformer. Miners kiếm được bằng cách chạy các tác vụ inference có đáp án đúng đã biết (từ training data). Đây là loại PoW tạo ra giá trị tài nguyên thực, thay vì PoW dựa trên hash.

Cả ba đều đã ở mức production-grade tính đến tháng 4/2026. Cách phân phối phần thưởng khác nhau. Bittensor thưởng chất lượng tương đối theo đánh giá của validator trong subnet; Fetch thưởng utility đo bằng người dùng trả tiền thực tế; Gonka thưởng công việc inference có thể xác minh được.

### Shapley-value credit attribution

Ba agent cùng hợp tác trên một task. Output đạt điểm 0.8. Ai đóng góp bao nhiêu?

Shapley value: cách phân bổ credit duy nhất thỏa mãn bốn tiên đề (efficiency, symmetry, linearity, null). Với agent `i`:

```
shapley(i) = (1/N!) * sum over all orderings O of (v(S_i_O ∪ {i}) - v(S_i_O))
```

trong đó `S_i_O` là tập các agent đứng trước `i` trong thứ tự `O`. Trên thực tế: liệt kê tất cả các hoán vị, ghi lại đóng góp biên (marginal contribution) của mỗi agent trong mỗi hoán vị, rồi lấy trung bình.

Với N=3 agent, có 6 hoán vị. Với N=10, con số này là 3.6 triệu, nên trên thực tế người ta sample các thứ tự thay vì liệt kê hết.

### Second-price auction cho aggregation

Google Research (bài "Mechanism design for large language models") đề xuất second-price token auction để aggregate các LLM output. Thiết lập: N agent, mỗi agent đề xuất một completion; mỗi agent có một giá trị riêng (private value) cho việc được chọn. Auctioneer chọn đề xuất có giá trị cao nhất và trả theo giá trị *cao thứ nhì*. Dưới điều kiện monotone aggregation (giá trị phụ thuộc vào đề xuất nào được chọn, không phụ thuộc vào có bao nhiêu bid), cơ chế này là truthful, tức các agent sẽ bid đúng giá trị thật của mình.

Tại sao điều này quan trọng với các hệ thống LLM: bạn có thể outsource các tác vụ completion cho nhiều agent với mức giá khác nhau; auction sẽ chọn ra cái tốt nhất + trả tiền công bằng, và các agent không có động cơ để khai báo sai.

### Reputation capital

Một điểm reputation gắn với DID được tích lũy từ các đóng góp đã được xác nhận. Một quy tắc cập nhật đơn giản:

```
rep(i, t+1) = alpha * rep(i, t) + (1 - alpha) * contribution_quality(i, t)
```

Với decay factor `alpha` gần bằng 1. Reputation:

- Đọc thì rẻ khi dùng cho quyết định routing ("gửi task khó cho agent có rep cao").
- Giả mạo thì đắt (vì tích lũy theo thời gian, gắn với DID).
- Có thể bị slash: các đóng góp không qua được verification sẽ bị trừ điểm.

### LaMAS phi tập trung tại AAMAS 2025

Đề xuất LaMAS (AAMAS 2025) kết hợp: DID identity, Shapley-value credit attribution, và một cơ chế auction đơn giản. Luận điểm chính: phi tập trung hóa bước credit attribution giúp hệ thống có thể audit được và miễn nhiễm với thao túng từ một điểm duy nhất (single-point manipulation).

### Chỗ mà kinh tế học này sụp đổ

- **Thao túng price oracle.** Nếu hàm credit có thể bị "chơi" (gamed), agent sẽ chơi nó. Mọi cơ chế đều cần một bài test đối kháng (adversarial test).
- **Sybil attacks.** Một operator dựng lên N agent giả để thổi phồng đóng góp của chính mình. DID làm chậm nhưng không ngăn được điều này; chi phí giả mạo reputation mới là biện pháp giảm thiểu.
- **Chi phí verification.** Credit attribution chỉ công bằng bằng đúng mức độ tin cậy của verifier. Nếu verification rẻ (một LLM nhỏ), nó có thể bị lợi dụng; nếu đắt (hội đồng con người), hệ thống không scale được.
- **Rủi ro pháp lý (regulatory overhang).** Agent economies giao thoa với quy định tài chính. Tính đến 2026, Bittensor, Fetch, và Gonka đều hoạt động trong vùng xám pháp lý ở một số khu vực tài phán.

### Khi nào agent economies thực sự hợp lý

- **Mạng lưới mở với nhiều operator khác nhau.** Không có một đội duy nhất kiểm soát toàn bộ agent.
- **Output có thể xác minh được.** Không có verification thì credit attribution chỉ là đoán mò.
- **Workflow dài hạn.** Các task one-shot không hưởng lợi gì từ việc tích lũy reputation.
- **Thanh toán bằng token khả thi về mặt pháp lý** tại khu vực tài phán của bạn.

Trong các hệ thống nội bộ doanh nghiệp (closed corporate systems), kinh tế học nhường chỗ cho cách phân bổ đơn giản hơn (manager giao việc, metric chỉ mang tính nội bộ). Mảng lý thuyết kinh tế này chủ yếu áp dụng cho các mạng lưới mở.

## Build It

`code/main.py` triển khai:

- `shapley(value_fn, agents)`, tính Shapley chính xác bằng cách liệt kê hết, dùng cho N nhỏ.
- `second_price_auction(bids)`, cơ chế truthful; người thắng trả giá cao thứ nhì.
- `Reputation`, reputation gắn với DID có exponential decay và slashing.
- Demo 1: ba agent hợp tác, Shapley chính xác phân bổ credit.
- Demo 2: năm agent đấu giá cho một task slot; second-price auction chọn người thắng + mức thanh toán.
- Demo 3: 100 vòng giao task cho các agent có rep khác nhau; routing theo rep-weighted vượt trội so với random.

Run:

```
python3 code/main.py
```

Expected output: các Shapley value cho từng agent; kết quả auction cho thấy trạng thái cân bằng truthful-bid; routing theo rep-weighted cho thấy mức tăng chất lượng 10-20% so với random sau giai đoạn warmup.

## Use It

`outputs/skill-economy-designer.md` thiết kế một agent economy tối giản: chọn identity layer, cơ chế credit attribution, cơ chế thanh toán, quy tắc reputation.

## Ship It

Vận hành một agent economy vào năm 2026:

- **Bắt đầu với reputation, không phải token.** Reputation rẻ để triển khai và tự thân đã có giá trị; token thêm vào độ phức tạp pháp lý và kinh tế.
- **Verify trước khi reward.** Không bao giờ phân phối credit mà thiếu một bước verification độc lập. Chất lượng tự khai báo sẽ dẫn đến các trò chơi kiểu sybil.
- **Shapley-sample, không phải Shapley-exact.** Sample 100-1000 thứ tự; liệt kê chính xác không scale được.
- **Giới hạn decay factor và đặt sàn cho reputation.** Decay không giới hạn sẽ xóa sổ những người đóng góp hợp lệ; decay quá chậm lại thưởng cho các agent có rep cao nhưng đã cũ (stale).
- **Audit cơ chế theo kiểu đối kháng.** Chạy các kịch bản red-team trước khi mở mạng lưới. Mọi cơ chế đều có lý thuyết trò chơi riêng; bạn muốn tìm ra lỗ hổng, không phải kẻ tấn công.

## Exercises

1. Chạy `code/main.py`. Xác nhận các Shapley value cộng lại bằng tổng giá trị (tiên đề efficiency). Thay đổi hàm value; các phân bổ Shapley có thay đổi theo hướng như kỳ vọng không?
2. Triển khai Shapley *sampling* (Monte Carlo trên K thứ tự). K ảnh hưởng thế nào đến độ chính xác của xấp xỉ? So sánh với kết quả exact khi N=4.
3. Triển khai một bước coalition-forming trước auction: các agent có thể hợp nhất thành đội và bid như một đơn vị. Những coalition nào được hình thành? Kết quả có Pareto-tốt hơn so với bid riêng lẻ không?
4. Đọc bài mechanism-design của Google Research. Xác định một giả định mà nếu bị vi phạm sẽ phá vỡ tính truthfulness. Failure mode đó trông như thế nào trong bối cảnh LLM?
5. Đọc paper LaMAS phi tập trung tại AAMAS 2025. Triển khai bước Shapley của họ trên 10 agent với một task tổng hợp (synthetic). Tính exact mất bao lâu? Sampling với 100 lần rút mẫu gần với kết quả đó đến mức nào?

## Key Terms

| Term | What people say | What it actually means |
|------|----------------|------------------------|
| DePIN | "Decentralized physical infrastructure" | Compute/storage/bandwidth được incentivize bằng token. Bittensor, Akash, Render. |
| DID | "Decentralized identifier" | Spec W3C cho ID có thể mang theo được. Reputation của agent gắn với DID, không gắn với một nền tảng. |
| ERC-4337 | "Account abstraction" | Các contract account có thể tài trợ gas, cho phép agent thanh toán. |
| Shapley value | "Fair credit attribution" | Cách phân bổ duy nhất thỏa mãn efficiency, symmetry, linearity, null. |
| Second-price auction | "Vickrey auction" | Cơ chế truthful: người thắng trả giá cao thứ nhì. Tương thích với monotone aggregation. |
| Reputation capital | "Accumulated quality score" | Điểm số gắn với DID, tích lũy từ các đóng góp đã xác nhận; suy giảm theo thời gian. |
| Agentic DAO | "Agents + humans govern" | DAO có agent là cử tri hạng nhất (first-class voters), quyền vote gắn với reputation. |
| TAO / FET / GPU credits | "Token denominations" | Bittensor TAO, Fetch.ai FET, các token DePIN khác nhau. |

## Further Reading

- [The Agent Economy](https://arxiv.org/abs/2602.14219) — khảo sát năm 2026 về 5-layer agent-economy stack
- [Google Research — Mechanism design for large language models](https://research.google/blog/mechanism-design-for-large-language-models/) — token auctions với monotone aggregation
- [AAMAS 2025 — decentralized LaMAS](https://www.ifaamas.org/Proceedings/aamas2025/pdfs/p2896.pdf) — Shapley-value credit attribution
- [Bittensor TAO documentation](https://docs.bittensor.com/) — cấu trúc subnet và phân phối phần thưởng
- [Fetch.ai / ASI Alliance](https://fetch.ai/) — ASI-1 Mini LLM và FET token
- [W3C Decentralized Identifiers (DIDs) spec](https://www.w3.org/TR/did-core/) — nền tảng identity
