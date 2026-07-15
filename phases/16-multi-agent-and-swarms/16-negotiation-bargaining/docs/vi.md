# Negotiation and Bargaining (Đàm phán và mặc cả)

> Các agent đàm phán về resource, giá cả, phân bổ task, và điều khoản. Bộ benchmark năm 2026 cho thấy rất rõ ràng: NegotiationArena (arXiv:2402.05863) chứng minh LLM có thể cải thiện payoff khoảng 20% bằng cách thao túng persona ("desperation" - sự tuyệt vọng); "Measuring Bargaining Abilities" (arXiv:2402.15813) chỉ ra rằng vai buyer khó hơn seller và việc tăng scale không giúp ích gì cả, **OG-Narrator** (offer generator tất định + LLM narrator) của họ đã đẩy deal rate từ 26.67% lên 88.88%; Large-Scale Autonomous Negotiation Competition (arXiv:2503.06416) chạy khoảng 180 nghìn cuộc đàm phán và phát hiện rằng các agent **che giấu chain-of-thought** thắng bằng cách giấu reasoning khỏi đối phương; Bhattacharya et al. 2025 dựa trên các chỉ số của Harvard Negotiation Project xếp hạng Llama-3 hiệu quả nhất, Claude-3 hung hăng nhất, GPT-4 công bằng nhất. Bài học này triển khai Contract Net Protocol (tổ tiên của FIPA, Lesson 02), nối một buyer/seller kiểu LLM, chạy một phiên bản phân rã kiểu OG-Narrator, và đo lường deal rate thay đổi thế nào theo từng lựa chọn cấu trúc.

**Loại:** Học + Thực hành (Learn + Build)
**Ngôn ngữ:** Python (stdlib)
**Kiến thức cần có trước:** Phase 16 · 02 (FIPA-ACL Heritage), Phase 16 · 09 (Parallel Swarm Networks)
**Thời lượng:** ~75 phút

## Vấn đề

Hai agent cần thống nhất một mức giá. Nếu để tự do với các prompt ngôn ngữ thuần túy, các LLM giai đoạn 2024-2026 chốt deal với tỷ lệ thấp đến bất ngờ (~27% trên các phi vụ mặc cả được tham số hóa chặt chẽ trong arXiv:2402.15813). Việc tăng scale không giải quyết được vấn đề: GPT-4 không tốt hơn GPT-3.5 về mặt cấu trúc trong việc mặc cả; nó chỉ giỏi hơn *ngôn ngữ* của việc mặc cả.

Vấn đề gốc rễ là LLM gộp chung hai công việc, đó là quyết định offer và narrate (thuật lại/diễn giải) offer. OG-Narrator đã tách hai việc này ra: một offer generator tất định tính toán các bước dịch chuyển số học; LLM chỉ narrate thôi. Deal rate nhảy vọt lên ~89%.

Điều này phản chiếu một phát hiện kinh điển trong multi-agent: tách rời cơ chế (mechanism) khỏi lớp giao tiếp (communication layer) sẽ thắng. Contract Net Protocol (FIPA, 1996; Smith, 1980) là cơ chế task-market tham chiếu. Cắm một LLM vào vị trí narration và bạn có một task market vận hành bằng LLM hiện đại.

## Khái niệm

### Contract Net, trong một đoạn văn

Contract Net Protocol của Smith năm 1980: một **manager** phát đi một **call for proposals (cfp)**; các **bidder** phản hồi bằng message **propose** chứa offer của họ; manager chọn ra người thắng và gửi **accept-proposal** cho người thắng cùng **reject-proposal** cho những người thua. Người thắng thực hiện công việc. Message tùy chọn: **refuse** (bidder từ chối đề xuất). FIPA đã hệ thống hóa điều này thành interaction protocol có tên `fipa-contract-net`.

### Vì sao OG-Narrator thắng

"Measuring Bargaining Abilities of Language Models" (arXiv:2402.15813) quan sát thấy rằng:

- LLM thường phá vỡ luật chơi mặc cả (đưa offer với giá vô nghĩa, bỏ qua ZOPA của phía bên kia).
- Chúng anchor (neo giá) kém (chấp nhận offer đầu tiên tồi tệ; counter-offer ở các mức mang tính biểu tượng hơn là chiến lược).
- Chỉ tăng scale không sửa được các vấn đề này. Các model lớn hơn tạo ra ngôn ngữ hợp lý hơn nhưng vẫn mắc lỗi chiến lược tương tự.

Sự phân rã của OG-Narrator:

```
           ┌──────────────────┐        ┌──────────────────┐
  state  → │ offer generator  │ price → │  LLM narrator    │ → message
           │  (deterministic) │        │  (writes the     │
           │                  │        │   human-style    │
           └──────────────────┘        │   accompaniment) │
                                       └──────────────────┘
```

Offer generator là một chiến lược đàm phán kinh điển: một mô hình Rubinstein bargaining, một chiến lược Zeuthen, hoặc một tit-for-tat đơn giản trên giá. LLM narrate. Message chứa mức giá tất định cùng phần đóng khung bằng ngôn ngữ tự nhiên.

Deal rate nhảy vọt bởi vì:
- Giá luôn nằm trong bargaining zone (vùng mặc cả).
- Các anchor mang tính chiến lược, không phải cảm tính.
- LLM làm đúng việc nó giỏi: viết.

### Các phát hiện từ NegotiationArena

arXiv:2402.05863 cung cấp benchmark chuẩn mực. Các phát hiện nổi bật:

- LLM có thể cải thiện payoff khoảng 20% bằng cách đóng vai persona ("Tôi đang tuyệt vọng cần bán món này trước thứ Sáu") - thao túng persona là một chiến thuật có thật.
- Các agent công bằng/hợp tác bị các agent đối kháng khai thác; phòng thủ đòi hỏi phải chủ động thế thủ ngược lại (counter-posturing).
- Các cặp đối xứng (symmetric pair-ups) hội tụ về kết quả bất bình đẳng trên khoảng 40% các kịch bản benchmark.

Đây không phải là "LLM là những nhà đàm phán tồi." Đây là "LLM đàm phán quá giống con người, bao gồm cả những phần dễ bị khai thác."

### Che giấu chain-of-thought (CoT concealment)

Large-Scale Autonomous Negotiation Competition (arXiv:2503.06416) đã chạy khoảng 180 nghìn cuộc đàm phán qua rất nhiều chiến lược LLM. Những kẻ chiến thắng che giấu reasoning của họ khỏi đối phương:

- Nếu một agent in ra "Tôi chỉ chấp nhận tối đa $75; giá reservation của tôi là $70" vào một scratchpad công khai, đối thủ sẽ đọc được nó.
- Những kẻ chiến thắng tính toán chiến lược một cách riêng tư; kênh output chỉ chứa offer và phần narration tối thiểu cần thiết.

Đây là tiếng vọng năm 2026 của lý thuyết trò chơi kinh điển (Aumann 1976 về rationality và information): tiết lộ giá trị định giá riêng tư (private valuation) của bạn sẽ tốn payoff. LLM không tự nhiên hiểu điều này và sẵn sàng gõ ra mức reservation của mình trong các reasoning trace mà rồi trở nên hiển thị với đối phương.

Bài học kỹ thuật: tách biệt context của private scratchpad khỏi context của public message. Không phải là tùy chọn.

### Bhattacharya et al. 2025, xếp hạng model

Dựa trên các chỉ số của Harvard Negotiation Project (đàm phán nguyên tắc, tôn trọng BATNA, có qua có lại về lợi ích):

- **Llama-3** hiệu quả nhất trong việc chốt được các thương vụ (deal rate + payoff).
- **Claude-3** là nhà đàm phán hung hăng nhất (anchor cao, nhượng bộ muộn).
- **GPT-4** công bằng nhất (phương sai payoff nhỏ nhất giữa các cặp đấu).

Đây là một snapshot của năm 2025. Vấn đề không phải là model nào thắng vào tháng 4/2026, mà là các base model khác nhau có phong cách đàm phán mang tính bền vững. Các ensemble hỗn hợp (Lesson 15) coi đây là một nguồn tạo sự đa dạng.

### Phân bổ task qua Contract Net + LLM

Cách tái sử dụng hiện đại của Contract Net cho multi-agent LLM:

1. Manager agent phân rã một task thành các đơn vị.
2. Phát đi `cfp` kèm mô tả task tới các worker agent.
3. Mỗi worker trả về một offer: `(price, eta, confidence)` trong đó price có thể là token, đơn vị compute, hoặc đô la.
4. Manager chọn người thắng (một hoặc nhiều, tùy task) và trao thưởng.
5. Các worker bị từ chối được tự do đấu thầu cho các task khác.

Điều này scale tốt vượt qua 100 worker vì việc phối hợp là broadcast-and-respond (phát và phản hồi), không phải chat đồng bộ. Được dùng trong production: các pattern orchestration của Microsoft Agent Framework, một số triển khai LangGraph.

### LLM-Stakeholders Interactive Negotiation

NeurIPS 2024 (https://proceedings.neurips.cc/paper_files/paper/2024/file/984dd3db213db2d1454a163b65b84d08-Paper-Datasets_and_Benchmarks_Track.pdf) giới thiệu các trò chơi đa bên có thể chấm điểm (multi-party scorable games) với **secret scores** (điểm số bí mật) và **minimum-acceptance thresholds** (ngưỡng chấp nhận tối thiểu). Mỗi stakeholder có utility (lợi ích) riêng tư; LLM phải suy luận ra chúng từ các message. Đây là sự tổng quát hóa của mặc cả song phương lên việc hình thành liên minh (coalition formation) N bên. Có liên quan cho các task market production với năng lực worker đa dạng.

### Quy tắc narration-vs-mechanism

Xuyên suốt tất cả các benchmark đàm phán 2024-2026, quy tắc kỹ thuật nhất quán là:

> Hãy để LLM narrate. Đừng để LLM tính toán offer.

Nếu offer cần phải là một con số (giá, ETA, số lượng), hãy sinh nó một cách tất định từ negotiation state và để LLM tạo phần đóng khung (framing). Nếu offer cần phải là một cấu trúc đề xuất (phân rã task, phân công vai trò), hãy để LLM soạn thảo nó, nhưng phải validate nó theo một schema và kiểm tra ràng buộc trước khi gửi.

## Thực hành (Build It)

`code/main.py` triển khai:

- `ContractNetManager`, `ContractNetTask`, `Bid` - manager + các bidder, phát cfp, thu thập proposal, trao thưởng.
- `og_narrator_bargain(state, rng)` - buyer kiểu OG-Narrator: nhượng bộ kiểu Zeuthen tất định hướng về điểm giữa.
- `seller_response(state, rng)` - chính sách counter-offer tất định của seller (chân lý cấu trúc nền tảng cho cả hai phong cách).
- `naive_llm_bargain(state, rng)` - mô phỏng một bargainer thuần LLM: chọn giá với phương sai cao, thường nằm ngoài ZOPA.
- Đo lường: deal rate qua 1000 lần thử với giá reservation mới được lấy mẫu cho mỗi lần thử.

Chạy:

```
python3 code/main.py
```

Output kỳ vọng: deal rate của naive-LLM ~65-75%; deal rate của OG-Narrator ~85-95%; khoảng cách 15-25 điểm chính là lợi thế cấu trúc của việc phân rã việc sinh offer khỏi narration. Kèm theo một ví dụ phân bổ task-market Contract Net với ba bidder và một task.

## Áp dụng (Use It)

`outputs/skill-bargainer-designer.md` thiết kế một giao thức mặc cả: ai sinh offer (tất định hay LLM), ai narrate, các private scratchpad tách biệt với public message như thế nào, và deal rate được giám sát ra sao.

## Triển khai (Ship It)

Checklist mặc cả cho production:

- **Tách biệt scratchpad.** State riêng tư không bao giờ chạm tới context của đối phương. Đây là điều không thể thương lượng (non-negotiable).
- **Sinh offer tất định.** Giá, số lượng, ETA: hãy tính toán, đừng prompt.
- **Validate tất cả các offer đến** theo một schema. Từ chối các offer nằm ngoài ZOPA ngay tại ranh giới protocol.
- **Giới hạn số vòng.** Tối đa 3-5 vòng; leo thang lên mediator (bên trung gian) khi bế tắc.
- **Đo lường deal rate và phương sai payoff** liên tục. Deal rate giảm là một triệu chứng, thường là do prompt bị trôi (prompt drift) hoặc một cuộc tấn công từ phía đối phương.
- **Ghi log tất cả các proposal bị từ chối** kèm lý do tất định. Với các Contract Net manager, các bidder thua cuộc cần hiểu vì sao.

## Bài tập

1. Chạy `code/main.py`. Xác nhận OG-Narrator thắng naive-LLM về deal rate. Thắng bao nhiêu?
2. Triển khai **cải thiện payoff dựa trên persona** (arXiv:2402.05863) - buyer đóng vai persona "tuyệt vọng cần mua trong tuần này" chỉ trong phần narration, offer generator giữ nguyên. Deal rate hay payoff có thay đổi không?
3. Triển khai việc **che giấu** chain-of-thought: duy trì một chuỗi private scratchpad không được truyền cho đối phương. Điều gì xảy ra nếu bạn vô tình để lộ nó (mô phỏng bằng cách hoán đổi các kênh)?
4. Mở rộng Contract Net thành một cuộc đấu giá N-bidder với reserve price (giá sàn). Khi tất cả các bid đều vượt quá reserve, manager quyết định giữa lowest-price (giá thấp nhất) và highest-quality (chất lượng cao nhất) như thế nào? Bạn chọn quy tắc trao thưởng nào và vì sao?
5. Đọc Bhattacharya et al. 2025 về các chỉ số của Harvard Negotiation Project. Triển khai hai bargainer với phong cách khác nhau (hung hăng vs công bằng). Đo lường phương sai payoff dưới các cặp đấu đối xứng và bất đối xứng.

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Contract Net | "Task market" | Smith 1980, FIPA 1996. cfp + propose + accept/reject. Task-market kinh điển. |
| ZOPA | "Zone of possible agreement" (vùng thỏa thuận khả dĩ) | Phần giao nhau giữa mức tối đa của buyer và mức tối thiểu của seller. Offer nằm ngoài vùng này không thể chốt được. |
| BATNA | "Best alternative to a negotiated agreement" (phương án thay thế tốt nhất nếu không đạt thỏa thuận) | Phương án dự phòng của bạn nếu deal này thất bại. Xác định giá reservation của bạn. |
| OG-Narrator | "Offer generator + narrator" | Phân rã: offer tất định, narration bằng LLM. |
| Zeuthen strategy | "Nhượng bộ tối thiểu hóa rủi ro" | Offer-generator kinh điển nhượng bộ dựa trên các giới hạn rủi ro. |
| Rubinstein bargaining | "Cân bằng alternating-offer" | Mô hình lý thuyết trò chơi cho mặc cả vô hạn kỳ (infinite-horizon) có chiết khấu. |
| CoT concealment | "Giấu reasoning của bạn" | Người thắng trong arXiv:2503.06416 giữ private scratchpad; kênh công khai chỉ hiển thị offer. |
| Persona manipulation | "Thế thủ cảm xúc" | arXiv:2402.05863: đạt ~20% tăng payoff nhờ persona kiểu tuyệt vọng/khẩn cấp. |

## Đọc thêm

- [NegotiationArena](https://arxiv.org/abs/2402.05863) - benchmark; các phát hiện về thao túng persona và khai thác
- [Measuring Bargaining Abilities of Language Models](https://arxiv.org/abs/2402.15813) - OG-Narrator và kết quả buyer-khó-hơn-seller
- [Large-Scale Autonomous Negotiation Competition](https://arxiv.org/abs/2503.06416) - ~180 nghìn cuộc đàm phán; chiến thắng nhờ chain-of-thought concealment
- [LLM-Stakeholders Interactive Negotiation (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/984dd3db213db2d1454a163b65b84d08-Paper-Datasets_and_Benchmarks_Track.pdf) - các trò chơi có thể chấm điểm đa bên với utility bí mật
- [Smith 1980 - The Contract Net Protocol](https://ieeexplore.ieee.org/document/1675516) - cơ chế kinh điển, IEEE Transactions on Computers
