# Di sản của FIPA-ACL và Speech Acts

> Trước MCP, trước A2A, đã từng có FIPA-ACL. Năm 2000, IEEE Foundation for Intelligent Physical Agents phê chuẩn một agent communication language với hai mươi performative, hai content language, và một tập interaction protocol, contract net, subscribe/notify, request-when. Nó mờ nhạt dần khỏi ngành công nghiệp vì phần chi phí ontology quá nặng nề so với web, nhưng làn sóng multi-agent system hồi sinh nhờ LLM lại đang lặng lẽ tái hiện thực các ý tưởng đó mà không có phần formal semantics: JSON contract đóng vai trò thay cho performative, ngôn ngữ tự nhiên đóng vai trò thay cho ontology. Bài học này đọc lại FIPA-ACL một cách nghiêm túc để bạn nhận ra quyết định nào trong các protocol 2026 là tái phát minh, quyết định nào thực sự mới, và ở đâu làn sóng hiện tại sẽ tái khám phá những vấn đề mà những năm 2000 đã giải quyết xong.

**Type:** Learn
**Languages:** Python (stdlib)
**Prerequisites:** Phase 16 · 01 (Why Multi-Agent)
**Time:** ~60 minutes

## Problem

Bức tranh agent-protocol năm 2026 rất bận rộn: MCP cho tool, A2A cho agent, ACP cho enterprise audit, ANP cho decentralized trust, NLIP cho nội dung ngôn ngữ tự nhiên, cộng thêm CA-MCP và hàng chục đề xuất nghiên cứu khác. Mỗi spec đều tự xưng là nền tảng.

Đọc kỹ thì phần lớn trong số đó đang tái khám phá một cây quyết định rất cụ thể đã hai mươi năm tuổi. Speech-act theory của Austin (1962) và Searle (1969) cho chúng ta ý tưởng "phát ngôn là hành động". KQML (1993) biến ý tưởng đó thành một wire protocol. FIPA-ACL (phê chuẩn năm 2000) tạo ra bản chuẩn hóa tham chiếu: hai mươi performative, các content language SL0/SL1, các interaction protocol cho contract-net và subscribe-notify. JADE và JACK là các nền tảng tham chiếu viết bằng Java. Nỗ lực này phai nhạt dần khoảng năm 2010 vì chi phí ontology quá nặng và web đang thắng thế.

Khi bạn nhìn vào `tools/call` của MCP, task lifecycle của A2A, hay shared context store của CA-MCP, thực chất bạn đang nhìn vào một phiên bản mềm hơn, JSON-native hơn của các quyết định FIPA. Biết được di sản này cho bạn biết hai điều: "cải tiến" mới nào thực ra là tái phát minh, và những kiểu thất bại cũ nào các spec mới sẽ tái khám phá.

## Concept

### Speech acts, tóm gọn trong một đoạn

Austin nhận ra rằng một số câu không mô tả thế giới, mà thay đổi thế giới. "Tôi hứa." "Tôi yêu cầu." "Tôi tuyên bố." Ông gọi đây là các performative utterance. Searle hình thức hóa thành năm nhóm: assertive, directive, commissive, expressive, declarative. KQML (Finin và cộng sự, 1993) biến điều này thành thứ vận hành được cho software agent: một message gồm một performative (hành động) cộng với content (nội dung của hành động đó). FIPA-ACL dọn dẹp các lỗ hổng của KQML và chuẩn hóa quanh hai mươi performative.

### Hai mươi performative của FIPA (danh sách một phần)

| Performative | Ý định |
|---|---|
| `inform` | "Tôi nói cho bạn biết P là đúng" |
| `request` | "Tôi yêu cầu bạn làm X" |
| `query-if` | "P có đúng không?" |
| `query-ref` | "Giá trị của X là gì?" |
| `propose` | "Tôi đề xuất chúng ta làm X" |
| `accept-proposal` | "Tôi chấp nhận đề xuất" |
| `reject-proposal` | "Tôi từ chối đề xuất" |
| `agree` | "Tôi đồng ý làm X" |
| `refuse` | "Tôi từ chối làm X" |
| `confirm` | "Tôi xác nhận P là đúng" |
| `disconfirm` | "Tôi phủ nhận P" |
| `not-understood` | "Message của bạn không parse được" |
| `cfp` | "Kêu gọi đề xuất (call for proposals) về X" |
| `subscribe` | "Báo cho tôi khi X thay đổi" |
| `cancel` | "Hủy X đang diễn ra" |
| `failure` | "Tôi đã thử X và thất bại" |

Danh sách đầy đủ nằm trong `fipa00037.pdf` (FIPA ACL Message Structure). Vấn đề không phải là học thuộc, mà là mỗi performative này đều tương ứng với một primitive mà một protocol LLM rồi sẽ thêm lại.

### Message FIPA-ACL kinh điển

```
(inform
  :sender       agent1@platform
  :receiver     agent2@platform
  :content      "((price IBM 83))"
  :language     SL0
  :ontology     finance
  :protocol     fipa-request
  :conversation-id   conv-42
  :reply-with   msg-17
)
```

Bảy trường mang phần envelope của protocol; một trường (`content`) mang phần payload. Các trường còn lại chính là những thứ bạn phải tái phát minh mỗi lần bạn gắn thêm retry, threading, và ontology vào một JSON protocol.

### Hai nền tảng legacy

**JADE** (Java Agent DEvelopment framework, 1999-2020s) là runtime tuân thủ FIPA được dùng nhiều nhất. Agent kế thừa một base class, trao đổi ACL message, chạy trong container, và phối hợp bằng "behavior". Thư viện interaction-protocol đi kèm gồm contract-net, subscribe-notify, request-when, và propose-accept.

**JACK** (Agent Oriented Software, thương mại) nhấn mạnh vào lập luận BDI (Belief-Desire-Intention) trên nền các message FIPA. Hình thức hơn, nhưng ít được áp dụng hơn.

Cả hai đều suy tàn khi web stack "nuốt" các use case multi-agent. MCP và A2A chính là các "container" runtime của năm 2026.

### Vì sao FIPA phai nhạt

- **Chi phí ontology.** FIPA yêu cầu một ontology chung để parse `content`. Việc thống nhất ontology là một quy trình chuẩn hóa kéo dài nhiều năm. Web thì chỉ đơn giản dùng HTTP + JSON.
- **Formal semantics chẳng ai dùng.** SL (Semantic Language) cho các điều kiện đúng-sai chặt chẽ, nhưng phần lớn hệ thống production dùng content dạng tự do và bỏ qua phần hình thức hóa này.
- **Khóa chặt vào công cụ.** JADE chỉ dùng được với Java; JACK là thương mại. Các team đa ngôn ngữ tìm cách đi vòng qua cả hai.
- **Internet thắng ở tầng stack.** REST, rồi JSON-RPC, rồi gRPC đã thay thế lớp transport của ACL.

### Làn sóng hồi sinh của LLM là FIPA-lite

So sánh một `request` của FIPA với một `tools/call` của MCP:

```
(request                                {
  :sender  agent1                         "jsonrpc": "2.0",
  :receiver tool-server                   "method":  "tools/call",
  :content "(lookup stock IBM)"           "params":  {"name":"lookup_stock",
  :ontology finance                                   "arguments":{"symbol":"IBM"}},
  :conversation-id c42                    "id": 42
)                                        }
```

Cùng một envelope, khác cú pháp. Cả hai đều mang: ai, gửi cho ai, ý định, payload, correlation id. Không cái nào là một cuộc cách mạng so với cái kia, chúng chỉ là hai đánh đổi (trade-off) khác nhau trên cùng một thiết kế.

Khảo sát năm 2025 của Liu và cộng sự ("A Survey of Agent Interoperability Protocols: MCP, ACP, A2A, ANP", arXiv:2505.02279) nêu rõ dòng dõi này: MCP tương ứng với speech act kiểu tool-use, A2A với speech act kiểu agent-peer, ACP với speech act kiểu audit-trail, ANP với các phần mở rộng decentralized-identity. Các spec mới đều là hậu duệ của ACL với cú pháp JSON và semantics lỏng hơn.

### Đánh đổi, nói thẳng ra

**Những gì FIPA mang lại mà các spec hiện đại bỏ qua:**

- Formal semantics, bạn có thể chứng minh rằng `inform` ngụ ý người gửi tin rằng nội dung đó đúng.
- Một danh mục performative chuẩn, bạn không cần phải tranh cãi lại "có nên có `cancel` không?".
- Hàng chục năm các mẫu interaction-protocol, contract-net, subscribe-notify, propose-accept, với các tính chất đúng đắn (correctness) đã được biết rõ.

**Những gì các spec hiện đại mang lại mà FIPA không có:**

- Payload JSON-native, tương thích với mọi công cụ hiện đại.
- Content bằng ngôn ngữ tự nhiên mà LLM có thể diễn giải mà không cần một ontology viết tay.
- Transport theo web stack (HTTP, SSE, WebSocket).
- Khám phá năng lực (capability discovery) qua các tài liệu tự mô tả (MCP `listTools`, A2A Agent Card).

Semantics về ý định lỏng hơn để đổi lấy triển khai dễ hơn. Đó chính xác là cái đánh đổi.

### Các interaction protocol đáng mang sang

FIPA đã cung cấp khoảng 15 interaction protocol. Ba trong số đó đáng được mang tiếp vào các hệ multi-agent dùng LLM:

1. **Contract Net Protocol (CNP).** Manager phát ra `cfp` (call for proposals); các bidder phản hồi bằng `propose`; manager chấp nhận/từ chối. Đây là mẫu task-market kinh điển (Phase 16 · 16 Negotiation).
2. **Subscribe/Notify.** Subscriber gửi `subscribe`; publisher gửi `inform` mỗi khi topic thay đổi. Đây chính là mọi event-bus của năm 2026.
3. **Request-When.** "Làm X khi điều kiện Y xảy ra." Hành động trì hoãn với các pre-condition. Tương đương ở 2026 là các deferred task trong durable workflow engine (Phase 16 · 22 Production Scaling).

Mỗi mẫu này đều ánh xạ gọn gàng sang message queue hiện đại, HTTP + polling, hoặc SSE streaming.

### Điều gì hỏng khi bạn bỏ ontology

Không có ontology chung, các agent phải suy ra ý nghĩa từ content bằng ngôn ngữ tự nhiên. Kiểu thất bại được ghi nhận ở 2026 là **semantic drift**: hai agent dùng cùng một từ (`"customer"`) cho hai khái niệm khác nhau tinh vi, agent nhận diễn giải sai, và không có schema validator nào bắt được lỗi đó. Yêu cầu ontology của FIPA lẽ ra đã từ chối message này ngay từ lúc parse.

Các biện pháp giảm nhẹ mà không cần đi hết cả ontology:

- JSON Schema trên `content`, từ chối các lỗi cấu trúc ngay ở tầng wire.
- Typed artifact (A2A), từ chối sai modality.
- Performative tường minh trong envelope, làm cho ý định không mập mờ ngay cả khi content là ngôn ngữ tự nhiên.

### Các spec năm 2026, ánh xạ về di sản speech-act

| Spec hiện đại | Tương đương FIPA | Giữ lại gì | Bỏ đi gì |
|---|---|---|---|
| MCP `tools/call` | `request` | ý định tường minh, correlation id | formal semantics, ontology |
| MCP `resources/read` | `query-ref` | ý định tường minh, correlation id | formal semantics |
| A2A Task lifecycle | contract-net + request-when | vòng đời bất đồng bộ, chuyển trạng thái | các đảm bảo completeness hình thức |
| A2A streaming events | subscribe/notify | push bất đồng bộ | subscription theo typed-predicate |
| CA-MCP shared context | blackboard (Hayes-Roth 1985) | bộ nhớ chia sẻ nhiều writer | mô hình nhất quán logic |
| NLIP | content ngôn ngữ tự nhiên | LLM-native | schema |

Đọc bảng này từ trên xuống dưới, khuôn mẫu là: giữ lại structural primitive, bỏ đi phần hình thức hóa, để LLM tự bù đắp cho sự mập mờ.

## Build It

`code/main.py` hiện thực một bộ chuyển đổi FIPA-ACL thuần stdlib. Nó encode và decode envelope ACL kinh điển, và cho thấy mọi hình dạng message MCP / A2A đều quy về cùng bảy trường đó. Bản demo:

- Encode năm message kiểu MCP và kiểu A2A thành FIPA-ACL.
- Decode FIPA-ACL trở lại thành dạng tương đương hiện đại.
- Chạy một cuộc thương lượng Contract Net dạng đồ chơi giữa một manager và ba bidder, dùng `cfp`, `propose`, `accept-proposal`, `reject-proposal`.

Chạy:

```
python3 code/main.py
```

Kết quả là một dấu vết (trace) song song, cho thấy mỗi message hiện đại ở cả dạng JSON năm 2026 và dạng FIPA-ACL, sau đó là một vòng round-trip của một lượt đấu giá contract-net. Các primitive protocol vẫn sống sót qua round-trip; chỉ có cú pháp là khác.

## Use It

`outputs/skill-fipa-mapper.md` là một skill đọc bất kỳ spec agent-protocol nào và tạo ra ánh xạ sang FIPA-ACL. Dùng nó trước khi áp dụng một protocol mới để trả lời câu hỏi: "Cái này có thực sự mới không, hay chỉ là `inform` với cú pháp JSON?"

## Ship It

Đừng mang FIPA-ACL trở lại. Hãy mang lại checklist của nó:

- Intent primitive (performative) của mỗi message là gì?
- Có correlation id cho request-response và cancellation không?
- Có content language tường minh không (JSON-RPC, plain text, typed artifact có cấu trúc)?
- Interaction protocol có phải công dân hạng nhất (first-class) không, hay bạn đang tự hiện thực lại contract-net từ đầu?
- Chuyện gì xảy ra khi hai agent bất đồng về ý nghĩa của content (semantic drift)?

Ghi lại năm câu hỏi này cho bất kỳ protocol mới nào trước khi đưa nó vào production.

## Exercises

1. Chạy `code/main.py`. Quan sát vòng round-trip encode. Xác định performative FIPA nào tương ứng với `tools/call`, `resources/read`, và việc tạo task của A2A.
2. Mở rộng demo contract-net với một performative `cancel` cho phép manager rút task giữa lúc đấu giá. `cancel` giải quyết ca thất bại nào mà chỉ dùng retry không giải quyết được?
3. Đọc FIPA ACL Message Structure (http://www.fipa.org/specs/fipa00037/) mục 4.1-4.3. Chọn một performative chưa được nhắc đến trong bài này và mô tả tương đương JSON-RPC hiện đại của nó.
4. Đọc Liu và cộng sự, arXiv:2505.02279. Với mỗi cái trong số MCP, A2A, ACP, ANP, liệt kê các họ performative FIPA mà chúng giữ lại và bỏ đi.
5. Thiết kế một JSON-Schema tối giản cho trường `content` của một performative `request` trong hệ thống của riêng bạn. Schema đó mang lại điều gì mà ngôn ngữ tự nhiên thuần túy không có, và cái giá phải trả là gì?

## Key Terms

| Term | Người ta hay nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Speech act | "Một phát ngôn làm điều gì đó" | Austin/Searle: phát ngôn như hành động. Gốc lý thuyết của ACL. |
| FIPA | "Cái thứ XML cũ kỹ đó" | IEEE Foundation for Intelligent Physical Agents. Chuẩn hóa ACL năm 2000. |
| ACL | "Agent Communication Language" | Định dạng envelope của FIPA: performative + content + metadata. |
| Performative | "Cái động từ" | Nhóm ý định của một message: `inform`, `request`, `propose`, `cfp`, v.v. |
| KQML | "Tiền thân của FIPA" | Knowledge Query and Manipulation Language (1993). Đơn giản hơn, hẹp hơn. |
| Ontology | "Từ vựng chung" | Một định nghĩa hình thức cho các khái niệm mà content language nói tới. |
| SL0 / SL1 | "Các content language của FIPA" | Semantic Language mức 0 và 1, họ content language hình thức. |
| Contract Net | "Thị trường task" | Manager phát ra cfp; các bidder đề xuất; manager chấp nhận. Interaction protocol kinh điển. |
| Interaction protocol | "Khuôn mẫu message" | Một chuỗi performative với tính đúng đắn đã biết rõ: request-when, subscribe-notify, v.v. |

## Further Reading

- [Liu et al. — A Survey of Agent Interoperability Protocols: MCP, ACP, A2A, ANP](https://arxiv.org/html/2505.02279v1), khảo sát kinh điển năm 2025 kết nối các spec hiện đại với di sản FIPA
- [FIPA ACL Message Structure Specification (fipa00037)](http://www.fipa.org/specs/fipa00037/), định dạng envelope được phê chuẩn năm 2000
- [FIPA Communicative Act Library Specification (fipa00037)](http://www.fipa.org/specs/fipa00037/), danh mục performative đầy đủ
- [MCP specification 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25), tương đương hiện đại của `request`/`query-ref` cho tool-use
- [A2A specification](https://a2a-protocol.org/latest/specification/), tương đương hiện đại của contract-net và subscribe-notify cho agent-peer
