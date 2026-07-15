# Communication Protocols (Các giao thức giao tiếp)

> Các agent không nói cùng một ngôn ngữ thì không phải là một đội. Đó chỉ là những người xa lạ hét vào khoảng không.

**Loại:** Build
**Ngôn ngữ:** TypeScript
**Kiến thức cần có trước:** Phase 14 (Agent Engineering), Lesson 16.01 (Why Multi-Agent)
**Thời gian:** ~120 phút

## Mục tiêu học tập

- Triển khai cơ chế discovery và invocation tool của MCP để agent có thể dùng các tool được expose bởi server bên ngoài
- Xây dựng một A2A agent card và task endpoint cho phép một agent giao việc (delegate) cho agent khác qua HTTP
- So sánh MCP (truy cập tool), A2A (agent-to-agent), ACP (audit cho doanh nghiệp) và ANP (trust phi tập trung), giải thích giao thức nào giải quyết vấn đề nào
- Kết nối nhiều giao thức lại với nhau trong một hệ thống duy nhất, nơi agent khám phá tool qua MCP và giao việc qua A2A

## Vấn đề

Bạn chia hệ thống của mình thành nhiều agent. Một researcher, một coder, một reviewer. Mỗi agent làm rất tốt công việc riêng của nó. Nhưng giờ bạn cần chúng thực sự giao tiếp với nhau.

Cách làm đầu tiên nghĩ đến rất hiển nhiên: truyền qua lại các string. Researcher trả về một đống text, coder tự parse theo cách nào đó. Cách này hoạt động cho đến khi coder hiểu sai một bản tóm tắt nghiên cứu, hoặc hai agent bị deadlock chờ nhau, hoặc bạn cần các agent do những team khác nhau xây dựng phải hợp tác được với nhau. Lúc đó, ý tưởng "cứ truyền string qua lại" sụp đổ ngay.

Đây chính là bài toán communication protocol (giao thức giao tiếp). Không có một hợp đồng (contract) chung về cách agent trao đổi thông tin, hệ thống multi-agent sẽ mong manh, không thể audit, và không thể mở rộng quá vài agent mà bạn tự tay viết.

Hệ sinh thái AI đã phản ứng lại bằng bốn giao thức, mỗi giao thức giải quyết một lát cắt khác nhau của vấn đề:

- **MCP** cho việc truy cập tool
- **A2A** cho việc hợp tác agent-to-agent
- **ACP** cho khả năng audit trong doanh nghiệp
- **ANP** cho identity và trust phi tập trung

Bài học này sẽ đi sâu. Bạn sẽ đọc các wire format thật từ từng spec, xây dựng các implementation hoạt động thực tế, và kết nối cả bốn giao thức thành một hệ thống thống nhất.

## Khái niệm

### Bức tranh tổng thể về các giao thức

Hãy hình dung bốn giao thức này như các lớp (layer), mỗi lớp trả lời một câu hỏi khác nhau:

```mermaid
flowchart TD
  ANP["ANP — Agent tin tưởng người lạ như thế nào?<br/>Decentralized identity (DID), E2EE, meta-protocol"]
  A2A["A2A — Agent hợp tác trên các mục tiêu như thế nào?<br/>Agent Cards, task lifecycle, streaming, negotiation"]
  ACP["ACP — Agent nói chuyện trong hệ thống cần audit như thế nào?<br/>Runs, trajectory metadata, session continuity"]
  MCP["MCP — Agent dùng tool như thế nào?<br/>Tool discovery, execution, context sharing"]

  style ANP fill:#f3e8ff,stroke:#7c3aed
  style A2A fill:#dbeafe,stroke:#2563eb
  style ACP fill:#fef3c7,stroke:#d97706
  style MCP fill:#d1fae5,stroke:#059669
```

Chúng không cạnh tranh với nhau. Chúng giải quyết các vấn đề khác nhau ở các tầng khác nhau.

### MCP (Nhắc lại)

MCP đã được trình bày chi tiết ở Phase 13. Nhắc lại nhanh: MCP chuẩn hóa cách một LLM kết nối với các tool và data source bên ngoài. Đây là giao thức **client-server**, trong đó agent (client) khám phá và gọi các tool được expose bởi một server.

```mermaid
sequenceDiagram
    participant Agent as Agent (client)
    participant MCP1 as MCP Server<br/>(database, API, files)

    Agent->>MCP1: list tools
    MCP1-->>Agent: tool definitions
    Agent->>MCP1: call tool X
    MCP1-->>Agent: result
```

MCP là giao tiếp **agent-to-tool**. Nó không giúp các agent nói chuyện với nhau.

### A2A (Agent2Agent Protocol)

**Tạo bởi:** Google (nay thuộc Linux Foundation với tên `lf.a2a.v1`)
**Phiên bản spec:** 1.0.0
**Vấn đề giải quyết:** Làm sao để các agent tự hoạt động (autonomous) có thể hợp tác, đàm phán, và giao việc cho nhau?

A2A là giao thức cho **hợp tác agent ngang hàng (peer-to-peer)**. Nếu MCP kết nối một agent với các tool, thì A2A kết nối một agent với các agent khác. Mỗi agent publish một **Agent Card** tại một URL cố định (well-known URL), và các agent khác khám phá, đàm phán, và giao việc cho nó.

#### A2A hoạt động như thế nào

```mermaid
sequenceDiagram
    participant Client as Client Agent
    participant Remote as Remote Agent

    Client->>Remote: GET /.well-known/agent-card.json
    Remote-->>Client: Agent Card (skills, modes, security)

    Client->>Remote: POST /message:send
    Remote-->>Client: Task (submitted/working)

    alt Polling
        Client->>Remote: GET /tasks/{id}
        Remote-->>Client: Task status + artifacts
    else Streaming
        Client->>Remote: POST /message:stream
        Remote-->>Client: SSE: statusUpdate
        Remote-->>Client: SSE: artifactUpdate
        Remote-->>Client: SSE: completed
    end
```

#### Agent Card thực tế

Đây là hình dạng thật của một A2A Agent Card ngoài thực tế. Nó được serve tại `GET /.well-known/agent-card.json`:

```json
{
  "name": "Research Agent",
  "description": "Searches documentation and summarizes findings",
  "version": "1.0.0",
  "supportedInterfaces": [
    {
      "url": "https://research-agent.example.com/a2a/v1",
      "protocolBinding": "JSONRPC",
      "protocolVersion": "1.0"
    },
    {
      "url": "https://research-agent.example.com/a2a/rest",
      "protocolBinding": "HTTP+JSON",
      "protocolVersion": "1.0"
    }
  ],
  "provider": {
    "organization": "Your Company",
    "url": "https://example.com"
  },
  "capabilities": {
    "streaming": true,
    "pushNotifications": false
  },
  "defaultInputModes": ["text/plain", "application/json"],
  "defaultOutputModes": ["text/plain", "application/json"],
  "skills": [
    {
      "id": "web-research",
      "name": "Web Research",
      "description": "Searches the web and synthesizes findings",
      "tags": ["research", "search", "summarization"],
      "examples": ["Research the latest changes in React 19"]
    },
    {
      "id": "doc-analysis",
      "name": "Documentation Analysis",
      "description": "Reads and analyzes technical documentation",
      "tags": ["docs", "analysis"],
      "inputModes": ["text/plain", "application/pdf"],
      "outputModes": ["application/json"]
    }
  ],
  "securitySchemes": {
    "bearer": {
      "httpAuthSecurityScheme": {
        "scheme": "Bearer",
        "bearerFormat": "JWT"
      }
    }
  },
  "security": [{ "bearer": [] }]
}
```

Những điểm cần chú ý:
- **Skills** là những gì một agent có thể làm. Mỗi skill có một ID, các tag, và các MIME type input/output được hỗ trợ. Đây là cách một client agent quyết định xem remote agent này có xử lý được request của nó hay không.
- **supportedInterfaces** liệt kê nhiều protocol binding. Một agent có thể nói JSON-RPC, REST, và gRPC cùng lúc.
- **Security** được xây dựng ngay trong card. Client biết cần loại auth nào trước khi gửi bất kỳ request nào.

#### Task Lifecycle

Task là đơn vị công việc cốt lõi trong A2A. Chúng đi qua các trạng thái (state) được định nghĩa sẵn:

```mermaid
stateDiagram-v2
    [*] --> submitted
    submitted --> working
    working --> input_required: needs more info
    input_required --> working: client sends data
    working --> completed: success
    working --> failed: error
    working --> canceled: client cancels
    submitted --> rejected: agent declines

    completed --> [*]
    failed --> [*]
    canceled --> [*]
    rejected --> [*]

    note right of completed
        Terminal states are immutable.
        Follow-ups create new tasks
        within the same contextId.
    end note
```

Toàn bộ 8 state (spec còn định nghĩa `UNSPECIFIED` như một giá trị sentinel, ở đây bỏ qua):

| State | Terminal? | Ý nghĩa |
|---|---|---|
| `TASK_STATE_SUBMITTED` | Không | Đã ghi nhận, chưa xử lý |
| `TASK_STATE_WORKING` | Không | Đang được xử lý |
| `TASK_STATE_INPUT_REQUIRED` | Không | Agent cần thêm thông tin từ client |
| `TASK_STATE_AUTH_REQUIRED` | Không | Cần xác thực |
| `TASK_STATE_COMPLETED` | Có | Hoàn thành thành công |
| `TASK_STATE_FAILED` | Có | Hoàn thành với lỗi |
| `TASK_STATE_CANCELED` | Có | Bị hủy trước khi hoàn thành |
| `TASK_STATE_REJECTED` | Có | Agent từ chối task |

Một khi task đạt trạng thái terminal, nó trở nên bất biến (immutable). Không còn message nào nữa. Các yêu cầu tiếp theo sẽ tạo một task mới trong cùng một `contextId`.

#### Wire Format

A2A dùng JSON-RPC 2.0. Đây là ví dụ thực tế về một lượt trao đổi message:

**Client gửi một task:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "SendMessage",
  "params": {
    "message": {
      "messageId": "msg-001",
      "role": "ROLE_USER",
      "parts": [{ "text": "Research React 19 compiler features" }]
    },
    "configuration": {
      "acceptedOutputModes": ["text/plain", "application/json"],
      "historyLength": 10
    }
  }
}
```

**Agent phản hồi với một task:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "task": {
      "id": "task-abc-123",
      "contextId": "ctx-xyz-789",
      "status": {
        "state": "TASK_STATE_COMPLETED",
        "timestamp": "2026-03-27T10:30:00Z"
      },
      "artifacts": [
        {
          "artifactId": "art-001",
          "name": "research-results",
          "parts": [{
            "data": {
              "findings": [
                "React 19 compiler auto-memoizes components",
                "No more manual useMemo/useCallback needed",
                "Compiler runs at build time, not runtime"
              ]
            },
            "mediaType": "application/json"
          }]
        }
      ]
    }
  }
}
```

**Streaming qua SSE:**
```text
POST /message:stream HTTP/1.1
Content-Type: application/json
A2A-Version: 1.0

data: {"task":{"id":"task-123","status":{"state":"TASK_STATE_WORKING"}}}

data: {"statusUpdate":{"taskId":"task-123","status":{"state":"TASK_STATE_WORKING","message":{"role":"ROLE_AGENT","parts":[{"text":"Searching documentation..."}]}}}}

data: {"artifactUpdate":{"taskId":"task-123","artifact":{"artifactId":"art-1","parts":[{"text":"partial findings..."}]},"append":true,"lastChunk":false}}

data: {"statusUpdate":{"taskId":"task-123","status":{"state":"TASK_STATE_COMPLETED"}}}
```

### ACP (Agent Communication Protocol)

**Tạo bởi:** IBM / BeeAI
**Phiên bản spec:** 0.2.0 (OpenAPI 3.1.1)
**Trạng thái:** Đang sáp nhập vào A2A dưới Linux Foundation
**Vấn đề giải quyết:** Làm sao để agent giao tiếp với khả năng audit đầy đủ, session được duy trì liên tục, và trajectory (đường đi suy luận) được theo dõi?

ACP là **giao thức dành cho doanh nghiệp**. Trái với nhiều bài tóm tắt hay nói, ACP **không** dùng JSON-LD. Nó là một REST/JSON API đơn giản được định nghĩa qua OpenAPI. Điểm đặc biệt của nó là **TrajectoryMetadata**: mỗi response của agent có thể mang theo một log chi tiết về các bước suy luận và tool call đã tạo ra nó.

```mermaid
sequenceDiagram
    participant Client
    participant ACP as ACP Agent
    participant Audit as Audit Log

    Client->>ACP: POST /runs (mode: sync)
    ACP->>ACP: Process request...
    ACP->>Audit: Log trajectory:<br/>reasoning + tool calls
    ACP-->>Client: Response + TrajectoryMetadata
    Note over Audit: Every step recorded:<br/>tool_name, tool_input,<br/>tool_output, reasoning
```

#### Agent Discovery trong ACP

ACP định nghĩa bốn phương thức discovery:

```mermaid
graph LR
    A[Agent Discovery] --> B["Runtime<br/>GET /agents"]
    A --> C["Open<br/>.well-known/agent.yml"]
    A --> D["Registry<br/>Centralized catalog"]
    A --> E["Embedded<br/>Container labels"]

    style B fill:#dbeafe,stroke:#2563eb
    style C fill:#d1fae5,stroke:#059669
    style D fill:#fef3c7,stroke:#d97706
    style E fill:#f3e8ff,stroke:#7c3aed
```

**AgentManifest** đơn giản hơn Agent Card của A2A:

```json
{
  "name": "summarizer",
  "description": "Summarizes documents with source citations",
  "input_content_types": ["text/plain", "application/pdf"],
  "output_content_types": ["text/plain", "application/json"],
  "metadata": {
    "tags": ["summarization", "RAG"],
    "framework": "BeeAI",
    "capabilities": [
      {
        "name": "Document Summarization",
        "description": "Condenses long documents into key points"
      }
    ],
    "recommended_models": ["llama3.3:70b-instruct-fp16"],
    "license": "Apache-2.0",
    "programming_language": "Python"
  }
}
```

#### Run Lifecycle

ACP dùng khái niệm "Run" thay vì "Task". Một Run là một lần thực thi agent với ba mode:

| Mode | Hành vi |
|---|---|
| `sync` | Blocking. Response chứa kết quả đầy đủ. |
| `async` | Trả về 202 ngay lập tức. Poll `GET /runs/{id}` để lấy trạng thái. |
| `stream` | SSE stream. Các event bắn ra khi agent làm việc. |

```mermaid
stateDiagram-v2
    [*] --> created
    created --> in_progress
    in_progress --> completed: success
    in_progress --> failed: error
    in_progress --> awaiting: needs input
    awaiting --> in_progress: client resumes
    in_progress --> cancelling: cancel request
    cancelling --> cancelled

    completed --> [*]
    failed --> [*]
    cancelled --> [*]
```

#### TrajectoryMetadata (Dấu vết Audit)

Đây là điểm khác biệt then chốt của ACP. Mỗi phần message (message part) đều có thể kèm theo metadata cho thấy chính xác agent đã làm gì:

```json
{
  "role": "agent/researcher",
  "parts": [
    {
      "content_type": "text/plain",
      "content": "The weather in San Francisco is 72F and sunny.",
      "metadata": {
        "kind": "trajectory",
        "message": "I need to check the weather for this location",
        "tool_name": "weather_api",
        "tool_input": { "location": "San Francisco, CA" },
        "tool_output": { "temperature": 72, "condition": "sunny" }
      }
    }
  ]
}
```

Với các ngành có quy định chặt chẽ (regulated industries), đây là vàng ròng. Mỗi câu trả lời đi kèm một chuỗi suy luận có thể chứng minh được: tool nào đã được gọi, input nào đã được dùng, output nào nhận được. Không còn hộp đen (black box).

ACP cũng hỗ trợ **CitationMetadata** để ghi nguồn trích dẫn:

```json
{
  "kind": "citation",
  "start_index": 0,
  "end_index": 47,
  "url": "https://weather.gov/sf",
  "title": "NWS San Francisco Forecast"
}
```

### ANP (Agent Network Protocol)

**Tạo bởi:** Cộng đồng mã nguồn mở (do GaoWei Chang sáng lập)
**Repo:** [github.com/agent-network-protocol/AgentNetworkProtocol](https://github.com/agent-network-protocol/AgentNetworkProtocol)
**Vấn đề giải quyết:** Làm sao để các agent thuộc các tổ chức khác nhau tin tưởng lẫn nhau mà không cần một cơ quan trung tâm nào?

ANP là **giao thức identity phi tập trung (decentralized)**. Nó xây dựng trust dựa trên W3C Decentralized Identifiers (DID) và mã hóa đầu cuối (end-to-end encryption). Khác với A2A, nơi bạn khám phá agent thông qua các endpoint đã biết trước, ANP cho phép agent chứng minh identity của mình bằng mật mã học (cryptography).

ANP có ba lớp:

```mermaid
graph TB
    subgraph Layer3["Layer 3: Application Protocol"]
        AD[Agent Description Documents]
        DISC[Discovery endpoints]
    end
    subgraph Layer2["Layer 2: Meta-Protocol"]
        NEG[AI-powered protocol negotiation]
        CODE[Dynamic code generation]
    end
    subgraph Layer1["Layer 1: Identity & Secure Communication"]
        DID["did:wba (W3C DID)"]
        HPKE[HPKE E2EE - RFC 9180]
        SIG[Signature verification]
    end

    Layer3 --> Layer2
    Layer2 --> Layer1

    style Layer1 fill:#d1fae5,stroke:#059669
    style Layer2 fill:#dbeafe,stroke:#2563eb
    style Layer3 fill:#f3e8ff,stroke:#7c3aed
```

#### DID Documents (Cấu trúc thực tế)

ANP dùng một DID method tùy chỉnh gọi là `did:wba` (Web-Based Agent). DID `did:wba:example.com:user:alice` resolve tới `https://example.com/user/alice/did.json`:

```json
{
  "@context": [
    "https://www.w3.org/ns/did/v1",
    "https://w3id.org/security/suites/jws-2020/v1",
    "https://w3id.org/security/suites/secp256k1-2019/v1"
  ],
  "id": "did:wba:example.com:user:alice",
  "verificationMethod": [
    {
      "id": "did:wba:example.com:user:alice#key-1",
      "type": "EcdsaSecp256k1VerificationKey2019",
      "controller": "did:wba:example.com:user:alice",
      "publicKeyJwk": {
        "crv": "secp256k1",
        "x": "NtngWpJUr-rlNNbs0u-Aa8e16OwSJu6UiFf0Rdo1oJ4",
        "y": "qN1jKupJlFsPFc1UkWinqljv4YE0mq_Ickwnjgasvmo",
        "kty": "EC"
      }
    },
    {
      "id": "did:wba:example.com:user:alice#key-x25519-1",
      "type": "X25519KeyAgreementKey2019",
      "controller": "did:wba:example.com:user:alice",
      "publicKeyMultibase": "z9hFgmPVfmBZwRvFEyniQDBkz9LmV7gDEqytWyGZLmDXE"
    }
  ],
  "authentication": [
    "did:wba:example.com:user:alice#key-1"
  ],
  "keyAgreement": [
    "did:wba:example.com:user:alice#key-x25519-1"
  ],
  "humanAuthorization": [
    "did:wba:example.com:user:alice#key-1"
  ],
  "service": [
    {
      "id": "did:wba:example.com:user:alice#agent-description",
      "type": "AgentDescription",
      "serviceEndpoint": "https://example.com/agents/alice/ad.json"
    }
  ]
}
```

Những điểm cần chú ý:
- **Việc tách key (key separation)** được bắt buộc thực hiện. Key dùng để ký (secp256k1) tách biệt với key dùng để mã hóa (X25519).
- **`humanAuthorization`** là thứ chỉ có riêng ở ANP. Các key này cần con người phê duyệt tường minh (sinh trắc học, mật khẩu, HSM) trước khi dùng. Các thao tác rủi ro cao như chuyển tiền sẽ đi qua đường này.
- Các key **`keyAgreement`** được dùng cho mã hóa đầu cuối HPKE (RFC 9180).
- Phần **service** liên kết tới tài liệu Agent Description.

#### Trust hoạt động ra sao trong ANP

ANP **không** dùng mô hình web-of-trust hay đồ thị chứng thực (endorsement graph). Trust ở đây mang tính song phương (bilateral) và được xác minh cho từng lượt tương tác:

```mermaid
sequenceDiagram
    participant A as Agent A
    participant Domain as Agent A's Domain
    participant B as Agent B

    A->>B: HTTP request + DID + signature
    B->>Domain: Fetch DID document (HTTPS)
    Domain-->>B: DID document + public key
    B->>B: Verify signature with public key
    B-->>A: Issue access token
    A->>B: Subsequent requests use token
    Note over A,B: Trust = TLS domain verification<br/>+ DID signature verification<br/>+ Principle of least trust
```

Trust đến từ ba nguồn:
1. **TLS ở tầng domain** để xác minh host lưu trữ DID document
2. **Chữ ký mật mã DID (cryptographic signature)** để xác minh identity của agent
3. **Nguyên tắc trust tối thiểu (principle of least trust)** chỉ cấp quyền ở mức tối thiểu cần thiết

Không có cơ chế lan truyền trust kiểu gossip hay chấm điểm kiểu PageRank. Bạn xác minh trực tiếp từng agent thông qua DID của nó.

#### Meta-Protocol Negotiation

Đây là tính năng mới lạ nhất của ANP. Khi hai agent từ hai hệ sinh thái khác nhau gặp nhau, chúng không cần thống nhất trước định dạng dữ liệu. Chúng đàm phán bằng ngôn ngữ tự nhiên:

```json
{
  "action": "protocolNegotiation",
  "sequenceId": 0,
  "candidateProtocols": "I can communicate using:\n1. JSON-RPC with hotel booking schema\n2. REST with OpenAPI 3.1 spec\n3. Natural language over HTTP",
  "modificationSummary": "Initial proposal",
  "status": "negotiating"
}
```

```mermaid
sequenceDiagram
    participant A as Agent A
    participant B as Agent B

    A->>B: protocolNegotiation (candidateProtocols)
    B->>A: protocolNegotiation (counter-proposal)
    A->>B: protocolNegotiation (accepted)
    Note over A,B: Agents dynamically generate code<br/>to handle the agreed format.<br/>Max 10 rounds, then timeout.
```

Hai agent trao đổi qua lại (tối đa 10 vòng) cho đến khi thống nhất được một định dạng, rồi tự động sinh code (dynamically generate code) để xử lý định dạng đó. Các giá trị status: `negotiating`, `rejected`, `accepted`, `timeout`.

Điều này nghĩa là hai agent chưa từng "gặp" nhau trước đó vẫn có thể tự tìm ra cách giao tiếp mà không cần ai định nghĩa trước một schema chung.

### So sánh (Đã hiệu chỉnh)

| | MCP | A2A | ACP | ANP |
|---|---|---|---|---|
| **Tạo bởi** | Anthropic | Google / Linux Foundation | IBM / BeeAI | Cộng đồng |
| **Định dạng spec** | JSON-RPC | JSON-RPC / REST / gRPC | OpenAPI 3.1 (REST) | JSON-RPC |
| **Mục đích chính** | Agent tới Tool | Agent tới Agent | Agent tới Agent | Agent tới Agent |
| **Discovery** | Liệt kê tool | `/.well-known/agent-card.json` | `GET /agents`, `/.well-known/agent.yml` | `/.well-known/agent-descriptions`, DID service endpoints |
| **Identity** | Ngầm định (local) | Security scheme (OAuth, mTLS) | Ở cấp server | W3C DID (`did:wba`) kèm E2EE |
| **Audit trail** | N/A | Cơ bản (lịch sử task) | TrajectoryMetadata (tool call, reasoning) | Chưa được đặc tả chính thức |
| **State machine** | N/A | 9 task state | 7 run state | N/A |
| **Streaming** | N/A | SSE | SSE | Không phụ thuộc transport (transport-agnostic) |
| **Tính năng riêng** | Tool schema | Agent Cards + Skills | Trajectory audit trail | Meta-protocol negotiation |
| **Phù hợp nhất cho** | Tool & data | Hợp tác linh hoạt | Ngành có quy định chặt | Trust xuyên tổ chức |
| **Trạng thái** | Ổn định | Ổn định (v1.0) | Đang sáp nhập vào A2A | Đang phát triển tích cực |

### Chúng phối hợp với nhau như thế nào

Các giao thức này không loại trừ lẫn nhau. Một hệ thống doanh nghiệp thực tế thường dùng nhiều giao thức cùng lúc:

```mermaid
graph TB
    subgraph org["Your Organization"]
        RA[Research Agent] <-->|A2A| CA[Coding Agent]
        RA -->|MCP| SS[Search Server]
        CA -->|MCP| GS[GitHub Server]
        AUDIT["All agent responses carry<br/>ACP TrajectoryMetadata"]
    end

    subgraph ext["External (DID verified via ANP)"]
        EA[External Agent]
        PA[Partner Agent]
    end

    RA <-->|ANP + A2A| EA
    CA <-->|ANP + A2A| PA

    style org fill:#f8fafc,stroke:#334155
    style ext fill:#fef2f2,stroke:#991b1b
    style AUDIT fill:#fef3c7,stroke:#d97706
```

- **MCP** kết nối mỗi agent với các tool của nó
- **A2A** xử lý việc hợp tác giữa các agent (cả nội bộ lẫn bên ngoài)
- **ACP** bọc các response trong trajectory metadata để phục vụ audit
- **ANP** cung cấp xác minh identity cho các agent mà bạn không kiểm soát trực tiếp

## Xây dựng nó

### Bước 1: Các kiểu Message cốt lõi

Mọi hệ thống multi-agent đều bắt đầu từ một định dạng message. Chúng ta định nghĩa các type ánh xạ theo đúng những gì các giao thức thực tế sử dụng:

```typescript
import crypto from "node:crypto";

type MessageRole = "user" | "agent";

type MessagePart =
  | { kind: "text"; text: string }
  | { kind: "data"; data: unknown; mediaType: string }
  | { kind: "file"; name: string; url: string; mediaType: string };

type TrajectoryEntry = {
  reasoning: string;
  toolName?: string;
  toolInput?: unknown;
  toolOutput?: unknown;
  timestamp: number;
};

type AgentMessage = {
  id: string;
  role: MessageRole;
  parts: MessagePart[];
  trajectory?: TrajectoryEntry[];
  replyTo?: string;
  timestamp: number;
};

function createMessage(
  role: MessageRole,
  parts: MessagePart[],
  replyTo?: string
): AgentMessage {
  return {
    id: crypto.randomUUID(),
    role,
    parts,
    replyTo,
    timestamp: Date.now(),
  };
}

function textMessage(role: MessageRole, text: string): AgentMessage {
  return createMessage(role, [{ kind: "text", text }]);
}
```

Chú ý: `MessagePart` là đa phương thức (multimodal, gồm text, structured data, file) giống hệt spec thật của A2A và ACP. `TrajectoryEntry` ghi lại chuỗi suy luận, khớp với TrajectoryMetadata của ACP.

### Bước 2: Agent Card và Registry của A2A

Xây dựng cơ chế discovery agent khớp với spec A2A thật:

```typescript
type Skill = {
  id: string;
  name: string;
  description: string;
  tags: string[];
  inputModes: string[];
  outputModes: string[];
};

type AgentCard = {
  name: string;
  description: string;
  version: string;
  url: string;
  capabilities: {
    streaming: boolean;
    pushNotifications: boolean;
  };
  defaultInputModes: string[];
  defaultOutputModes: string[];
  skills: Skill[];
};

class AgentRegistry {
  private cards: Map<string, AgentCard> = new Map();

  register(card: AgentCard) {
    this.cards.set(card.name, card);
  }

  discoverBySkillTag(tag: string): AgentCard[] {
    return [...this.cards.values()].filter((card) =>
      card.skills.some((skill) => skill.tags.includes(tag))
    );
  }

  discoverByInputMode(mimeType: string): AgentCard[] {
    return [...this.cards.values()].filter(
      (card) =>
        card.defaultInputModes.includes(mimeType) ||
        card.skills.some((skill) => skill.inputModes.includes(mimeType))
    );
  }

  resolve(name: string): AgentCard | undefined {
    return this.cards.get(name);
  }

  listAll(): AgentCard[] {
    return [...this.cards.values()];
  }
}
```

Cách này phong phú hơn hẳn so với một map đơn giản kiểu tên-tới-capability. Bạn có thể khám phá agent theo skill tag, theo input MIME type, hoặc theo tên, giống hệt như spec A2A thật hỗ trợ.

### Bước 3: Task Lifecycle của A2A

Xây dựng đầy đủ state machine cho task:

```typescript
type TaskState =
  | "submitted"
  | "working"
  | "input-required"
  | "auth-required"
  | "completed"
  | "failed"
  | "canceled"
  | "rejected";

const TERMINAL_STATES: TaskState[] = [
  "completed",
  "failed",
  "canceled",
  "rejected",
];

type TaskStatus = {
  state: TaskState;
  message?: AgentMessage;
  timestamp: number;
};

type Artifact = {
  id: string;
  name: string;
  parts: MessagePart[];
};

type Task = {
  id: string;
  contextId: string;
  status: TaskStatus;
  artifacts: Artifact[];
  history: AgentMessage[];
};

type TaskEvent =
  | { kind: "statusUpdate"; taskId: string; status: TaskStatus }
  | {
      kind: "artifactUpdate";
      taskId: string;
      artifact: Artifact;
      append: boolean;
      lastChunk: boolean;
    };

type TaskHandler = (
  task: Task,
  message: AgentMessage
) => AsyncGenerator<TaskEvent>;

class TaskManager {
  private tasks: Map<string, Task> = new Map();
  private handlers: Map<string, TaskHandler> = new Map();
  private listeners: Map<string, ((event: TaskEvent) => void)[]> = new Map();

  registerHandler(agentName: string, handler: TaskHandler) {
    this.handlers.set(agentName, handler);
  }

  subscribe(taskId: string, listener: (event: TaskEvent) => void) {
    const existing = this.listeners.get(taskId) ?? [];
    existing.push(listener);
    this.listeners.set(taskId, existing);
  }

  async sendMessage(
    agentName: string,
    message: AgentMessage,
    contextId?: string
  ): Promise<Task> {
    const handler = this.handlers.get(agentName);
    if (!handler) {
      const task = this.createTask(contextId);
      task.status = {
        state: "rejected",
        timestamp: Date.now(),
        message: textMessage("agent", `No handler for ${agentName}`),
      };
      return task;
    }

    const task = this.createTask(contextId);
    task.history.push(message);
    task.status = { state: "submitted", timestamp: Date.now() };

    this.processTask(task, handler, message).catch((err) => {
      task.status = {
        state: "failed",
        timestamp: Date.now(),
        message: textMessage("agent", String(err)),
      };
    });
    return task;
  }

  getTask(taskId: string): Task | undefined {
    return this.tasks.get(taskId);
  }

  cancelTask(taskId: string): boolean {
    const task = this.tasks.get(taskId);
    if (!task || TERMINAL_STATES.includes(task.status.state)) return false;
    task.status = { state: "canceled", timestamp: Date.now() };
    this.emit(taskId, {
      kind: "statusUpdate",
      taskId,
      status: task.status,
    });
    return true;
  }

  private createTask(contextId?: string): Task {
    const task: Task = {
      id: crypto.randomUUID(),
      contextId: contextId ?? crypto.randomUUID(),
      status: { state: "submitted", timestamp: Date.now() },
      artifacts: [],
      history: [],
    };
    this.tasks.set(task.id, task);
    return task;
  }

  private async processTask(
    task: Task,
    handler: TaskHandler,
    message: AgentMessage
  ) {
    task.status = { state: "working", timestamp: Date.now() };
    this.emit(task.id, {
      kind: "statusUpdate",
      taskId: task.id,
      status: task.status,
    });

    try {
      for await (const event of handler(task, message)) {
        if (TERMINAL_STATES.includes(task.status.state)) break;

        if (event.kind === "statusUpdate") {
          task.status = event.status;
        }
        if (event.kind === "artifactUpdate") {
          const existing = task.artifacts.find(
            (a) => a.id === event.artifact.id
          );
          if (existing && event.append) {
            existing.parts.push(...event.artifact.parts);
          } else {
            task.artifacts.push(event.artifact);
          }
        }
        this.emit(task.id, event);
      }
    } catch (err) {
      task.status = {
        state: "failed",
        timestamp: Date.now(),
        message: textMessage("agent", String(err)),
      };
      this.emit(task.id, {
        kind: "statusUpdate",
        taskId: task.id,
        status: task.status,
      });
    }
  }

  private emit(taskId: string, event: TaskEvent) {
    for (const listener of this.listeners.get(taskId) ?? []) {
      listener(event);
    }
  }
}
```

Đoạn code này triển khai đúng task lifecycle thật của A2A: submitted, working, input-required, và các trạng thái terminal. Handler là các async generator, yield ra event (status update và artifact chunk), khớp với mô hình streaming SSE.

### Bước 4: Audit Trail kiểu ACP

Bọc quá trình giao tiếp bằng cơ chế theo dõi trajectory:

```typescript
type AuditEntry = {
  runId: string;
  agentName: string;
  input: AgentMessage[];
  output: AgentMessage[];
  trajectory: TrajectoryEntry[];
  status: "created" | "in-progress" | "completed" | "failed" | "awaiting";
  startedAt: number;
  completedAt?: number;
  sessionId?: string;
};

class AuditableRunner {
  private log: AuditEntry[] = [];
  private handlers: Map<
    string,
    (input: AgentMessage[]) => Promise<{
      output: AgentMessage[];
      trajectory: TrajectoryEntry[];
    }>
  > = new Map();

  registerAgent(
    name: string,
    handler: (input: AgentMessage[]) => Promise<{
      output: AgentMessage[];
      trajectory: TrajectoryEntry[];
    }>
  ) {
    this.handlers.set(name, handler);
  }

  async run(
    agentName: string,
    input: AgentMessage[],
    sessionId?: string
  ): Promise<AuditEntry> {
    const entry: AuditEntry = {
      runId: crypto.randomUUID(),
      agentName,
      input: structuredClone(input),
      output: [],
      trajectory: [],
      status: "created",
      startedAt: Date.now(),
      sessionId,
    };
    this.log.push(entry);

    const handler = this.handlers.get(agentName);
    if (!handler) {
      entry.status = "failed";
      return entry;
    }

    entry.status = "in-progress";
    try {
      const result = await handler(input);
      entry.output = structuredClone(result.output);
      entry.trajectory = structuredClone(result.trajectory);
      entry.status = "completed";
      entry.completedAt = Date.now();
    } catch (err) {
      entry.status = "failed";
      entry.trajectory.push({
        reasoning: `Error: ${String(err)}`,
        timestamp: Date.now(),
      });
      entry.completedAt = Date.now();
    }
    return entry;
  }

  getFullAuditLog(): AuditEntry[] {
    return structuredClone(this.log);
  }

  getAuditLogForAgent(agentName: string): AuditEntry[] {
    return structuredClone(
      this.log.filter((e) => e.agentName === agentName)
    );
  }

  getAuditLogForSession(sessionId: string): AuditEntry[] {
    return structuredClone(
      this.log.filter((e) => e.sessionId === sessionId)
    );
  }

  getTrajectoryForRun(runId: string): TrajectoryEntry[] {
    const entry = this.log.find((e) => e.runId === runId);
    return entry ? structuredClone(entry.trajectory) : [];
  }
}
```

Mỗi lần thực thi agent tạo ra một audit entry đầy đủ: đầu vào là gì, đầu ra là gì, và toàn bộ trajectory gồm các tool call và bước suy luận ở giữa. Bạn có thể truy vấn theo agent, theo session, hoặc theo từng run riêng lẻ.

### Bước 5: Xác minh Identity kiểu ANP

Xây dựng identity dựa trên DID và cơ chế xác minh:

```typescript
type VerificationMethod = {
  id: string;
  type: string;
  controller: string;
  publicKeyDer: string;
};

type DIDDocument = {
  id: string;
  verificationMethod: VerificationMethod[];
  authentication: string[];
  keyAgreement: string[];
  humanAuthorization: string[];
  service: { id: string; type: string; serviceEndpoint: string }[];
};

type AgentIdentity = {
  did: string;
  document: DIDDocument;
  privateKey: crypto.KeyObject;
  publicKey: crypto.KeyObject;
};

class IdentityRegistry {
  private documents: Map<string, DIDDocument> = new Map();

  publish(doc: DIDDocument) {
    this.documents.set(doc.id, doc);
  }

  resolve(did: string): DIDDocument | undefined {
    return this.documents.get(did);
  }

  verify(did: string, signature: string, payload: string): boolean {
    const doc = this.documents.get(did);
    if (!doc) return false;

    const authKeyIds = doc.authentication;
    const authKeys = doc.verificationMethod.filter((vm) =>
      authKeyIds.includes(vm.id)
    );

    for (const key of authKeys) {
      const publicKey = crypto.createPublicKey({
        key: Buffer.from(key.publicKeyDer, "base64"),
        format: "der",
        type: "spki",
      });
      const isValid = crypto.verify(
        null,
        Buffer.from(payload),
        publicKey,
        Buffer.from(signature, "hex")
      );
      if (isValid) return true;
    }
    return false;
  }

  requiresHumanAuth(did: string, operationKeyId: string): boolean {
    const doc = this.documents.get(did);
    if (!doc) return false;
    return doc.humanAuthorization.includes(operationKeyId);
  }
}

function createIdentity(domain: string, agentName: string): AgentIdentity {
  const did = `did:wba:${domain}:agent:${agentName}`;
  const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519");

  const publicKeyDer = publicKey
    .export({ format: "der", type: "spki" })
    .toString("base64");

  const keyId = `${did}#key-1`;
  const encKeyId = `${did}#key-x25519-1`;

  const document: DIDDocument = {
    id: did,
    verificationMethod: [
      {
        id: keyId,
        type: "Ed25519VerificationKey2020",
        controller: did,
        publicKeyDer,
      },
      {
        id: encKeyId,
        type: "X25519KeyAgreementKey2019",
        controller: did,
        publicKeyDer,
      },
    ],
    authentication: [keyId],
    keyAgreement: [encKeyId],
    humanAuthorization: [],
    service: [
      {
        id: `${did}#agent-description`,
        type: "AgentDescription",
        serviceEndpoint: `https://${domain}/agents/${agentName}/ad.json`,
      },
    ],
  };

  return { did, document, privateKey, publicKey };
}

function signPayload(identity: AgentIdentity, payload: string): string {
  return crypto
    .sign(null, Buffer.from(payload), identity.privateKey)
    .toString("hex");
}
```

Đoạn code này phản ánh đúng mô hình identity thật của ANP: agent có DID document với các key authentication, key agreement, và human authorization tách biệt nhau. `IdentityRegistry` mô phỏng việc resolve DID (trong môi trường production, đây sẽ là các HTTP fetch tới domain của agent).

### Bước 6: Protocol Gateway

Kết nối cả bốn giao thức lại thành một hệ thống thống nhất:

```mermaid
graph LR
    REQ[Incoming Request] --> ANP_V{ANP: Verify DID}
    ANP_V -->|Valid| A2A_D{A2A: Discover Agent}
    ANP_V -->|Invalid| REJECT[Reject]
    A2A_D -->|Found| ACP_A[ACP: Audit Run]
    A2A_D -->|Not Found| REJECT
    ACP_A --> A2A_T[A2A: Create Task]
    A2A_T --> RESULT[Task + Audit Entry]

    style ANP_V fill:#d1fae5,stroke:#059669
    style A2A_D fill:#dbeafe,stroke:#2563eb
    style ACP_A fill:#fef3c7,stroke:#d97706
    style A2A_T fill:#dbeafe,stroke:#2563eb
```

```typescript
class ProtocolGateway {
  private registry: AgentRegistry;
  private taskManager: TaskManager;
  private auditRunner: AuditableRunner;
  private identityRegistry: IdentityRegistry;

  constructor(
    registry: AgentRegistry,
    taskManager: TaskManager,
    auditRunner: AuditableRunner,
    identityRegistry: IdentityRegistry
  ) {
    this.registry = registry;
    this.taskManager = taskManager;
    this.auditRunner = auditRunner;
    this.identityRegistry = identityRegistry;
  }

  async delegateTask(
    fromDid: string,
    signature: string,
    targetAgent: string,
    message: AgentMessage,
    sessionId?: string
  ): Promise<{ task: Task; audit: AuditEntry } | { error: string }> {
    if (!this.identityRegistry.verify(fromDid, signature, message.id)) {
      return { error: "Identity verification failed" };
    }

    const card = this.registry.resolve(targetAgent);
    if (!card) {
      return { error: `Agent ${targetAgent} not found in registry` };
    }

    const audit = await this.auditRunner.run(
      targetAgent,
      [message],
      sessionId
    );
    const task = await this.taskManager.sendMessage(targetAgent, message);

    return { task, audit };
  }

  discoverAndDelegate(
    fromDid: string,
    signature: string,
    skillTag: string,
    message: AgentMessage
  ): Promise<{ task: Task; audit: AuditEntry } | { error: string }> {
    const candidates = this.registry.discoverBySkillTag(skillTag);
    if (candidates.length === 0) {
      return Promise.resolve({
        error: `No agents found with skill tag: ${skillTag}`,
      });
    }
    return this.delegateTask(
      fromDid,
      signature,
      candidates[0].name,
      message
    );
  }
}
```

Gateway này làm bốn việc trong một lần gọi:
1. **ANP**: Xác minh identity của người gọi thông qua chữ ký DID
2. **A2A**: Khám phá agent đích và kiểm tra capability
3. **ACP**: Bọc quá trình thực thi trong một audit trail kèm trajectory
4. **A2A**: Tạo một task với đầy đủ theo dõi lifecycle

### Bước 7: Kết nối tất cả lại với nhau

```typescript
async function protocolDemo() {
  const registry = new AgentRegistry();
  registry.register({
    name: "researcher",
    description: "Searches and summarizes findings",
    version: "1.0.0",
    url: "https://researcher.local/a2a/v1",
    capabilities: { streaming: true, pushNotifications: false },
    defaultInputModes: ["text/plain"],
    defaultOutputModes: ["text/plain", "application/json"],
    skills: [
      {
        id: "web-research",
        name: "Web Research",
        description: "Searches the web",
        tags: ["research", "search", "summarization"],
        inputModes: ["text/plain"],
        outputModes: ["application/json"],
      },
    ],
  });
  registry.register({
    name: "coder",
    description: "Writes code from specs",
    version: "1.0.0",
    url: "https://coder.local/a2a/v1",
    capabilities: { streaming: false, pushNotifications: false },
    defaultInputModes: ["text/plain", "application/json"],
    defaultOutputModes: ["text/plain"],
    skills: [
      {
        id: "code-gen",
        name: "Code Generation",
        description: "Generates code",
        tags: ["coding", "generation"],
        inputModes: ["text/plain", "application/json"],
        outputModes: ["text/plain"],
      },
    ],
  });

  const taskManager = new TaskManager();
  const auditRunner = new AuditableRunner();

  const researchTrajectory: TrajectoryEntry[] = [];

  taskManager.registerHandler(
    "researcher",
    async function* (task, message) {
      yield {
        kind: "statusUpdate" as const,
        taskId: task.id,
        status: { state: "working" as const, timestamp: Date.now() },
      };

      researchTrajectory.push({
        reasoning: "Searching for React 19 documentation",
        toolName: "web_search",
        toolInput: { query: "React 19 compiler features" },
        toolOutput: {
          results: ["react.dev/blog/react-19", "github.com/react/react"],
        },
        timestamp: Date.now(),
      });

      researchTrajectory.push({
        reasoning: "Extracting key findings from search results",
        toolName: "doc_analysis",
        toolInput: { url: "react.dev/blog/react-19" },
        toolOutput: {
          summary:
            "React 19 compiler auto-memoizes, no manual useMemo needed",
        },
        timestamp: Date.now(),
      });

      yield {
        kind: "artifactUpdate" as const,
        taskId: task.id,
        artifact: {
          id: crypto.randomUUID(),
          name: "research-results",
          parts: [
            {
              kind: "data" as const,
              data: {
                findings: [
                  "React 19 compiler auto-memoizes components",
                  "No more manual useMemo/useCallback needed",
                  "Compiler runs at build time, not runtime",
                ],
                sources: ["react.dev/blog/react-19"],
              },
              mediaType: "application/json",
            },
          ],
        },
        append: false,
        lastChunk: true,
      };

      yield {
        kind: "statusUpdate" as const,
        taskId: task.id,
        status: { state: "completed" as const, timestamp: Date.now() },
      };
    }
  );

  auditRunner.registerAgent("researcher", async () => ({
    output: [
      textMessage("agent", "React 19 compiler auto-memoizes components"),
    ],
    trajectory: researchTrajectory,
  }));

  const identityRegistry = new IdentityRegistry();

  const coderIdentity = createIdentity("coder.local", "coder");
  const researcherIdentity = createIdentity("researcher.local", "researcher");

  identityRegistry.publish(coderIdentity.document);
  identityRegistry.publish(researcherIdentity.document);

  const gateway = new ProtocolGateway(
    registry,
    taskManager,
    auditRunner,
    identityRegistry
  );

  console.log("=== Protocol Demo ===\n");

  console.log("1. Agent Discovery (A2A)");
  const researchAgents = registry.discoverBySkillTag("research");
  console.log(
    `   Found ${researchAgents.length} agent(s):`,
    researchAgents.map((a) => a.name)
  );

  console.log("\n2. Identity Verification (ANP)");
  const message = textMessage("user", "Research React 19 compiler features");
  const signature = signPayload(coderIdentity, message.id);
  const verified = identityRegistry.verify(
    coderIdentity.did,
    signature,
    message.id
  );
  console.log(`   Coder DID: ${coderIdentity.did}`);
  console.log(`   Signature verified: ${verified}`);

  console.log("\n3. Task Delegation (A2A + ACP + ANP)");
  const result = await gateway.delegateTask(
    coderIdentity.did,
    signature,
    "researcher",
    message,
    "session-001"
  );

  if ("error" in result) {
    console.log(`   Error: ${result.error}`);
    return;
  }

  console.log(`   Task ID: ${result.task.id}`);
  console.log(`   Task state: ${result.task.status.state}`);
  console.log(`   Artifacts: ${result.task.artifacts.length}`);

  console.log("\n4. Audit Trail (ACP)");
  console.log(`   Run ID: ${result.audit.runId}`);
  console.log(`   Status: ${result.audit.status}`);
  console.log(`   Trajectory steps: ${result.audit.trajectory.length}`);
  for (const step of result.audit.trajectory) {
    console.log(`     - ${step.reasoning}`);
    if (step.toolName) {
      console.log(`       Tool: ${step.toolName}`);
    }
  }

  console.log("\n5. Full Audit Log");
  const fullLog = auditRunner.getFullAuditLog();
  console.log(`   Total runs: ${fullLog.length}`);
  for (const entry of fullLog) {
    const duration = entry.completedAt
      ? `${entry.completedAt - entry.startedAt}ms`
      : "in-progress";
    console.log(`   ${entry.agentName}: ${entry.status} (${duration})`);
  }
}

protocolDemo().catch((err) => {
  console.error("Protocol demo failed:", err);
  process.exitCode = 1;
});
```

## Những thứ có thể sai

Các giao thức chỉ giải quyết đường đi thuận lợi (happy path). Đây là những gì thường hỏng khi lên production:

**Schema drift (lệch schema).** Agent A publish một Agent Card quảng cáo output là `application/json`. Nhưng JSON schema thay đổi giữa các phiên bản. Agent B parse theo format cũ và nhận về dữ liệu rác. Cách khắc phục: đánh version cho skill và output schema của bạn. Spec A2A hỗ trợ trường `version` trên Agent Card chính vì lý do này.

**Vi phạm state machine.** Một agent handler yield ra event `completed`, rồi lại cố yield thêm artifact. Task đã bất biến rồi. Code của bạn sẽ âm thầm bỏ qua các update đó hoặc ném lỗi. Cách khắc phục: kiểm tra trạng thái terminal trước khi yield. `TaskManager` ở trên đã bắt buộc điều này bằng lệnh `break` sau khi vào trạng thái terminal.

**Lỗi xác minh trust (trust resolution failure).** Agent A cố xác minh DID của Agent B, nhưng domain của Agent B lại down. Không fetch được DID document. Vậy bạn nên fail open (chấp nhận cả agent chưa xác minh được) hay fail closed (từ chối tất cả)? ANP khuyến nghị fail closed, theo nguyên tắc trust tối thiểu.

**Trajectory phình to (trajectory bloat).** Việc log trajectory của ACP rất mạnh nhưng cũng tốn kém. Một agent phức tạp thực hiện 200 tool call mỗi lần chạy sẽ tạo ra các audit entry khổng lồ. Cách khắc phục: log trajectory theo các mức chi tiết (verbosity) có thể cấu hình. Ghi lại tên tool và input/output cho mục đích tuân thủ (compliance), bỏ qua các bước suy luận đối với các tác vụ không thuộc diện quy định.

**Thundering herd khi discovery.** 50 agent cùng lúc gọi `GET /agents` khi khởi động. Cách khắc phục: cache Agent Card với TTL, dàn đều (stagger) các khoảng thời gian discovery, hoặc dùng đăng ký kiểu push (push-based registration) thay vì polling.

## Ứng dụng nó

### Các Implementation thực tế

**A2A** là giao thức trưởng thành nhất. [Spec chính thức](https://github.com/google/A2A) của Google là mã nguồn mở, thuộc Linux Foundation. Có SDK cho Python và TypeScript. Nếu agent của bạn cần discovery và hợp tác linh hoạt (dynamic), hãy bắt đầu từ đây.

**ACP** đang sáp nhập vào A2A. [Dự án BeeAI](https://github.com/i-am-bee/acp) của IBM tạo ra ACP như một giải pháp thay thế theo hướng REST-first, nhưng khái niệm trajectory metadata đang được hấp thụ vào hệ sinh thái A2A. Hãy dùng các mẫu (pattern) của ACP (log trajectory, run lifecycle) ngay cả khi bạn dùng A2A làm transport.

**ANP** là giao thức thử nghiệm nhất. [Repo cộng đồng](https://github.com/agent-network-protocol/AgentNetworkProtocol) có SDK Python (AgentConnect). Khái niệm meta-protocol negotiation thực sự mới lạ. Đáng để theo dõi cho các trường hợp triển khai agent xuyên tổ chức.

**MCP** đã được trình bày ở Phase 13. Nếu bạn muốn agent dùng tool, MCP chính là chuẩn.

### Chọn giao thức phù hợp

```mermaid
graph TD
    START{Do agents need<br/>to use tools?}
    START -->|Yes| MCP_R[Use MCP]
    START -->|No| TALK{Do agents need to<br/>talk to each other?}
    TALK -->|No| NONE[You don't need<br/>a protocol]
    TALK -->|Yes| AUDIT{Need audit trails<br/>for compliance?}
    AUDIT -->|Yes| ACP_R[A2A + ACP<br/>trajectory patterns]
    AUDIT -->|No| ORG{All agents<br/>within your org?}
    ORG -->|Yes| A2A_R[A2A<br/>Agent Cards + Tasks]
    ORG -->|No| INFRA{Shared<br/>infrastructure?}
    INFRA -->|Yes| BROKER[A2A + message broker]
    INFRA -->|No| ANP_R[ANP + A2A<br/>DID verification]

    style MCP_R fill:#d1fae5,stroke:#059669
    style A2A_R fill:#dbeafe,stroke:#2563eb
    style ACP_R fill:#fef3c7,stroke:#d97706
    style ANP_R fill:#f3e8ff,stroke:#7c3aed
    style BROKER fill:#e0e7ff,stroke:#4338ca
```

## Đóng gói (Ship It)

Bài học này tạo ra:
- `code/main.ts` : implementation đầy đủ của cả bốn mẫu (pattern) giao thức
- `outputs/prompt-protocol-selector.md` : một prompt giúp bạn chọn giao thức phù hợp cho hệ thống của mình

## Bài tập

1. **Giao việc nhiều bước (multi-hop task delegation).** Mở rộng `TaskManager` để một agent handler có thể giao subtask cho các agent khác. Researcher nhận một task, giao subtask "search" và "summarize" cho hai agent chuyên biệt, chờ cả hai hoàn thành, rồi gộp kết quả vào artifact của chính nó.

2. **Audit trail dạng streaming.** Sửa `AuditableRunner` để hỗ trợ chế độ streaming. Thay vì chờ kết quả đầy đủ, hãy yield ra các cập nhật `AuditEntry` theo thời gian thực khi từng trajectory entry được thêm vào. Dùng một async generator để tạo ra các snapshot audit.

3. **Xoay vòng DID (DID rotation).** Thêm cơ chế xoay vòng key vào `IdentityRegistry`. Một agent cần có khả năng publish một DID document mới với key đã cập nhật, đồng thời vẫn giữ tham chiếu `previousDid`. Bên xác minh nên chấp nhận chữ ký từ cả key hiện tại lẫn key trước đó trong một khoảng thời gian ân hạn (grace period).

4. **Đàm phán giao thức (protocol negotiation).** Triển khai khái niệm meta-protocol của ANP. Hai agent trao đổi các message `protocolNegotiation` với các định dạng ứng viên (ví dụ: "I can speak JSON-RPC" so với "I prefer REST"). Sau tối đa 3 vòng, chúng thống nhất một định dạng hoặc timeout. Định dạng đã thống nhất sẽ quyết định `TaskManager` hoặc `AuditableRunner` nào được dùng.

5. **Discovery có giới hạn tốc độ (rate-limited).** Thêm một wrapper `RateLimitedRegistry` để cache các lượt tra cứu Agent Card với TTL có thể cấu hình, và giới hạn số lượng truy vấn discovery cho mỗi agent mỗi giây. Mô phỏng tình huống 100 agent cùng lúc khám phá lẫn nhau khi khởi động (thundering herd) và đo sự khác biệt.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| MCP | "Giao thức cho các AI tool" | Một giao thức client-server để agent khám phá và dùng tool. Agent-to-tool, không phải agent-to-agent. |
| A2A | "Giao thức agent của Google" | Một giao thức ngang hàng (peer-to-peer) cho hợp tác agent, thuộc Linux Foundation. Discovery qua Agent Cards, task lifecycle 9 trạng thái, streaming qua SSE. Hỗ trợ binding JSON-RPC, REST, và gRPC. |
| ACP | "Giao tiếp agent cho doanh nghiệp" | REST API của IBM/BeeAI cho các run của agent kèm TrajectoryMetadata: mỗi response mang theo toàn bộ chuỗi suy luận và tool call. Đang sáp nhập vào A2A. |
| ANP | "Identity phi tập trung cho agent" | Một giao thức cộng đồng dùng `did:wba` (DID) cho identity mật mã học, HPKE cho E2EE, và đàm phán meta-protocol dựa trên AI cho các agent chưa từng gặp nhau. |
| Agent Card | "Danh thiếp của một agent" | Một tài liệu JSON tại `/.well-known/agent-card.json` mô tả skill, các MIME type được hỗ trợ, security scheme, và protocol binding. |
| DID | "ID phi tập trung" | Chuẩn W3C cho các identity có thể xác minh bằng mật mã học, được lưu trữ trên chính domain của agent. ANP dùng method `did:wba`. |
| TrajectoryMetadata | "Biên lai audit" | Cơ chế của ACP để gắn các bước suy luận, tool call, cùng input/output của chúng vào mỗi response của agent. |
| Meta-protocol | "Agent đàm phán cách nói chuyện" | Cách tiếp cận của ANP, trong đó agent dùng ngôn ngữ tự nhiên để tự động thống nhất định dạng dữ liệu, rồi sinh code để xử lý chúng. |
| Task | "Một đơn vị công việc" | Đối tượng có trạng thái (stateful) của A2A, theo dõi công việc từ lúc submit tới lúc hoàn thành. Bất biến một khi đạt trạng thái terminal. |

## Đọc thêm

- [Google A2A specification](https://github.com/google/A2A) : spec chính thức và SDK (v1.0.0, Linux Foundation)
- [IBM/BeeAI ACP specification](https://github.com/i-am-bee/acp) : spec OpenAPI 3.1 cho agent run và trajectory metadata
- [Agent Network Protocol](https://github.com/agent-network-protocol/AgentNetworkProtocol) : identity dựa trên DID, E2EE, đàm phán meta-protocol
- [Model Context Protocol docs](https://modelcontextprotocol.io/) : spec MCP của Anthropic (đã trình bày ở Phase 13)
- [W3C Decentralized Identifiers](https://www.w3.org/TR/did-core/) : chuẩn identity làm nền tảng cho ANP
- [RFC 9180 (HPKE)](https://www.rfc-editor.org/rfc/rfc9180) : cơ chế mã hóa mà ANP dùng cho E2EE
- [FIPA Agent Communication Language](http://www.fipa.org/specs/fipa00061/SC00061G.html) : tiền thân học thuật của các giao thức agent hiện đại
