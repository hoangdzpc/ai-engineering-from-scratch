# Consensus (Đồng thuận) và Byzantine Fault Tolerance cho Agent

> BFT (Byzantine Fault Tolerance) cổ điển trong hệ thống phân tán gặp gỡ các LLM mang tính stochastic (ngẫu nhiên). Trong giai đoạn 2025-2026, ba hướng nghiên cứu đã xuất hiện: **CP-WBFT** (arXiv:2511.10400) gán trọng số cho mỗi phiếu bầu dựa trên một confidence probe (đầu dò độ tin cậy); **DecentLLMs** (arXiv:2507.14928) đi theo hướng leaderless (không có agent chủ trì), với các worker đề xuất song song rồi tổng hợp bằng geometric median (trung vị hình học); **WBFT** (arXiv:2505.05103) kết hợp weighted voting (biểu quyết có trọng số) với Hierarchical Structure Clustering để tách các node thành Core và Edge. Kết quả thực nghiệm thẳng thắn từ "Can AI Agents Agree?" (arXiv:2603.01213) cho thấy rằng ngay cả sự đồng thuận trên một giá trị vô hướng (scalar) ngày nay cũng rất mong manh, chỉ một agent lừa dối cũng có thể làm sụp đổ cả một Mixture-of-Agents. BFT là điều kiện cần nhưng chưa đủ. Bài học này xây dựng một giao thức BFT tối giản, đưa vào ba kiểu tấn công đặc thù cho agent (byzantine lie, sycophantic conformity, correlated-error monoculture), rồi đo xem mỗi biến thể consensus xử lý các tấn công đó ra sao.

**Loại:** Học + Xây dựng
**Ngôn ngữ:** Python (stdlib)
**Kiến thức nền:** Phase 16 · 07 (Society of Mind and Debate), Phase 16 · 13 (Shared Memory)
**Thời gian:** ~75 phút

## Vấn đề

Bạn có N agent LLM, mỗi agent đưa ra một câu trả lời. Chúng bất đồng với nhau. Majority vote (biểu quyết theo số đông) chọn nhầm câu trả lời sai vì hai agent tương quan với nhau (cùng base model, cùng dữ liệu huấn luyện, cùng kiểu lỗi). Một agent thứ ba lại vô tình sai theo một cách mới lạ, nên phe đa số ở đây thực chất là một "đa số giả" (false majority).

Giờ thêm vào một agent lừa dối: nó cố tình nói dối. Hoặc một agent sycophantic (a dua): nó đồng ý với bất kỳ ai vừa phát biểu gần nhất. Trong BFT cổ điển, giả định là các node Byzantine chỉ chiếm một phần `f < n/3` và hành xử tùy tiện. Thực tế năm 2026 là các node LLM mang tính stochastic ngay cả khi trung thực, tương quan lẫn nhau giữa các model, và bị ảnh hưởng bởi output của nhau. Bạn không thể coi chúng là các "cử tri Bernoulli" độc lập.

BFT cổ điển (PBFT, 1999) không sai, chỉ là chưa đầy đủ. Nó xử lý được việc bit bị lật tùy tiện. Nhưng nó không xử lý được trường hợp "ba agent trung thực cùng gặp một ảo giác (hallucination) vì chúng chia sẻ cùng dữ liệu huấn luyện". Bài học này xây dựng trên nền tảng của PBFT rồi bổ sung ba hướng thích ứng của giai đoạn 2025-2026.

## Khái niệm

### Những gì BFT cổ điển mang lại

Practical Byzantine Fault Tolerance (Castro & Liskov, OSDI 1999) chịu được `f < n/3` node Byzantine. Giao thức có ba pha (pre-prepare, prepare, commit) và hai primitive (signed message - thông điệp đã ký, quorum certificate - chứng chỉ đa số). Đạt được sự đồng thuận trên một giá trị duy nhất giữa `n >= 3f + 1` node, dù trung thực hay ác ý.

Những đảm bảo này rất mạnh nhưng giả định rằng:

1. **Lỗi độc lập.** Các node Byzantine không phối hợp với nhau.
2. **Node trung thực thì thực sự trung thực.** Tính đúng đắn của output từ các node trung thực không phải là vấn đề; giao thức chỉ căn chỉnh sự bất đồng.
3. **Câu hỏi có một đáp án ground-truth (sự thật nền tảng).** Đồng thuận trên một sự kiện sai vẫn được tính là đồng thuận.

Agent LLM vi phạm cả ba giả định trên. Hai agent chạy cùng base model sẽ chia sẻ cùng lỗi. Một LLM "trung thực" vẫn có thể bị ảo giác. Và với những câu hỏi mơ hồ, "sự thật" chính là những gì các agent quyết định, không hề có oracle (nguồn tham chiếu) bên ngoài nào cả.

### Ba kiểu tấn công đặc thù của LLM

**Byzantine lie (lời nói dối kiểu Byzantine).** Một agent cố tình đưa ra câu trả lời sai. BFT cổ điển xử lý được điều này nếu `f < n/3`.

**Sycophantic conformity (a dua theo đám đông).** Một agent đọc câu trả lời của các agent khác trước khi bỏ phiếu và tự căn chỉnh theo ai vừa phát biểu gần nhất. Không mang tính ác ý, nhưng lại tương quan với "tiếng nói to nhất". BFT cổ điển không ngăn được điều này vì agent vẫn vượt qua mọi kiểm tra chữ ký.

**Correlated-error monoculture (đơn nhất hóa lỗi tương quan).** Ba agent chia sẻ cùng một base model. Chúng cùng bị ảo giác ra cùng một câu trả lời sai. Phe đa số bị sai. BFT cổ điển không giúp được gì vì cả ba đều "trung thực" đồng ý với nhau.

### Các hướng giải quyết của giai đoạn 2025-2026

**CP-WBFT** (arXiv:2511.10400), Confidence-Probed Weighted BFT. Mỗi cử tri gắn kèm một confidence probe vào câu trả lời của mình (một xác suất tự báo cáo, hoặc dự đoán từ một calibration model - mô hình hiệu chỉnh riêng biệt). Trọng số phiếu bầu tỷ lệ theo độ tin cậy. Báo cáo cải thiện BFT +85.71% trên đồ thị đầy đủ (complete graph). Khắc phục cho: sycophantic conformity (các agent a dua thường có độ tin cậy thấp với lập trường mà chúng tự nguyện đưa ra).

**DecentLLMs** (arXiv:2507.14928), leaderless. Các worker agent đề xuất song song, các evaluator agent chấm điểm đề xuất, câu trả lời cuối cùng là geometric median của các vị trí đã được chấm điểm. Vững chắc khi `f < n/2`. Khắc phục cho: Byzantine lie và lỗi tương quan (geometric median vững chắc trước outlier và kéo về phía cụm dày đặc, chứ không phải giá trị trung bình bị lệch theo model).

**WBFT** (arXiv:2505.05103), Weighted BFT kết hợp Hierarchical Structure Clustering. Trọng số phiếu bầu được gán theo chất lượng câu trả lời cộng với một trust score (điểm tin cậy) học được từ lịch sử. Các agent được phân cụm thành Core và Edge; Core agent phải đạt đồng thuận trước, Edge agent theo sau. Khắc phục cho: khả năng mở rộng (đồng thuận Core nhỏ và nhanh) và một phần cho monoculture (Core có thể được chọn để đảm bảo tính đa dạng).

### Thực nghiệm: "Can AI Agents Agree?" (arXiv:2603.01213)

Bài báo đo lường sự đồng thuận trên giá trị vô hướng (scalar agreement, tức các agent LLM đồng ý với nhau trên một con số duy nhất) trên nhiều frontier model. Phát hiện của bài báo khá khó chịu:

- Ngay cả khi không có kẻ tấn công nào, các agent LLM vẫn bất đồng trên câu hỏi scalar ở tỷ lệ trên 30% tại nhiều benchmark.
- Chỉ một agent áp dụng persona (nhân vật) lừa dối cũng có thể kéo lệch consensus của Mixture-of-Agents đi hơn 40 điểm phần trăm so với baseline trung thực.
- Tỷ lệ bất đồng tương quan với mức độ đa dạng của model, các ensemble không đồng nhất (heterogeneous) bất đồng nhiều hơn ensemble đồng nhất (homogeneous) (điều tốt: lỗi ít tương quan hơn) nhưng cũng hội tụ chậm hơn (điều xấu: thời gian đạt đồng thuận lâu hơn).

Bài học rút ra: BFT cho bạn cỗ máy để căn chỉnh các output, nhưng nó không cho bạn biết output đã được căn chỉnh đó có đúng hay không. Hãy kết hợp cùng verification (Phase 16 · 08, chuyên môn hóa vai trò), diversity (Phase 16 · 15, các biến thể debate), và evaluator agent (Phase 16 · 24, benchmark).

### Giao thức lõi, dạng tối giản

Một vòng BFT tối giản dành cho agent LLM:

```
1. task arrives; each agent i produces answer a_i
2. each agent attaches confidence probe c_i in [0, 1]
3. aggregator collects (a_i, c_i) from all n agents
4. aggregator groups by semantic cluster (equivalent answers)
5. aggregator computes weight for each cluster C:
     w(C) = sum_{i in C} c_i
6. winner = cluster with max weight, if max > threshold * sum(c_i)
   else: retry or escalate
7. minority clusters logged with provenance for post-hoc audit
```

Bước semantic clustering (phân cụm theo ngữ nghĩa) chính là điểm đặc thù của LLM. Hai câu trả lời "the study reports 4.2%" và "4.2% improvement" thuộc cùng một cụm. Một phép kiểm tra so khớp chuỗi (string-equality) đơn giản sẽ bỏ lỡ điều này. Trong môi trường production, hãy dùng một embedding model rẻ tiền hoặc một bước canonicalization (chuẩn hóa) tường minh.

### Điều chỉnh threshold (ngưỡng)

Tham số `threshold` quyết định khi nào chấp nhận và khi nào phải thử lại. Quá thấp: bạn sẽ chấp nhận cả những phe đa số yếu ớt. Quá cao: bạn sẽ không bao giờ chấp nhận được gì. Khoảng thực nghiệm: 0.5-0.67 cho `n=5-7` agent, cao hơn với `n` nhỏ hơn. Dưới ngưỡng, hãy escalate (leo thang) lên con người hoặc một ensemble agent khác.

### Những chỗ consensus không giúp được gì

- **Câu hỏi mơ hồ.** Nếu câu hỏi không có ground truth, consensus chỉ là một ý kiến. Hãy gọi đúng tên nó.
- **Câu hỏi ghép (compound question).** "Viết code và giải thích nó", đây là hai câu trả lời. Hãy vote riêng cho từng phần.
- **Nhiều vòng đối kháng (adversarial multi-round).** Nếu các agent có thể quan sát các vòng trước và bắt chước nhau (Du 2023, debate), chúng bắt đầu đồng ý với nhau bất kể đúng sai. Hãy giới hạn số vòng (thường là 2-3).

## Thực hành

`code/main.py` triển khai:

- `AgentVoter`, một policy được lập trình sẵn (scripted) trả về (answer, confidence).
- `MajorityVote`, biểu quyết theo số đông kiểu cổ điển (plurality).
- `CPWBFT`, biểu quyết có trọng số theo confidence kết hợp semantic clustering.
- `DecentLLMs`, tổng hợp bằng geometric median trên các đề xuất đã được chấm điểm.
- `Scenario`, chạy từng aggregator (bộ tổng hợp) dưới ba mẫu tấn công.

Các mẫu tấn công được triển khai:

1. `byzantine`: một agent nói dối với độ tin cậy cao.
2. `sycophancy`: một agent sao chép câu trả lời đầu tiên nó nhìn thấy, kèm theo độ tin cậy tương ứng.
3. `monoculture`: ba agent cùng chia sẻ một câu trả lời sai (lỗi tương quan) với độ tin cậy vừa phải.

Chạy:

```
python3 code/main.py
```

Kết quả kỳ vọng: một bảng (attack, aggregator) -> câu trả lời cuối cùng, với câu trả lời đúng được đánh dấu nổi bật. Plurality thất bại trong trường hợp monoculture. Trọng số theo confidence của CPWBFT giúp giảm nhẹ sycophancy. Geometric median của DecentLLMs kéo về phía cụm trung thực khi monoculture chiếm chưa tới một nửa quần thể.

## Ứng dụng

`outputs/skill-consensus-designer.md` thiết kế một giao thức consensus cho một ensemble đa agent: phương pháp clustering, cách gán trọng số, threshold, và chính sách escalation cho các vòng dưới ngưỡng.

## Triển khai

Trước khi triển khai bất kỳ cơ chế consensus nào:

- **Attack-test với ít nhất ba mẫu tấn công** ở trên. Giao thức của bạn nên thất bại một cách có thể dự đoán được, chứ không phải âm thầm.
- **Ghi log mọi minority cluster** (cụm thiểu số) kèm provenance (nguồn gốc). Các minority cluster chính là hệ thống cảnh báo sớm cho lỗi tương quan.
- **Áp đặt số vòng có giới hạn.** Không nên "cứ tranh luận tiếp cho tới khi đồng thuận", vì điều đó khuyến khích sycophancy.
- **Tách biệt sự đồng thuận khỏi tính đúng đắn.** Output của consensus phải đi qua một verifier (bộ xác minh) độc lập với ensemble.
- **Giám sát tỷ lệ đồng thuận.** Tỷ lệ tăng vọt nghĩa là có thiên hướng a dua (conformity bias); tỷ lệ giảm mạnh nghĩa là model đang drift (trôi dạt).

## Bài tập

1. Chạy `code/main.py`. Xác nhận rằng plurality thất bại trước tấn công monoculture, còn CPWBFT giảm nhẹ một phần khi độ tin cậy của monoculture dưới 0.7.
2. Thêm mẫu tấn công thứ tư: **silent abstention** (im lặng không bỏ phiếu), một agent từ chối trả lời ("Tôi không biết"). Mỗi aggregator nên xử lý sự im lặng này ra sao? Hãy triển khai lựa chọn của bạn.
3. Chuyển semantic clustering từ canonicalization theo chuỗi sang embedding-similarity (dùng bất kỳ embedding model mã nguồn mở nào). Điều gì xảy ra với tấn công sycophancy?
4. Đọc CP-WBFT (arXiv:2511.10400). Triển khai bước calibration cho confidence probe (một calibration model riêng biệt kiểm tra độ tin cậy tự báo cáo của mỗi agent). Đo mức cải thiện độ chính xác trên kịch bản monoculture.
5. Đọc "Can AI Agents Agree?" (arXiv:2603.01213). Tái hiện một thí nghiệm scalar-agreement đơn giản hóa: ba agent, một câu hỏi scalar, prompt kiểu persona lừa dối. CPWBFT hay DecentLLMs bắt được điều này?

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| BFT | "Byzantine fault tolerance" | Giao thức Castro-Liskov 1999 cho consensus với `f < n/3` lỗi tùy tiện. |
| Byzantine | "Bất kỳ hành vi xấu nào" | Một node có thể nói dối, làm rớt thông điệp, lỗi âm thầm, bất cứ điều gì ngoại trừ "crash an toàn". |
| Confidence probe | "Bạn tự tin đến mức nào?" | Xác suất tự báo cáo hoặc do calibrator dự đoán, được gắn kèm với một phiếu bầu. |
| Semantic clustering | "Cùng câu trả lời, khác từ ngữ" | Nhóm các câu trả lời tương đương lại trước khi đếm phiếu. |
| Geometric median | "Điểm trung tâm vững chắc" | Điểm cực tiểu hóa tổng khoảng cách tới các điểm mẫu. Vững chắc trước outlier, khác với mean. |
| Monoculture | "Cùng model, cùng lỗi" | Lỗi tương quan khi các agent chia sẻ cùng dữ liệu huấn luyện hoặc cùng base model. |
| Sycophantic conformity | "A dua theo tiếng nói to nhất" | Phiếu bầu của một agent bị thiên lệch theo ai phát biểu đầu tiên/lớn tiếng nhất. |
| Core/Edge | "BFT phân cấp" | Cách chia của WBFT: Core nhỏ đạt consensus trước, Edge node theo sau. Giới hạn độ trễ. |

## Đọc thêm

- [Castro & Liskov, Practical Byzantine Fault Tolerance (OSDI 1999)](https://pmg.csail.mit.edu/papers/osdi99.pdf), nền tảng gốc
- [CP-WBFT, Confidence-Probe Weighted BFT](https://arxiv.org/abs/2511.10400), gán trọng số phiếu bầu theo confidence
- [DecentLLMs, leaderless multi-agent consensus](https://arxiv.org/abs/2507.14928), tổng hợp bằng geometric median
- [WBFT, Weighted BFT with Hierarchical Structure Clustering](https://arxiv.org/abs/2505.05103), tách Core/Edge để giới hạn độ trễ
- [Can AI Agents Agree?](https://arxiv.org/abs/2603.01213), sự mong manh của scalar-agreement và tấn công persona lừa dối
