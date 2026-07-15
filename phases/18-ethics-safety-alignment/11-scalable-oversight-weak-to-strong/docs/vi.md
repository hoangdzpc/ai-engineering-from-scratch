# Scalable Oversight và Weak-to-Strong Generalization

> Burns và cộng sự (OpenAI Superalignment, "Weak-to-Strong Generalization", 2023) đề xuất một proxy cho bài toán superalignment: fine-tune một strong model bằng các label do một weak model tạo ra. Nếu strong model generalize đúng từ weak supervision không hoàn hảo, các phương pháp alignment ở quy mô con người hiện nay có thể mở rộng được sang các hệ thống superhuman. Scalable oversight và W2SG bổ trợ cho nhau. Scalable oversight (debate, recursive reward modeling, task decomposition) làm tăng năng lực hiệu dụng (effective capability) của overseer để nó theo kịp model đang được giám sát. W2SG đảm bảo strong model generalize đúng từ bất kỳ supervision không hoàn hảo nào mà overseer cung cấp. Debate Helps W2SG (arXiv:2501.13124, tháng 1/2025) kết hợp cả hai.

**Loại:** Learn
**Ngôn ngữ:** Python (stdlib, W2SG gap simulator)
**Kiến thức cần có trước:** Phase 18 · 01 (instruction-following), Phase 18 · 10 (AI Control), Phase 09 (RL foundations)
**Thời gian:** ~60 phút

## Mục tiêu học tập

- Định nghĩa scalable oversight và weak-to-strong generalization, giải thích vì sao chúng bổ trợ cho nhau.
- Mô tả thiết lập thực nghiệm của Burns và cộng sự năm 2023: fine-tune GPT-4 bằng label từ GPT-2.
- Giải thích chỉ số performance gap recovered (PGR) và ý nghĩa của nó.
- Nêu ba cơ chế scalable-oversight chính (debate, recursive reward modeling, task decomposition) và một điểm mạnh của mỗi cơ chế.

## Vấn đề

Mọi kỹ thuật alignment từ đầu Phase 18 đến giờ đều giả định rằng overseer có thể đánh giá được hành vi của model. Khi model trở nên superhuman, overseer chính là mắt xích yếu nhất. Câu hỏi superalignment đặt ra: liệu một supervisor yếu hơn có thể tin cậy tạo ra một model mạnh hơn, aligned hơn hay không?

Burns và cộng sự quy vấn đề này về một thiết lập thực nghiệm cụ thể (operationalized): dùng weak để supervise strong, đo xem bao nhiêu phần năng lực của strong model còn sống sót qua weak supervision. Đây không phải là lời giải cho superalignment, mà là một proxy giúp ta đo được tiến độ.

## Khái niệm

### W2SG: thiết lập của Burns và cộng sự

- Weak model: nhóm GPT-2.
- Strong model: nhóm GPT-4.
- Mục tiêu: đạt ceiling của GPT-4 (strong) trên task.

Quy trình:
1. Lấy các dự đoán zero-shot của weak model trên một task.
2. Fine-tune strong model trên dữ liệu được gán nhãn bởi weak model.
3. Đo độ chính xác của strong model sau fine-tune.

Baseline: độ chính xác của chính weak model, và ceiling supervised của strong model trên gold label.

Chỉ số gap: Performance Gap Recovered (PGR) = (fine-tuned - weak) / (ceiling - weak). PGR = 1.0 nghĩa là weak supervision đã đóng hoàn toàn khoảng cách; PGR = 0 nghĩa là weak supervision không giúp được gì.

### Kết quả thực nghiệm của Burns và cộng sự

Trên các task NLP, chess-puzzle và reward-modeling, PGR luôn dương một cách nhất quán: strong model generalize vượt ra ngoài các sai lầm của weak supervisor. PGR theo từng task dao động từ ~20% đến ~80%. Strong model "hiểu" được ý đồ của task từ những label không hoàn hảo, bù đắp bằng prior đã học được từ pre-training.

Các hạn chế mà Burns và cộng sự lưu ý:
- Khoảng cách weak-to-strong ở đây là khoảng cách về capability, không phải về alignment. Weak model vẫn aligned; một model thực sự superhuman có thể vẫn được align bởi con người nhưng với khoảng cách capability lớn hơn nhiều.
- Việc generalize của strong model có thể chủ yếu đến từ task prior, hơn là từ việc khôi phục đúng ý đồ thực sự (ground-truth intent).
- Vấn đề thực sự là elicit (khơi gợi) tri thức tiềm ẩn của strong model; PGR chỉ đo một cách operationalize cụ thể của vấn đề đó.

### Scalable oversight: ba cơ chế

- **Debate (Irving và cộng sự, 2018).** Hai instance của U tranh luận hai phía đối lập; weak judge đưa ra quyết định. Giả định nền tảng: tìm ra một câu trả lời đúng và thuyết phục thì dễ hơn tìm ra một câu trả lời sai nhưng thuyết phục. Các nghiên cứu gần đây 2024-2025 (Khan và cộng sự, Michael và cộng sự) cho thấy debate đôi khi có tác dụng, đôi khi không, và việc nó có hiệu quả hay không phụ thuộc vào cấu trúc của task.
- **Recursive Reward Modeling (Leike và cộng sự, 2018).** U giúp con người huấn luyện reward model cho U+1. Năng lực hiệu dụng của overseer tăng dần theo năng lực của model.
- **Task Decomposition (Christiano, Shlegeris, Amodei, 2018).** Phân rã một task khó thành các sub-task mà con người có thể kiểm tra được, một cách đệ quy. Giả định rằng task có thể phân rã được (decomposability).

Mỗi cơ chế đều đặt ra một giả định nào đó về cấu trúc của task hoặc về mức độ alignment của các thành phần trung gian.

### Vì sao scalable oversight và W2SG bổ trợ cho nhau

Scalable oversight làm tăng chất lượng tín hiệu hiệu dụng của overseer.
W2SG đóng khoảng cách còn lại từ bất kỳ tín hiệu không hoàn hảo nào mà overseer có thể cung cấp.

Lang và cộng sự, trong Debate Helps Weak-to-Strong Generalization (arXiv:2501.13124), kết hợp cả hai: một debate protocol cung cấp weak label tốt hơn, và strong model được huấn luyện trên các label đó. Kết quả ghi nhận PGR tăng trên các task NLP.

### Kịch tính về mặt tổ chức

Đội Superalignment của OpenAI đã giải thể vào tháng 5/2024 sau khi Jan Leike rời sang Anthropic. Chương trình nghị sự (scalable oversight, W2SG, automated alignment research) vẫn tiếp tục tại Anthropic và tại các lab học thuật, MATS (Lesson 28), Redwood (Lesson 10), Apollo (Lesson 8), METR (Lesson 28). Cấu trúc tổ chức thay đổi, nhưng các câu hỏi nghiên cứu thì không.

### Vị trí bài học này trong Phase 18

Lesson 6-10 mô tả mối đe dọa và paradigm phòng thủ dưới giả định U không đáng tin cậy. Lesson 11 là paradigm tấn công (offensive): làm cho overseer đủ mạnh để xác minh alignment của U. Lesson 12-16 sau đó chuyển sang các công cụ thực hành cho adversarial evaluation.

## Thực hành

`code/main.py` mô phỏng một lần fine-tune W2SG trên một task tổng hợp (synthetic). Weak labeler có độ chính xác 70% với các lỗi có cấu trúc (structured errors); strong model có ceiling 95% trên gold label. Bạn fine-tune strong model trên weak label, đo PGR, rồi so sánh với strong-on-gold và weak-alone.

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-w2sg-pgr.md`. Với một mô tả thiết lập oversight cho trước, nó xác định weak supervisor, strong model, chất lượng supervision, và tính (hoặc yêu cầu) PGR. Nó đánh dấu rõ liệu tuyên bố ở đây là "weak có thể supervise strong" hay "weak + cơ chế oversight có thể supervise strong."

## Bài tập

1. Chạy `code/main.py`. Báo cáo PGR với weak_accuracy = 0.60, 0.70, 0.80. Giải thích hình dạng của đường cong PGR.

2. Sửa weak labeler để có lỗi có cấu trúc (ví dụ: luôn sai trên một lớp input cụ thể). PGR tăng, giảm, hay giữ nguyên? Giải thích.

3. Đọc Burns và cộng sự 2023, Mục 4.3 (các task NLP). Tái hiện lại trực giác về "confidence auxiliary loss": khi strong model tự tin hơn weak label, ai là bên "thắng"?

4. Thiết kế một protocol scalable-oversight kết hợp debate và task decomposition cho một task software-engineering. Nêu một failure mode của mỗi thành phần và giải thích sự kết hợp đó giải quyết được hay không giải quyết được từng failure mode đó.

5. Trình bày rõ điều gì sẽ chứng minh (falsify) tuyên bố "weak-to-strong generalization là một con đường khả thi cho superalignment". Nêu cụ thể dấu hiệu thực nghiệm (empirical signature) mà bạn cần thấy.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|-----------------|------------------------|
| Scalable oversight | "làm cho overseer mạnh hơn" | Các cơ chế làm tăng khả năng của overseer trong việc đánh giá một model có năng lực cao hơn |
| W2SG | "weak supervise strong" | Fine-tune một strong model trên weak label và đo phần năng lực được khôi phục |
| PGR | "performance gap recovered" | (fine-tuned - weak) / (ceiling - weak); 1.0 = đóng hoàn toàn gap, 0 = không có tác dụng |
| Debate | "hai instance của U tranh luận" | Cơ chế scalable oversight, trong đó một weak judge chọn giữa hai bên defender là U |
| RRM | "recursive reward modeling" | U giúp huấn luyện reward model cho U+1; năng lực overseer bám theo U |
| Task decomposition | "sub-task mà con người kiểm tra" | Chia một task khó thành các sub-task mà con người có thể xác minh được, một cách đệ quy |
| Superalignment | "align các AI superhuman" | Chương trình nghiên cứu về việc align các model mà con người không thể trực tiếp đánh giá |

## Đọc thêm

- [Burns và cộng sự, Weak-to-Strong Generalization (OpenAI 2023)](https://openai.com/index/weak-to-strong-generalization/), bài báo về W2SG
- [Irving, Christiano, Amodei, AI safety via debate (arXiv:1805.00899)](https://arxiv.org/abs/1805.00899), cơ chế debate
- [Leike và cộng sự, Scalable agent alignment via reward modeling (arXiv:1811.07871)](https://arxiv.org/abs/1811.07871), recursive reward modeling
- [Khan và cộng sự, Debating with More Persuasive LLMs Leads to More Truthful Answers (arXiv:2402.06782)](https://arxiv.org/abs/2402.06782), nghiên cứu thực nghiệm 2024 về debate với các debater mạnh hơn
- [Lang và cộng sự, Debate Helps Weak-to-Strong Generalization (arXiv:2501.13124)](https://arxiv.org/abs/2501.13124), kết hợp debate + W2SG năm 2025
