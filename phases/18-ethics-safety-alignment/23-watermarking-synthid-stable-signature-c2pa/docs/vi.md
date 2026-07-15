# Watermarking - SynthID, Stable Signature, C2PA

> Ba công nghệ định hình việc xác lập nguồn gốc (provenance) cho nội dung do AI tạo ra trong năm 2026. SynthID (Google DeepMind) - watermarking cho ảnh ra mắt tháng 8/2023, cho text + video tháng 5/2024 (Gemini + Veo), text được mã nguồn mở tháng 10/2024 qua Responsible GenAI Toolkit, unified multi-media detector ra mắt tháng 11/2025 cùng với Gemini 3 Pro. Watermarking text điều chỉnh xác suất sampling của next-token một cách không thể nhận biết bằng mắt thường; watermark cho image/video sống sót qua nén, cắt (cropping), filter, thay đổi frame-rate. Stable Signature (Fernandez et al., ICCV 2023, arXiv:2303.15435) - fine-tune latent diffusion decoder để mọi output đều chứa một message cố định; ảnh được crop (còn 10% nội dung) vẫn được phát hiện với tỷ lệ >90% tại FPR<1e-6. Nghiên cứu tiếp nối "Stable Signature is Unstable" (arXiv:2405.07145, tháng 5/2024) cho thấy việc fine-tuning có thể loại bỏ watermark trong khi vẫn giữ nguyên chất lượng. C2PA - tiêu chuẩn metadata được ký số bằng cryptography, chống giả mạo (C2PA 2.2 Explainer 2025). Watermarking và C2PA bổ trợ cho nhau: metadata có thể bị loại bỏ nhưng mang thông tin provenance phong phú hơn; watermark tồn tại qua quá trình transcode nhưng mang ít thông tin hơn.

**Type:** Build
**Languages:** Python (stdlib, token-watermark embed + detect)
**Prerequisites:** Phase 10 · 04 (sampling), Phase 01 · 09 (information theory)
**Time:** ~75 phút

## Learning Objectives

- Mô tả token-level watermarking (kiểu SynthID-text) và cơ chế giúp nó có thể được phát hiện.
- Mô tả Stable Signature và cuộc tấn công loại bỏ (removal attack) năm 2024 đã phá vỡ nó.
- Nêu vai trò của C2PA và lý do nó bổ trợ cho watermarking.
- Mô tả các giới hạn chính: tín hiệu đặc thù theo model, độ bền (robustness) khi bị paraphrase, và các tấn công giữ nguyên ý nghĩa (meaning-preserving attacks) (arXiv:2508.20228).

## The Problem

Giai đoạn 2023-2024 chứng kiến deepfake và nội dung do AI tạo ra xâm nhập vào bối cảnh chính trị và tiêu dùng ở quy mô lớn. Watermarking được đề xuất như một tín hiệu provenance mang tính kỹ thuật: đánh dấu nội dung ngay tại thời điểm tạo ra, để phát hiện sau đó. Bằng chứng năm 2025 cho thấy: không có watermark nào bền vững tuyệt đối trong mọi điều kiện, nhưng khi kết hợp thêm lớp metadata C2PA, tổ hợp này tạo ra một câu chuyện provenance khả dụng trong thực tế.

## The Concept

### Watermarking cho text (kiểu SynthID-text)

Cơ chế của Kirchenbauer et al. 2023, được Google đưa vào sản phẩm:

1. Ở mỗi bước decoding, hash K token trước đó để tạo ra một cách phân chia (partition) giả ngẫu nhiên của vocabulary thành tập "green" và tập "red".
2. Thiên vị (bias) sampling về phía tập green bằng cách cộng thêm δ vào logit của các token green.
3. Kết quả sinh ra chứa nhiều token green hơn mức mà xác suất ngẫu nhiên sẽ tạo ra.

Phát hiện (detection): hash lại từng prefix, đếm số token green trong đoạn sinh ra, tính z-score. Z-score dương (>0) đối với text có watermark, và gần bằng 0 đối với text do con người viết.

Đặc điểm:
- Không thể nhận biết bằng mắt thường đối với người đọc (δ đủ nhỏ để tổn thất chất lượng là không đáng kể).
- Có thể phát hiện được nếu có quyền truy cập vào hàm phân chia vocabulary.
- Không bền khi bị paraphrase, việc viết lại văn bản sẽ phá hủy tín hiệu.

SynthID-text được mã nguồn mở vào tháng 10/2024 qua Responsible GenAI Toolkit của Google.

### Stable Signature (image)

Fernandez et al. ICCV 2023. Fine-tune latent diffusion decoder để mọi ảnh được sinh ra đều chứa một message nhị phân cố định được nhúng vào latent representation. Việc phát hiện được thực hiện bằng cách decode từ latent thông qua một neural decoder. Ảnh bị crop (chỉ còn 10% nội dung) vẫn được phát hiện với tỷ lệ >90% tại FPR<1e-6.

Nghiên cứu "Stable Signature is Unstable" (arXiv:2405.07145) tháng 5/2024 cho thấy: fine-tuning decoder có thể loại bỏ watermark trong khi vẫn giữ nguyên chất lượng ảnh. Việc fine-tuning đối kháng (adversarial) sau khi sinh ảnh có chi phí thấp; độ bền đối kháng (adversarial robustness) của watermark là hạn chế.

### SynthID unified detector (tháng 11/2025)

Cùng với Gemini 3 Pro: một multi-media detector đọc được tín hiệu SynthID từ text, image, audio, và video chỉ qua một API duy nhất. Việc này hợp nhất toàn bộ hệ thống provenance của Google.

### C2PA

Coalition for Content Provenance and Authenticity. Đây là tiêu chuẩn metadata được ký số bằng cryptography, chống giả mạo. C2PA 2.2 Explainer (2025). Một C2PA manifest ghi lại các claim về provenance (ai đã tạo, khi nào, những biến đổi gì) được ký bằng khóa của người tạo.

Bổ trợ cho watermarking:
- Metadata có thể bị loại bỏ; watermark thì không (dễ dàng bị loại bỏ như vậy).
- Metadata phong phú (toàn bộ chuỗi provenance); watermark chỉ mang được một số bit.
- C2PA phụ thuộc vào việc các nền tảng có áp dụng hay không; watermark được nhúng tự động.

Google tích hợp cả hai vào Search, Ads, và tính năng "About this image."

### Limitations

- **Đặc thù theo model.** SynthID chỉ watermark những nội dung sinh ra từ các model có hỗ trợ SynthID. Nội dung sinh ra từ một model không hỗ trợ SynthID sẽ không có watermark, vì vậy "không có tín hiệu SynthID" không phải là bằng chứng cho tính xác thực.
- **Paraphrase.** Watermark cho text không sống sót qua việc paraphrase giữ nguyên ý nghĩa.
- **Transformation attacks.** arXiv:2508.20228 (2025) cho thấy các tấn công giữ nguyên ý nghĩa có thể phá hủy cả watermark cho text lẫn nhiều loại watermark cho image.
- **Loại bỏ qua fine-tune.** Theo "Stable Signature is Unstable," việc fine-tuning sau khi sinh nội dung có thể loại bỏ watermark đã được nhúng.

### EU AI Act Article 50

Transparency Code cho việc gắn nhãn nội dung do AI tạo ra (bản draft đầu tiên tháng 12/2025, bản draft thứ hai tháng 3/2026, dự kiến hoàn thiện vào tháng 6/2026 theo [trang trạng thái của European Commission](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)). Tính đến tháng 4/2026, Code vẫn còn ở dạng draft và mốc thời gian có thể thay đổi. Đây là lớp quy định (regulatory) đòi hỏi phải có lớp kỹ thuật tương ứng. Deepfake bắt buộc phải được gắn nhãn.

### Where this fits in Phase 18

Lesson 22-23 nói về những gì model tạo ra (dữ liệu riêng tư, tín hiệu provenance). Lesson 27 đề cập đến quản trị (governance) dữ liệu huấn luyện. Lesson 24 là khung quy định (regulatory framework) đòi hỏi các biện pháp kỹ thuật này.

## Use It

`code/main.py` xây dựng một watermark text đơn giản (toy). Token là các số nguyên 0..N-1; sampling có watermark sẽ thiên vị về phía tập green được xác định bởi hash. Một detector tính z-score dựa trên số token green. Bạn có thể quan sát khả năng phát hiện với các đoạn sinh ra 1000 token, xem paraphrase phá hủy tín hiệu như thế nào, và đo tỷ lệ false-positive trên văn bản do con người viết.

## Ship It

Lesson này tạo ra `outputs/skill-provenance-audit.md`. Với một content deployment kèm theo một claim về provenance, nó thực hiện audit: cơ chế watermark (nếu có), chuỗi ký C2PA (nếu có), độ bền đối kháng (adversarial robustness) của từng cơ chế, và mức độ bao phủ theo từng modality.

## Exercises

1. Chạy `code/main.py`. Báo cáo z-score cho đoạn sinh ra 1000 token có watermark so với văn bản do con người viết. Xác định tỷ lệ false-positive tại ngưỡng độ tin cậy (confidence threshold) 95%.

2. Cài đặt một paraphrase attack thay thế 30% token bằng từ đồng nghĩa. Đo lại z-score.

3. Đọc Section 6 của Kirchenbauer et al. 2023 về robustness. Vì sao watermark cho text thất bại khi bị paraphrase, trong khi watermark cho image lại sống sót qua việc cropping?

4. Thiết kế một deployment sử dụng SynthID-text kết hợp với metadata C2PA. Mô tả chuỗi provenance mà người dùng cuối nhìn thấy. Xác định một failure mode của mỗi thành phần.

5. Kết quả năm 2024 của "Stable Signature is Unstable" cho thấy fine-tuning có thể loại bỏ watermark trên image. Thiết kế một biện pháp kiểm soát (deployment control) để hạn chế kiểu tấn công này, ví dụ như yêu cầu các checkpoint đã fine-tune phải được release dưới dạng đã ký (signed releases).

## Key Terms

| Term | What people say | What it actually means |
|------|-----------------|------------------------|
| SynthID | "watermark của Google" | Tín hiệu provenance đa modal (cross-modal); text, image, audio, video |
| Token watermark | "kiểu Kirchenbauer" | Watermark cho text dựa trên biased-sampling, phát hiện được qua z-score của green-token |
| Stable Signature | "watermark cho ảnh" | Watermark dựa trên decoder đã fine-tune; ICCV 2023 |
| C2PA | "tiêu chuẩn metadata" | Metadata provenance được ký số bằng cryptography, chống giả mạo |
| Paraphrase robustness | "viết lại có phá được không" | Đặc tính của watermark cho text; hiện còn hạn chế |
| Fine-tune removal | "adversarial unwatermark" | Tấn công loại bỏ watermark trên image bằng cách fine-tune decoder |
| Cross-modal detector | "SynthID hợp nhất" | API hợp nhất đa modality ra mắt tháng 11/2025 |

## Further Reading

- [Kirchenbauer et al. - A Watermark for Large Language Models (ICML 2023, arXiv:2301.10226)](https://arxiv.org/abs/2301.10226) - cơ chế token-watermark
- [Fernandez et al. - Stable Signature (ICCV 2023, arXiv:2303.15435)](https://arxiv.org/abs/2303.15435) - bài báo về watermark cho image
- ["Stable Signature is Unstable" (arXiv:2405.07145)](https://arxiv.org/abs/2405.07145) - cuộc tấn công loại bỏ watermark
- [Google DeepMind - SynthID](https://deepmind.google/models/synthid/) - watermark đa modal (cross-modal)
- [C2PA 2.2 Explainer (2025)](https://c2pa.org/specifications/specifications/2.2/explainer/Explainer.html) - tiêu chuẩn metadata
