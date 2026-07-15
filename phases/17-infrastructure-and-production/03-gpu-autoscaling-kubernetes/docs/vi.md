# GPU Autoscaling trên Kubernetes, Karpenter, KAI Scheduler, Gang Scheduling

> Ba tầng, không phải một. Karpenter cấp phát node động (dưới một phút, nhanh hơn 40% so với Cluster Autoscaler). KAI Scheduler xử lý gang scheduling, nhận biết topology, và hàng đợi phân cấp (hierarchical queues), giúp tránh bẫy partial allocation kiểu 7-trong-8, khi bảy node phải chờ và đốt tiền chỉ vì thiếu một GPU. Các bộ autoscaler ở tầng application (NVIDIA Dynamo Planner, llm-d Workload Variant Autoscaler) scale dựa trên các tín hiệu đặc thù cho inference, như queue depth, KV cache utilization, chứ không phải duty cycle của CPU/DCGM. Bẫy kinh điển của HPA là `DCGM_FI_DEV_GPU_UTIL` chỉ là một phép đo duty-cycle: 100% có thể là 10 request hoặc 100 request. vLLM cấp phát trước bộ nhớ KV cache, nên memory không bao giờ kích hoạt scale-down. Bài học này dạy bạn cách kết hợp ba tầng này với nhau, và tránh policy mặc định `WhenEmptyOrUnderutilized` của Karpenter, vốn có thể terminate các job GPU đang chạy giữa chừng inference.

**Loại:** Học
**Ngôn ngữ:** Python (thư viện chuẩn, bộ mô phỏng autoscaler theo queue-depth đơn giản)
**Kiến thức cần trước:** Phase 17 · 02 (Inference Platform Economics), Phase 17 · 04 (vLLM Serving Internals)
**Thời lượng:** ~75 phút

## Mục tiêu học tập

- Vẽ sơ đồ ba tầng autoscaling (node provisioning, gang scheduling, application-level) và nêu tên công cụ tương ứng ở mỗi tầng.
- Giải thích tại sao `DCGM_FI_DEV_GPU_UTIL` là tín hiệu HPA sai cho vLLM, và nêu hai tín hiệu thay thế (queue depth, KV cache utilization).
- Mô tả gang scheduling và kiểu lỗi partial-allocation mà KAI Scheduler ngăn chặn (7 trong 8 GPU bị rảnh).
- Nêu tên policy consolidation của Karpenter (`WhenEmptyOrUnderutilized`) có thể terminate các job GPU đang chạy, và nêu phương án thay thế an toàn năm 2026.

## Vấn đề

Team của bạn triển khai một dịch vụ LLM-serving trên Kubernetes. Bạn cấu hình HPA dùng `DCGM_FI_DEV_GPU_UTIL` làm tín hiệu. Dịch vụ luôn giữ ở mức 100% utilization suốt giờ làm việc. HPA không bao giờ scale up, vì nó đã nghĩ rằng bạn đang full tải. Bạn thêm thủ công một replica; TTFT giảm ngay. HPA vẫn không scale. Tín hiệu đang nói dối bạn.

Ở một tình huống khác, bạn dùng Cluster Autoscaler cho node. Một prompt 1 triệu token đến lúc 2 giờ sáng; cluster mất 3 phút để cấp phát node, và request bị timeout.

Ở một tình huống khác nữa, bạn deploy một model 70B cần 8 GPU trải trên 2 node. Cluster có sẵn 7 GPU rảnh và 1 GPU nữa nằm rải rác trên 3 node khác. Cluster Autoscaler cấp phát thêm một node cho GPU còn thiếu đó. Bảy node phải chờ 4 phút, đốt tiền, trong khi Kubernetes cố lấy nốt GPU cuối cùng lên.

Ba tầng, ba kiểu lỗi khác nhau. GPU-aware autoscaling năm 2026 không đơn giản là "bật HPA lên". Nó là việc kết hợp node provisioning, gang scheduling, và application-signal autoscaling.

## Khái niệm

### Tầng 1, cấp phát node (Karpenter)

Karpenter theo dõi các pod đang pending và cấp phát node trong khoảng ~45-60 giây (Cluster Autoscaler thường mất 90-120 giây cho node GPU). Nó chọn loại instance động theo ràng buộc `NodePool`, nếu pod của bạn cần 8 H100 mà cluster chưa có node phù hợp, Karpenter sẽ cấp phát trực tiếp một node mới thay vì scale một node group có sẵn.

**Bẫy consolidation**: `consolidationPolicy: WhenEmptyOrUnderutilized` mặc định của Karpenter rất nguy hiểm cho các GPU pool. Nó sẽ terminate một node GPU đang chạy để di chuyển pod sang một instance rẻ hơn và vừa vặn hơn. Với các workload inference, điều đó có nghĩa là đang chạy dở các request thì bị evict, và phải load lại model 70B trên node mới. Thiệt hại là vài phút mất năng lực xử lý cộng với các request bị lỗi.

Cấu hình an toàn cho GPU pool:

```yaml
disruption:
  consolidationPolicy: WhenEmpty
  consolidateAfter: 1h
```

Cấu hình này cho phép Karpenter consolidate các node thực sự trống sau một giờ, nhưng không bao giờ evict một job đang chạy.

### Tầng 2, gang scheduling (KAI Scheduler)

KAI Scheduler (dự án ban đầu tên "Karp" rồi đổi tên) xử lý những gì kube-scheduler mặc định không làm được:

**Gang scheduling**, lên lịch kiểu tất cả hoặc không gì cả. Một pod inference phân tán cần 8 GPU thì hoặc cả 8 GPU cùng khởi động, hoặc không GPU nào khởi động. Nếu không có cơ chế này, bạn sẽ rơi vào bẫy partial-allocation: 7 trong 8 pod khởi động, chờ vô thời hạn, đốt tiền.

**Nhận biết topology**, biết GPU nào chia sẻ NVLink, GPU nào nằm chung rack, GPU nào có InfiniBand kết nối với nhau, rồi đặt pod cho phù hợp. Một workload tensor-parallel DeepSeek-V3 67B phải nằm trên cùng một NVLink domain; KAI Scheduler tôn trọng ràng buộc đó.

**Hàng đợi phân cấp (hierarchical queues)**, nhiều team cùng cạnh tranh chung một GPU pool theo priority và quota. Job production của Team A chỉ bị job training của Team B preempt nếu luật priority cho phép.

KAI được deploy song song với kube-scheduler như một scheduler thứ hai; bạn gắn annotation vào workload để dùng nó. Cả Ray và vLLM production-stack đều tích hợp KAI.

### Tầng 3, tín hiệu ở tầng application

**Bẫy của HPA**: `DCGM_FI_DEV_GPU_UTIL` là một metric duty-cycle, nó đo xem GPU có đang làm việc tại mỗi khoảng lấy mẫu hay không. Utilization 100% có thể là 10 request đồng thời hoặc 100 request, GPU đều bận theo cả hai cách. Scale dựa trên duty cycle là scale mù quáng.

Tệ hơn, vLLM và các engine tương tự cấp phát trước bộ nhớ KV cache (lên đến `--gpu-memory-utilization`). Mức sử dụng memory luôn ở gần 90% ngay cả khi chỉ có một request. HPA dựa trên memory sẽ không bao giờ scale down được.

**Các tín hiệu thay thế cho năm 2026**:

- Queue depth (số request đang chờ prefill).
- KV cache utilization (tỷ lệ block đã được cấp phát cho các sequence đang hoạt động).
- P99 TTFT theo từng replica (tín hiệu SLA của bạn).
- Goodput (số request đáp ứng đầy đủ SLO mỗi giây).

NVIDIA Dynamo Planner và llm-d Workload Variant Autoscaler tiêu thụ các tín hiệu này và scale replica. Chúng thay thế hoàn toàn HPA cho LLM serving.

### Khi nào dùng cái gì

| Quyết định scale | Công cụ |
|----------------|------|
| Thêm/bớt node | Karpenter |
| Lên lịch job đa GPU | KAI Scheduler |
| Thêm/bớt replica | Dynamo Planner / llm-d WVA (hoặc HPA tùy chỉnh theo queue depth) |
| Chọn loại GPU | Karpenter NodePool |
| Preempt các job priority thấp | Hàng đợi của KAI Scheduler |

### Prefill/decode phân tách làm mọi thứ phức tạp hơn

Nếu bạn chạy prefill/decode phân tách (disaggregated, Phase 17 · 17), bạn sẽ có hai lớp pod với các tín hiệu scale khác nhau: pod prefill scale theo queue depth, pod decode scale theo áp lực KV cache. llm-d phơi bày các lớp này thành các `Services` riêng biệt với HPA theo từng vai trò (per-role). Đừng cố đặt một HPA duy nhất trước cả hai.

### Cold start cũng quan trọng ở đây

Việc giảm thiểu cold-start (Phase 17 · 10) là nơi thời gian cấp phát node trở nên hiện rõ với người dùng. Thời gian warm-up 45-60 giây của Karpenter, cộng thêm việc load model 20GB, cộng thêm khởi tạo engine, khiến một request từ trạng thái zero mất 2-5 phút. Hãy duy trì một warm pool (`min_workers=1`) cho các đường dẫn SLO-critical, hoặc dùng checkpointing kiểu Modal ở tầng application.

### Những con số cần nhớ

- Thời gian cấp phát node của Karpenter: ~45-60s so với ~90-120s của Cluster Autoscaler (node GPU).
- KAI Scheduler ngăn lãng phí do partial-allocation, bẫy 7-trong-8.
- Dùng `DCGM_FI_DEV_GPU_UTIL` làm tín hiệu HPA: hỏng; hãy dùng queue depth hoặc KV utilization.
- `WhenEmptyOrUnderutilized` của Karpenter: terminate các job GPU đang chạy. Dùng `WhenEmpty + consolidateAfter: 1h` cho inference.

```figure
autoscaling
```

## Thực hành

`code/main.py` mô phỏng một autoscaler ba tầng trên một workload GPU dạng bùng phát (bursty). So sánh HPA ngây thơ (theo duty cycle), HPA theo queue-depth, và scaling có gang-schedule bằng KAI. Báo cáo số request không được đáp ứng, số phút GPU rảnh, và một điểm số tổng hợp.

## Sản phẩm đầu ra

Bài học này tạo ra `outputs/skill-gpu-autoscaler-plan.md`. Với topology của cluster, hình dạng workload, và SLO cho trước, nó thiết kế một kế hoạch autoscaling ba tầng.

## Bài tập

1. Chạy `code/main.py`. Dưới một workload bùng phát, HPA theo duty-cycle ngây thơ bỏ lỡ bao nhiêu request mà HPA theo queue-depth bắt được? Sự khác biệt đến từ đâu?
2. Thiết kế một Karpenter NodePool cho một cluster serving Llama 3.3 70B FP8 trên H100 SXM5. Xác định `capacity-type`, `disruption.consolidationPolicy`, `consolidateAfter`, và một taint giữ các workload không dùng GPU tránh xa các node này.
3. Team của bạn báo cáo rằng các deployment bị kẹt ở trạng thái Pending vì "có GPU rảnh nhưng pod không lên lịch được". Hãy chẩn đoán, đây là lỗi của Karpenter, kube-scheduler, hay KAI Scheduler? Metric nào giúp xác nhận?
4. Chọn một tín hiệu để autoscale các pod prefill phân tán, và một tín hiệu khác cho pod decode. Giải thích lý do cho cả hai lựa chọn.
5. Tính chi phí của bẫy consolidation `WhenEmptyOrUnderutilized` trên một dịch vụ production chạy 24x7, trung bình có 60 sự kiện làm rớt request mỗi ngày với P99 TTFT > 10s.

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|------------------------|
| Karpenter | "bộ cấp phát node" | Bộ autoscaler node của Kubernetes; cấp phát dưới một phút |
| Cluster Autoscaler | "bộ scaler cũ" | Tiền thân của bộ autoscaler node Kubernetes; chậm hơn, theo nhóm |
| KAI Scheduler | "bộ scheduler GPU" | Scheduler thứ hai cho gang scheduling + topology + hàng đợi |
| Gang scheduling | "tất cả hoặc không gì cả" | Lên lịch N pod theo kiểu nguyên tử (atomic), hoặc hoãn tất cả |
| Nhận biết topology | "nhận biết rack" | Đặt pod dựa trên vị trí NVLink/IB/rack |
| `DCGM_FI_DEV_GPU_UTIL` | "utilization GPU" | Metric duty-cycle; KHÔNG phải tín hiệu scaling cho LLM |
| Queue depth | "request đang chờ" | Tín hiệu HPA đúng cho scaling theo prefill |
| KV cache utilization | "áp lực bộ nhớ" | Tín hiệu HPA đúng cho scaling theo decode |
| Consolidation | "consolidation của Karpenter" | Việc terminate node để chuyển sang loại instance rẻ hơn |
| `WhenEmpty + 1h` | "consolidation an toàn" | Policy không evict các job GPU đang chạy |

## Đọc thêm

- [KAI Scheduler GitHub](https://github.com/kai-scheduler/KAI-Scheduler), tài liệu thiết kế và các ví dụ cấu hình.
- [Karpenter Disruption Controls](https://karpenter.sh/docs/concepts/disruption/), ngữ nghĩa của consolidation policy và các giá trị mặc định an toàn cho GPU.
- [NVIDIA, Disaggregated LLM Inference on Kubernetes](https://developer.nvidia.com/blog/deploying-disaggregated-llm-inference-workloads-on-kubernetes/), các tín hiệu scaling của Dynamo Planner.
- [Ray docs, KAI Scheduler for RayClusters](https://docs.ray.io/en/latest/cluster/kubernetes/k8s-ecosystem/kai-scheduler.html), mô hình tích hợp với Ray.
- [AWS EKS Compute and Autoscaling Best Practices](https://docs.aws.amazon.com/eks/latest/best-practices/aiml-compute.html), hướng dẫn dành riêng cho Kubernetes được quản lý.
- [llm-d GitHub](https://github.com/llm-d/llm-d), thiết kế Workload Variant Autoscaler.
