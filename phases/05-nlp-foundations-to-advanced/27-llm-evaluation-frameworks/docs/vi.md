# LLM Evaluation - RAGAS, DeepEval, G-Eval

> Exact-match và F1 bỏ sót sự tương đương về ngữ nghĩa. Human review thì không scale được. LLM-as-judge chính là câu trả lời cho production, miễn là được calibrate đủ để có thể tin vào con số nó đưa ra.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 5 · 13 (Question Answering), Phase 5 · 14 (Information Retrieval)
**Time:** ~75 phút

## Vấn Đề

RAG system của bạn trả lời: "June 29th, 2007."
Gold reference là: "June 29, 2007."
Exact Match chấm 0 điểm. F1 chấm khoảng 75%. Một con người sẽ chấm 100%.

Giờ nhân con số đó với 10.000 test case. Rồi lại nhân tiếp với mỗi lần thay đổi retriever, chunking, prompt, hay model. Bạn cần một evaluator hiểu được ý nghĩa, chạy rẻ ở quy mô lớn, không nói dối về regression, và chỉ ra đúng những failure mode cần chú ý.

Năm 2026 có ba framework làm chủ bài toán này.

- **RAGAS.** Retrieval-Augmented Generation ASsessment. Bốn RAG metric (faithfulness, answer-relevance, context-precision, context-recall) với backend là NLI + LLM-judge. Có nền tảng nghiên cứu, nhẹ.
- **DeepEval.** Giống như Pytest nhưng dành cho LLM. Các metric G-Eval, task-completion, hallucination, bias. CI/CD-native.
- **G-Eval.** Một phương pháp (và cũng là một metric trong DeepEval): LLM-as-judge kết hợp chain-of-thought, custom criteria, điểm số từ 0 đến 1.

Cả ba đều dựa vào LLM-as-judge. Bài học này sẽ xây dựng trực giác về phương pháp này và lớp trust layer đi kèm nó.

## Khái Niệm

![Four evaluation dimensions, LLM-as-judge architecture](../assets/llm-evaluation.svg)

**LLM-as-judge.** Thay một metric tĩnh bằng một LLM chấm điểm output dựa trên rubric. Với `(query, context, answer)` cho trước, prompt một judge LLM: "Score 0-1 on faithfulness." Trả về điểm số.

Vì sao nó hiệu quả: LLM xấp xỉ được đánh giá của con người với chi phí chỉ bằng một phần rất nhỏ. GPT-4o-mini với giá khoảng $0.003 cho mỗi case được chấm cho phép chạy eval regression trên 1000 mẫu với chi phí dưới $5.

Vì sao nó thất bại một cách âm thầm:

1. **Judge bias.** Judge có xu hướng thích câu trả lời dài hơn, câu trả lời đến từ chính model family của nó, câu trả lời khớp với style của prompt.
2. **JSON parsing failures.** JSON hỏng → điểm NaN → bị loại khỏi aggregate một cách âm thầm. Người dùng RAGAS đều biết nỗi đau này. Hãy gate bằng try/except cùng với một failure mode tường minh.
3. **Drift qua các phiên bản model.** Upgrade judge sẽ làm thay đổi mọi metric. Hãy freeze judge model + version.

**Bộ tứ RAG.**

| Metric | Câu hỏi | Backend |
|--------|----------|---------|
| Faithfulness | Mỗi claim trong câu trả lời có đến từ context đã retrieve hay không? | NLI-based entailment |
| Answer relevance | Câu trả lời có đúng trọng tâm câu hỏi hay không? | Sinh ra các câu hỏi giả định từ answer; so sánh với câu hỏi thật |
| Context precision | Trong số các chunk đã retrieve, tỷ lệ nào là relevant? | LLM-judge |
| Context recall | Retrieval có trả về đầy đủ những gì cần thiết không? | LLM-judge so với gold answer |

**G-Eval.** Định nghĩa một criterion tùy chỉnh: "Câu trả lời có trích dẫn đúng nguồn không?" Framework sẽ tự động mở rộng thành các bước đánh giá theo chain-of-thought, rồi chấm điểm từ 0 đến 1. Phù hợp với những khía cạnh chất lượng đặc thù theo domain mà RAGAS không bao phủ.

**Calibration.** Đừng bao giờ tin điểm số thô của judge cho tới khi bạn có correlation với human label. Chạy trên 100 example đã được gán nhãn thủ công. Vẽ biểu đồ judge so với human. Tính Spearman rho. Nếu rho < 0.7, rubric của judge cần được chỉnh sửa lại.

## Xây Dựng

### Bước 1: faithfulness với NLI (kiểu RAGAS)

```python
from typing import Callable
from transformers import pipeline

nli = pipeline("text-classification",
               model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
               top_k=None)

# `llm` is any callable: prompt str -> generated str.
# Example: llm = lambda p: client.messages.create(model="claude-haiku-4-5", ...).content[0].text
LLM = Callable[[str], str]


def atomic_claims(answer: str, llm: LLM) -> list[str]:
    prompt = f"""Break this answer into simple factual claims (one per line):
{answer}
"""
    return llm(prompt).splitlines()


def faithfulness(answer: str, context: str, llm: LLM) -> float:
    claims = atomic_claims(answer, llm)
    if not claims:
        return 0.0
    supported = 0
    for claim in claims:
        result = nli({"text": context, "text_pair": claim})[0]
        entail = next((s for s in result if s["label"] == "entailment"), None)
        if entail and entail["score"] > 0.5:
            supported += 1
    return supported / len(claims)
```

Phân rã câu trả lời thành các atomic claim. Dùng NLI để kiểm tra từng claim so với context đã retrieve. Faithfulness = tỷ lệ được support.

### Bước 2: answer relevance

```python
import numpy as np
from sentence_transformers import SentenceTransformer

# encoder: any model implementing .encode(texts, normalize_embeddings=True) -> ndarray
# e.g., encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")

def answer_relevance(question: str, answer: str, encoder, llm: LLM, n: int = 3) -> float:
    prompt = f"Write {n} questions this answer could be the answer to:\n{answer}"
    generated = [line for line in llm(prompt).splitlines() if line.strip()][:n]
    if not generated:
        return 0.0
    q_emb = np.asarray(encoder.encode([question], normalize_embeddings=True)[0])
    g_embs = np.asarray(encoder.encode(generated, normalize_embeddings=True))
    sims = [float(q_emb @ g_emb) for g_emb in g_embs]
    return sum(sims) / len(sims)
```

Nếu câu trả lời ngụ ý những câu hỏi khác với câu hỏi đã được đặt ra, relevance sẽ giảm xuống.

### Bước 3: G-Eval custom metric

```python
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams, LLMTestCase

metric = GEval(
    name="Correctness",
    criteria="The answer should be factually accurate and match the expected output.",
    evaluation_steps=[
        "Read the expected output.",
        "Read the actual output.",
        "List factual claims in the actual output.",
        "For each claim, mark supported or unsupported by the expected output.",
        "Return score = fraction supported.",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
)

test = LLMTestCase(input="When was the first iPhone released?",
                   actual_output="June 29th, 2007.",
                   expected_output="June 29, 2007.")
metric.measure(test)
print(metric.score, metric.reason)
```

Các evaluation step chính là rubric. Các bước tường minh sẽ ổn định hơn so với những prompt kiểu "score 0-1" ngầm định.

### Bước 4: CI gate

```python
import deepeval
from deepeval.metrics import FaithfulnessMetric, ContextualRelevancyMetric


def test_rag_system():
    cases = load_regression_cases()
    faith = FaithfulnessMetric(threshold=0.85)
    rel = ContextualRelevancyMetric(threshold=0.7)
    for case in cases:
        faith.measure(case)
        assert faith.score >= 0.85, f"faithfulness regression on {case.id}"
        rel.measure(case)
        assert rel.score >= 0.7, f"relevancy regression on {case.id}"
```

Ship dưới dạng một pytest file. Chạy trên mỗi PR. Chặn merge khi có regression.

### Bước 5: toy eval xây dựng từ đầu

Xem `code/main.py`. Các phép xấp xỉ chỉ dùng stdlib cho faithfulness (độ overlap giữa claim trong answer và context) và relevance (độ overlap giữa token trong answer và token trong question). Không dùng cho production. Chỉ để cho thấy hình dạng của bài toán.

## Cạm Bẫy

- **Không calibration.** Một judge có correlation 0.3 với human label chỉ là noise. Bắt buộc phải chạy calibration trước khi ship.
- **Self-evaluation.** Dùng cùng một LLM để vừa generate vừa judge sẽ làm điểm số bị thổi phồng lên 10-20%. Hãy dùng một model family khác cho vai trò judge.
- **Positional bias trong pairwise judging.** Judge có xu hướng thích lựa chọn được đưa ra đầu tiên. Luôn randomize thứ tự và chạy cả hai chiều.
- **Raw aggregate che giấu failure.** Điểm mean 0.85 thường che giấu 5% failure thảm khốc. Luôn kiểm tra bottom quantile.
- **Golden dataset rot.** Các eval set không được version hóa, trôi dạt theo thời gian, sẽ phá vỡ việc so sánh longitudinal. Hãy tag dataset ở mỗi lần thay đổi.
- **Chi phí LLM.** Ở quy mô lớn, chi phí gọi judge sẽ chiếm phần lớn tổng chi phí. Hãy dùng model rẻ nhất mà vẫn đạt ngưỡng calibration. GPT-4o-mini, Claude Haiku, Mistral-small.

## Ứng Dụng

Stack năm 2026:

| Use case | Framework |
|---------|-----------|
| Giám sát chất lượng RAG | RAGAS (4 metric) |
| CI/CD regression gate | DeepEval + pytest |
| Custom domain criteria | G-Eval bên trong DeepEval |
| Giám sát online live-traffic | RAGAS ở chế độ reference-free |
| Human-in-the-loop spot check | LangSmith hoặc Phoenix với annotation UI |
| Red-teaming / safety eval | Promptfoo + DeepEval |

Stack tiêu biểu: RAGAS để giám sát, DeepEval cho CI, G-Eval cho những khía cạnh mới. Chạy cả ba; chúng bất đồng theo cách hữu ích.

## Đóng Gói

Lưu thành `outputs/skill-eval-architect.md`:

```markdown
---
name: eval-architect
description: Design an LLM evaluation plan with calibrated judge and CI gates.
version: 1.0.0
phase: 5
lesson: 27
tags: [nlp, evaluation, rag]
---

Given a use case (RAG / agent / generative task), output:

1. Metrics. Faithfulness / relevance / context-precision / context-recall + any custom G-Eval metrics with criteria.
2. Judge model. Named model + version, rationale for cost vs accuracy.
3. Calibration. Hand-labeled set size, target Spearman rho vs human > 0.7.
4. Dataset versioning. Tag strategy, change log, stratification.
5. CI gate. Thresholds per metric, regression-window logic, bottom-quantile alert.

Refuse to rely on a judge untested against ≥50 human-labeled examples. Refuse self-evaluation (same model generates + judges). Refuse aggregate-only reporting without bottom-10% surfacing. Flag any pipeline where judge upgrade lands without parallel baseline eval.
```

## Bài Tập

1. **Dễ.** Dùng RAGAS trên 10 ví dụ RAG có chứa hallucination đã biết trước. Xác minh metric faithfulness bắt được từng trường hợp một.
2. **Trung bình.** Gán nhãn thủ công 50 câu trả lời QA theo thang 0-1 cho correctness. Chấm điểm bằng G-Eval. Đo Spearman rho giữa judge và human.
3. **Khó.** Xây dựng một pytest CI gate với DeepEval. Cố tình làm regress retriever. Xác minh gate bị fail. Thêm bottom-quantile alerting bằng cách kiểm tra threshold trên 10% điểm thấp nhất.

## Thuật Ngữ Chính

| Thuật ngữ | Người ta hay nói | Ý nghĩa thực sự |
|------|-----------------|-----------------------|
| LLM-as-judge | Chấm điểm bằng một LLM | Prompt một judge model để chấm output theo thang 0-1 dựa trên rubric. |
| RAGAS | Thư viện RAG metric | Framework eval mã nguồn mở với 4 RAG metric kiểu reference-free. |
| Faithfulness | Câu trả lời có bám sát context không? | Tỷ lệ claim trong answer được entail bởi context đã retrieve. |
| Context precision | Các chunk đã retrieve có relevant không? | Tỷ lệ chunk trong top-K thực sự có ý nghĩa. |
| Context recall | Retrieval có tìm ra đầy đủ mọi thứ không? | Tỷ lệ claim trong gold-answer được support bởi các chunk đã retrieve. |
| G-Eval | Custom LLM judge | Rubric + các bước eval theo chain-of-thought + điểm số 0-1. |
| Calibration | Tin nhưng phải kiểm chứng | Correlation Spearman giữa điểm judge và điểm human. |

## Đọc Thêm

- [Es et al. (2023). RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217) - bài báo về RAGAS.
- [Liu et al. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634) - bài báo về G-Eval.
- [DeepEval docs](https://deepeval.com/docs/metrics-introduction) - stack production mã nguồn mở.
- [Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) - biases, calibration, limits.
- [MLflow GenAI Scorer](https://mlflow.org/blog/third-party-scorers) - framework hợp nhất tích hợp RAGAS, DeepEval, Phoenix.
