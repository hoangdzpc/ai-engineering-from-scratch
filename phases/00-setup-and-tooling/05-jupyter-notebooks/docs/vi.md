# Jupyter Notebooks

> Notebook chính là bàn thí nghiệm của AI engineering. Bạn thử nghiệm ở đây, rồi đem những gì hoạt động tốt đưa vào production.

**Loại:** Build
**Ngôn ngữ:** Python
**Điều kiện tiên quyết:** Phase 0, Lesson 01
**Thời gian:** ~30 phút

## Mục tiêu học tập

- Cài đặt và khởi chạy JupyterLab, Jupyter Notebook, hoặc VS Code với extension Jupyter
- Sử dụng magic command (`%timeit`, `%%time`, `%matplotlib inline`) để benchmark và trực quan hóa ngay trong notebook
- Phân biệt khi nào nên dùng notebook, khi nào nên dùng script, và áp dụng quy trình "khám phá trong notebook, đưa lên production bằng script"
- Nhận diện và tránh các bẫy thường gặp của notebook: chạy cell không theo thứ tự, trạng thái ẩn, và rò rỉ bộ nhớ

## Vấn đề

Mọi paper AI, tutorial, và cuộc thi Kaggle đều dùng Jupyter notebook. Chúng cho phép bạn chạy code theo từng phần, xem output ngay lập tức, trộn lẫn code với phần giải thích, và lặp nhanh. Nếu bạn học AI mà không dùng notebook, chẳng khác nào làm bài tập toán mà không có giấy nháp.

Nhưng notebook cũng có những cái bẫy thật sự. Người ta dùng nó cho mọi việc, kể cả những việc nó làm rất tệ. Biết khi nào nên dùng notebook và khi nào nên dùng script sẽ giúp bạn tránh được những cơn ác mộng debug về sau.

## Khái niệm

Một notebook là một danh sách các cell. Mỗi cell là code hoặc text.

```mermaid
graph TD
    A["**Markdown Cell**\n# My Experiment\nTesting learning rate 0.01"] --> B["**Code Cell** ► Run\nmodel.fit(X, y, lr=0.01)\n---\nOutput: loss = 0.342"]
    B --> C["**Code Cell** ► Run\nplt.plot(losses)\n---\nOutput: inline plot"]
```

Kernel là một tiến trình Python chạy nền. Khi bạn chạy một cell, nó gửi code đến kernel, kernel thực thi rồi gửi kết quả trả về. Tất cả các cell đều dùng chung một kernel, nên biến (variable) vẫn tồn tại xuyên suốt giữa các cell.

```mermaid
graph LR
    A[Notebook UI] <--> B[Kernel\nPython process]
    B --> C[Keeps variables in memory]
    B --> D[Runs cells in whatever order you click]
    B --> E[Dies when you restart it]
```

Cái phần "chạy theo bất kỳ thứ tự nào bạn click" đó vừa là siêu năng lực, vừa là quả bom hẹn giờ.

## Thực hành

### Bước 1: Chọn giao diện

Ba lựa chọn, cùng một định dạng file:

| Giao diện | Cài đặt | Phù hợp cho |
|-----------|---------|----------|
| JupyterLab | `pip install jupyterlab` rồi `jupyter lab` | Trải nghiệm IDE đầy đủ, nhiều tab, file browser, terminal |
| Jupyter Notebook | `pip install notebook` rồi `jupyter notebook` | Đơn giản, nhẹ, chỉ làm việc với một notebook tại một thời điểm |
| VS Code | Cài extension "Jupyter" | Có sẵn ngay trong editor, tích hợp git, debug được |

Cả ba đều đọc và ghi cùng một file `.ipynb`. Chọn cái nào bạn thích. JupyterLab là lựa chọn phổ biến nhất trong công việc AI.

```bash
pip install jupyterlab
jupyter lab
```

### Bước 2: Các phím tắt quan trọng

Bạn làm việc trong hai chế độ. Nhấn `Escape` để vào command mode (thanh màu xanh dương bên trái), `Enter` để vào edit mode (thanh màu xanh lá).

**Command mode (dùng nhiều nhất):**

| Phím | Hành động |
|-----|--------|
| `Shift+Enter` | Chạy cell, chuyển sang cell tiếp theo |
| `A` | Chèn cell phía trên |
| `B` | Chèn cell phía dưới |
| `DD` | Xóa cell |
| `M` | Chuyển thành markdown |
| `Y` | Chuyển thành code |
| `Z` | Hoàn tác thao tác trên cell |
| `Ctrl+Shift+H` | Hiển thị toàn bộ phím tắt |

**Edit mode:**

| Phím | Hành động |
|-----|--------|
| `Tab` | Tự động hoàn thành |
| `Shift+Tab` | Hiển thị chữ ký (signature) của hàm |
| `Ctrl+/` | Bật/tắt comment |

`Shift+Enter` là phím bạn sẽ dùng hàng ngàn lần mỗi ngày. Học nó trước tiên.

### Bước 3: Các loại cell

**Code cell** chạy Python và hiển thị output:

```python
import numpy as np
data = np.random.randn(1000)
data.mean(), data.std()
```

Output: `(0.0032, 0.9987)`

**Markdown cell** render văn bản có định dạng. Dùng chúng để ghi lại bạn đang làm gì và tại sao. Hỗ trợ heading, in đậm, in nghiêng, công thức toán LaTeX (`$E = mc^2$`), bảng, và hình ảnh.

### Bước 4: Magic command

Đây không phải Python thuần. Chúng là các lệnh đặc thù của Jupyter, bắt đầu bằng `%` (line magic) hoặc `%%` (cell magic).

**Đo thời gian chạy code:**

```python
%timeit np.random.randn(10000)
```

Output: `45.2 us +/- 1.3 us per loop`

```python
%%time
model.fit(X_train, y_train, epochs=10)
```

Output: `Wall time: 2.34 s`

`%timeit` chạy code nhiều lần rồi lấy trung bình. `%%time` chỉ chạy một lần. Dùng `%timeit` cho microbenchmark, `%%time` cho các lần chạy training.

**Bật vẽ biểu đồ inline:**

```python
%matplotlib inline
```

Giờ đây mọi `plt.plot()` hoặc `plt.show()` đều render trực tiếp ngay trong notebook.

**Cài package mà không cần rời khỏi notebook:**

```python
!pip install scikit-learn
```

Tiền tố `!` cho phép chạy bất kỳ lệnh shell nào.

**Kiểm tra biến môi trường:**

```python
%env CUDA_VISIBLE_DEVICES
```

### Bước 5: Hiển thị output phong phú ngay trong notebook

Notebook tự động hiển thị biểu thức cuối cùng trong một cell. Nhưng bạn có thể kiểm soát việc này:

```python
import pandas as pd

df = pd.DataFrame({
    "model": ["Linear", "Random Forest", "Neural Net"],
    "accuracy": [0.72, 0.89, 0.94],
    "training_time": [0.1, 2.3, 45.6]
})
df
```

Kết quả này render thành một bảng HTML có định dạng, chứ không phải một khối text thô. Với biểu đồ cũng tương tự:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))
plt.plot([1, 2, 3, 4], [1, 4, 2, 3])
plt.title("Inline Plot")
plt.show()
```

Biểu đồ hiện ngay bên dưới cell. Đây chính là lý do notebook thống trị công việc AI. Bạn thấy dữ liệu, biểu đồ, và code cùng một lúc.

Với hình ảnh:

```python
from IPython.display import Image, display
display(Image(filename="architecture.png"))
```

### Bước 6: Google Colab

Colab là một Jupyter notebook miễn phí chạy trên cloud. Nó cấp cho bạn một GPU, các thư viện cài sẵn, và tích hợp với Google Drive. Không cần cài đặt gì cả.

1. Vào [colab.research.google.com](https://colab.research.google.com)
2. Upload bất kỳ file `.ipynb` nào từ khóa học này
3. Runtime > Change runtime type > T4 GPU (miễn phí)

Những khác biệt của Colab so với Jupyter chạy local:
- File không được lưu giữ giữa các phiên (session) làm việc (phải lưu vào Drive hoặc tải về máy)
- Cài sẵn: numpy, pandas, matplotlib, torch, tensorflow, sklearn
- `from google.colab import files` để upload/download file
- `from google.colab import drive; drive.mount('/content/drive')` để lưu trữ dữ liệu bền vững
- Phiên làm việc sẽ timeout sau 90 phút không hoạt động (gói miễn phí)

## Ứng dụng

### Notebook và Script: khi nào dùng cái nào

| Dùng notebook cho | Dùng script cho |
|-------------------|-----------------|
| Khám phá một dataset | Pipeline huấn luyện (training) |
| Prototype một model | Các tiện ích (utility) tái sử dụng |
| Trực quan hóa kết quả | Bất cứ thứ gì có `if __name__` |
| Giải thích công việc của bạn | Code chạy theo lịch (schedule) |
| Thử nghiệm nhanh | Code production |
| Bài tập trong khóa học | Package và thư viện |

Quy tắc: **khám phá trong notebook, đưa lên production bằng script**.

Một quy trình phổ biến trong AI:
1. Khám phá dữ liệu trong notebook
2. Prototype model của bạn trong notebook
3. Khi nó đã hoạt động, chuyển code sang file `.py`
4. Import lại các file `.py` đó vào notebook để tiếp tục thử nghiệm

### Những cái bẫy thường gặp

**Chạy cell không theo thứ tự.** Bạn chạy cell 5, rồi cell 2, rồi cell 7. Notebook chạy được trên máy bạn nhưng lại lỗi khi ai đó chạy từ trên xuống dưới. Cách khắc phục: Kernel > Restart & Run All trước khi chia sẻ.

**Trạng thái ẩn.** Bạn xóa một cell nhưng biến mà nó tạo ra vẫn còn trong bộ nhớ. Notebook trông có vẻ sạch nhưng lại phụ thuộc vào một cell ma. Cách khắc phục: Restart kernel thường xuyên.

**Rò rỉ bộ nhớ.** Load một dataset 4GB, huấn luyện một model, rồi load thêm dataset khác. Không có gì được giải phóng. Cách khắc phục: `del variable_name` và `gc.collect()`, hoặc restart kernel.

## Sản phẩm đầu ra

Bài học này tạo ra:
- `outputs/prompt-notebook-helper.md` để debug các vấn đề về notebook

## Bài tập

1. Mở JupyterLab, tạo một notebook, và dùng `%timeit` để so sánh list comprehension với numpy khi tạo một mảng 100.000 số ngẫu nhiên
2. Tạo một notebook có cả cell markdown lẫn code, load một file CSV, hiển thị một dataframe, và vẽ một biểu đồ. Sau đó chạy Kernel > Restart & Run All để xác nhận nó hoạt động từ trên xuống dưới
3. Lấy code từ `code/notebook_tips.py`, dán vào một notebook Colab, và chạy nó với GPU miễn phí

## Thuật ngữ chính

| Thuật ngữ | Người ta hay nói | Nó thực sự nghĩa là gì |
|------|----------------|----------------------|
| Kernel | "Cái thứ chạy code của tôi" | Một tiến trình Python riêng biệt thực thi các cell và giữ biến trong bộ nhớ |
| Cell | "Một khối code" | Một đơn vị có thể chạy độc lập trong notebook, hoặc là code hoặc là markdown |
| Magic command | "Mẹo hay của Jupyter" | Các lệnh đặc biệt có tiền tố `%` hoặc `%%` để điều khiển môi trường notebook |
| `.ipynb` | "File notebook" | Một file JSON chứa các cell, output, và metadata. Viết tắt của IPython Notebook |

## Đọc thêm

- [JupyterLab Docs](https://jupyterlab.readthedocs.io/) để xem đầy đủ các tính năng
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) để biết giới hạn và tính năng riêng của Colab
- [28 Jupyter Notebook Tips](https://www.dataquest.io/blog/jupyter-notebook-tips-tricks-shortcuts/) cho các phím tắt dành cho power-user
