# Thiết lập Editor

> Editor của bạn chính là phi công phụ. Cấu hình nó một lần để nó không cản đường bạn mà còn giúp bạn làm việc hiệu quả hơn.

**Loại:** Build
**Ngôn ngữ:** --
**Điều kiện tiên quyết:** Phase 0, Lesson 01
**Thời gian:** ~20 phút

## Mục tiêu học tập

- Cài đặt VS Code cùng các extension thiết yếu cho Python, Jupyter, linting, và remote SSH
- Cấu hình format-on-save, type checking, và cuộn output của notebook cho các workflow AI
- Thiết lập Remote SSH để chỉnh sửa và debug code trên các máy GPU từ xa như thể đang làm việc cục bộ
- Đánh giá các editor thay thế (Cursor, Windsurf, Neovim) và những đánh đổi (tradeoff) của chúng đối với công việc AI

## Vấn đề

Bạn sẽ dành hàng nghìn giờ trong editor để viết Python, chạy notebook, debug training loop, và SSH vào các máy GPU. Một editor cấu hình sai sẽ biến mỗi phiên làm việc thành một chuỗi trở ngại: không có autocomplete, không có type hint, không có inline error, phải format thủ công, và một workflow terminal cồng kềnh.

Thiết lập đúng cách chỉ mất 20 phút. Bỏ qua bước này khiến bạn mất 20 phút mỗi ngày.

## Khái niệm

Một thiết lập editor cho AI engineering cần năm thứ:

```mermaid
graph TD
    L5["5. Remote Development<br/>SSH vào GPU box, cloud VM"] --> L4
    L4["4. Terminal Integration<br/>Chạy script, debug, theo dõi GPU"] --> L3
    L3["3. AI-Specific Settings<br/>Auto-format, type checking, rulers"] --> L2
    L2["2. Extensions<br/>Python, Jupyter, Pylance, GitLens"] --> L1
    L1["1. Base Editor<br/>VS Code, miễn phí, mở rộng được, phổ biến"]
```

## Xây dựng

### Bước 1: Cài đặt VS Code

VS Code là editor được khuyến nghị. Nó miễn phí, chạy trên mọi hệ điều hành, hỗ trợ Jupyter notebook hạng nhất, và hệ sinh thái extension bao phủ mọi thứ bạn cần cho công việc AI.

Tải về từ [code.visualstudio.com](https://code.visualstudio.com/).

Kiểm tra từ terminal:

```bash
code --version
```

Nếu lệnh `code` không được tìm thấy trên macOS, mở VS Code, nhấn `Cmd+Shift+P`, gõ "Shell Command", và chọn "Install 'code' command in PATH".

### Bước 2: Cài đặt các Extension thiết yếu

Mở integrated terminal trong VS Code (`Ctrl+`` ` hoặc `` Cmd+` ``) và cài đặt các extension quan trọng cho công việc AI:

```bash
code --install-extension ms-python.python
code --install-extension ms-python.vscode-pylance
code --install-extension ms-toolsai.jupyter
code --install-extension eamodio.gitlens
code --install-extension ms-vscode-remote.remote-ssh
code --install-extension ms-python.debugpy
code --install-extension ms-python.black-formatter
code --install-extension charliermarsh.ruff
```

Chức năng của từng extension:

| Extension | Vì sao cần |
|-----------|-----|
| Python | Hỗ trợ ngôn ngữ, phát hiện virtual env, chạy/debug |
| Pylance | Type checking nhanh, autocomplete, phân giải import |
| Jupyter | Chạy notebook ngay trong VS Code, variable explorer |
| GitLens | Xem ai đã thay đổi gì, inline git blame |
| Remote SSH | Mở một thư mục trên GPU box từ xa như thể nó ở máy cục bộ |
| Debugpy | Debug từng bước (step-through) cho Python |
| Black Formatter | Tự động format khi lưu, style nhất quán |
| Ruff | Linting nhanh, bắt các lỗi thường gặp |

File `code/.vscode/extensions.json` trong bài học này chứa danh sách khuyến nghị đầy đủ. Khi bạn mở thư mục project, VS Code sẽ nhắc bạn cài đặt chúng.

### Bước 3: Cấu hình Settings

Copy các setting từ `code/.vscode/settings.json` trong bài học này, hoặc áp dụng thủ công qua `Settings > Open Settings (JSON)`.

Các setting quan trọng cho công việc AI:

```jsonc
{
    "python.analysis.typeCheckingMode": "basic",
    "editor.formatOnSave": true,
    "editor.rulers": [88, 120],
    "notebook.output.scrolling": true,
    "files.autoSave": "afterDelay"
}
```

Vì sao những setting này quan trọng:

- **Type checking ở mức basic**: Bắt các lỗi sai kiểu tham số trước khi bạn chạy. Tiết kiệm thời gian debug cho các lỗi mismatch shape của tensor và tham số API sai.
- **Format on save**: Không bao giờ phải nghĩ về việc format nữa. Black lo hết.
- **Rulers ở 88 và 120**: Black wrap dòng ở 88 ký tự. Mốc 120 cho biết khi docstring và comment đang quá dài.
- **Notebook output scrolling**: Training loop in ra hàng nghìn dòng. Không có tính năng cuộn, panel output sẽ tràn ngập.
- **Auto-save**: Bạn sẽ quên lưu file. Training script của bạn sẽ chạy code cũ. Auto-save ngăn điều đó xảy ra.

### Bước 4: Tích hợp Terminal

Integrated terminal của VS Code là nơi bạn chạy training script, theo dõi GPU, và quản lý môi trường.

Thiết lập đúng cách:

```jsonc
{
    "terminal.integrated.defaultProfile.osx": "zsh",
    "terminal.integrated.defaultProfile.linux": "bash",
    "terminal.integrated.fontSize": 13,
    "terminal.integrated.scrollback": 10000
}
```

Các phím tắt hữu ích:

| Hành động | macOS | Linux/Windows |
|--------|-------|---------------|
| Bật/tắt terminal | `` Ctrl+` `` | `` Ctrl+` `` |
| Terminal mới | `Ctrl+Shift+`` ` | `Ctrl+Shift+`` ` |
| Chia đôi terminal | `Cmd+\` | `Ctrl+\` |

Chia terminal thành nhiều panel rất hữu ích: một để chạy script, một để theo dõi GPU với `nvidia-smi -l 1` hoặc `watch -n 1 nvidia-smi`.

### Bước 5: Remote Development (SSH vào GPU Box)

Đây là extension quan trọng nhất cho công việc AI. Bạn sẽ chạy training trên các máy từ xa (cloud VM, server lab, Lambda, Vast.ai). Remote SSH cho phép bạn mở filesystem từ xa, chỉnh sửa file, chạy terminal, và debug như thể mọi thứ đều ở cục bộ.

Thiết lập:

1. Cài đặt extension Remote SSH (đã làm ở Bước 2).
2. Nhấn `Ctrl+Shift+P` (hoặc `Cmd+Shift+P`), gõ "Remote-SSH: Connect to Host".
3. Nhập `user@your-gpu-box-ip`.
4. VS Code tự động cài đặt thành phần server của nó trên máy từ xa.

Để truy cập không cần mật khẩu, thiết lập SSH key:

```bash
ssh-keygen -t ed25519 -C "your-email@example.com"
ssh-copy-id user@your-gpu-box-ip
```

Thêm host vào `~/.ssh/config` để tiện dùng:

```
Host gpu-box
    HostName 203.0.113.50
    User ubuntu
    IdentityFile ~/.ssh/id_ed25519
    ForwardAgent yes
```

Bây giờ `Remote-SSH: Connect to Host > gpu-box` sẽ kết nối ngay lập tức.

## Các lựa chọn thay thế

### Cursor

[cursor.com](https://cursor.com) là một fork của VS Code với khả năng sinh code AI được tích hợp sẵn. Nó dùng chung hệ sinh thái extension và định dạng setting. Nếu bạn dùng Cursor, mọi thứ trong bài học này vẫn áp dụng được. Hãy import cùng file `settings.json` và `extensions.json`.

### Windsurf

[windsurf.com](https://windsurf.com) là một fork VS Code khác, thiên về AI. Tương tự: cùng extension, cùng định dạng setting, cùng hỗ trợ Remote SSH.

### Vim/Neovim

Nếu bạn đã dùng Vim hoặc Neovim và làm việc hiệu quả với nó, hãy tiếp tục dùng. Thiết lập tối thiểu cho công việc Python liên quan đến AI:

- **pyright** hoặc **pylsp** cho type checking (qua Mason hoặc cài thủ công)
- **nvim-lspconfig** để tích hợp language server
- **jupyter-vim** hoặc **molten-nvim** để thực thi giống notebook
- **telescope.nvim** để tìm kiếm file/symbol
- **none-ls.nvim** kết hợp black và ruff để format/lint

Nếu bạn chưa dùng Vim từ trước, đừng bắt đầu học nó bây giờ. Đường cong học tập của nó sẽ cạnh tranh với việc học AI engineering. Hãy dùng VS Code.

## Sử dụng

Với thiết lập này, workflow hàng ngày của bạn sẽ như sau:

1. Mở thư mục project trong VS Code (hoặc kết nối qua Remote SSH tới một GPU box).
2. Viết Python trong editor với autocomplete, type hint, và inline error.
3. Chạy Jupyter notebook trực tiếp bằng extension Jupyter.
4. Dùng integrated terminal cho training script, `uv pip install`, và theo dõi GPU.
5. Review các thay đổi với GitLens trước khi commit.

## Bài tập

1. Cài đặt VS Code và tất cả các extension liệt kê ở Bước 2
2. Copy `settings.json` từ bài học này vào cấu hình VS Code của bạn
3. Mở một file Python và kiểm tra rằng Pylance hiển thị type hint và Black tự format khi lưu
4. Nếu bạn có quyền truy cập vào một máy từ xa, hãy thiết lập Remote SSH và mở một thư mục trên đó

## Thuật ngữ chính

| Thuật ngữ | Người ta thường nói | Ý nghĩa thực sự |
|------|----------------|----------------------|
| LSP | "Bộ máy autocomplete" | Language Server Protocol: một chuẩn để editor lấy thông tin kiểu, completion, và diagnostic từ một server dành riêng cho ngôn ngữ |
| Pylance | "Plugin Python" | Language server Python của Microsoft, dùng Pyright để type checking và IntelliSense |
| Remote SSH | "Làm việc trên server" | Extension VS Code chạy một server nhẹ trên máy từ xa và stream giao diện về editor cục bộ của bạn |
| Format on save | "Auto-prettier" | Editor tự chạy một formatter (Black, Ruff) mỗi khi bạn lưu file, để style code luôn nhất quán |
