# Terminal & Shell

> Terminal là nơi các AI engineer sống. Hãy làm quen với nó.

**Loại:** Học
**Ngôn ngữ:** --
**Yêu cầu trước:** Phase 0, Lesson 01
**Thời gian:** ~35 phút

## Mục tiêu học tập

- Sử dụng piping, redirect, và `grep` để lọc và xử lý training log từ command line
- Tạo các tmux session bền vững với nhiều pane để training và giám sát GPU đồng thời
- Giám sát tài nguyên hệ thống và GPU với `htop`, `nvtop`, và `nvidia-smi`
- Truyền file giữa máy local và máy remote bằng SSH, `scp`, và `rsync`

## Vấn đề

Bạn sẽ dành nhiều thời gian trong terminal hơn bất kỳ editor nào. Training run, giám sát GPU, tail log, remote SSH session, quản lý môi trường. Mọi AI workflow đều đụng đến shell. Nếu bạn chậm ở đây, bạn sẽ chậm ở mọi nơi khác.

Bài học này bao gồm các kỹ năng terminal quan trọng cho công việc AI. Không đi sâu vào lịch sử Unix. Không đi sâu vào viết Bash script. Chỉ những gì bạn cần.

## Khái niệm

```mermaid
graph TD
    subgraph tmux["tmux session: training"]
        subgraph top["Top row"]
            P1["Pane 1: Training run<br/>python train.py<br/>Epoch 12/100 ..."]
            P2["Pane 2: GPU monitor<br/>watch -n1 nvidia-smi<br/>GPU: 78% | Mem: 14/24G"]
        end
        P3["Pane 3: Logs + experiments<br/>tail -f logs/train.log | grep loss"]
    end
```

Ba thứ chạy cùng lúc. Một terminal. Bạn có thể detach, về nhà, SSH lại vào, và reattach. Training vẫn tiếp tục chạy.

## Xây dựng

### Bước 1: Biết shell của bạn

Kiểm tra shell bạn đang chạy:

```bash
echo $SHELL
```

Hầu hết hệ thống dùng `bash` hoặc `zsh`. Cả hai đều hoạt động tốt. Các lệnh trong khóa học này hoạt động ở cả hai.

Những điều cần biết:

```bash
# Di chuyển
cd ~/projects/ai-engineering-from-scratch
pwd
ls -la

# Tìm kiếm lịch sử (shortcut hữu ích nhất bạn sẽ học)
# Ctrl+R rồi gõ một phần của lệnh trước đó
# Nhấn Ctrl+R lần nữa để lướt qua các kết quả khớp

# Xóa terminal
clear   # hoặc Ctrl+L

# Hủy một lệnh đang chạy
# Ctrl+C

# Tạm dừng một lệnh đang chạy (tiếp tục lại bằng fg)
# Ctrl+Z
```

### Bước 2: Piping và redirect

Piping kết nối các lệnh với nhau. Đây là cách bạn xử lý log, lọc output, và nối chuỗi các tool. Bạn sẽ dùng cái này liên tục.

```bash
# Đếm số lần "loss" xuất hiện trong một log
cat train.log | grep "loss" | wc -l

# Trích xuất chỉ các giá trị loss từ training output
grep "loss:" train.log | awk '{print $NF}' > losses.txt

# Theo dõi một log file cập nhật theo thời gian thực, lọc lỗi
tail -f train.log | grep --line-buffered "ERROR"

# Sắp xếp các experiment theo accuracy cuối cùng
grep "final_accuracy" results/*.log | sort -t= -k2 -n -r

# Redirect stdout và stderr sang các file riêng biệt
python train.py > output.log 2> errors.log

# Redirect cả hai vào cùng một file
python train.py > train_full.log 2>&1
```

Ba loại redirect bạn cần:

| Ký hiệu | Chức năng |
|--------|-------------|
| `>` | Ghi stdout vào file (ghi đè) |
| `>>` | Nối thêm stdout vào file |
| `2>` | Ghi stderr vào file |
| `2>&1` | Gửi stderr đến cùng nơi với stdout |
| `\|` | Gửi stdout của một lệnh làm stdin cho lệnh tiếp theo |

### Bước 3: Background process

Training run mất hàng giờ. Bạn không muốn giữ terminal mở suốt thời gian đó.

```bash
# Chạy nền (output vẫn ra terminal)
python train.py &

# Chạy nền, miễn nhiễm với hangup (đóng terminal sẽ không giết nó)
nohup python train.py > train.log 2>&1 &

# Kiểm tra cái gì đang chạy nền
jobs
ps aux | grep train.py

# Đưa một background job lên foreground
fg %1

# Kill một background process
kill %1
# hoặc tìm PID của nó rồi kill
kill $(pgrep -f "train.py")
```

Sự khác biệt giữa `&`, `nohup`, và `screen`/`tmux`:

| Phương pháp | Sống sót khi đóng terminal? | Có thể reattach? |
|--------|-------------------------|---------------|
| `command &` | Không | Không |
| `nohup command &` | Có | Không (phải kiểm tra log file) |
| `screen` / `tmux` | Có | Có |

Với bất cứ việc gì kéo dài hơn vài phút, hãy dùng tmux.

### Bước 4: tmux

tmux cho phép bạn tạo các terminal session bền vững với nhiều pane. Đây là tool hữu ích nhất để quản lý các training run.

```bash
# Cài đặt
# macOS
brew install tmux
# Ubuntu
sudo apt install tmux

# Bắt đầu một session có tên
tmux new -s training

# Chia ngang
# Ctrl+B rồi "

# Chia dọc
# Ctrl+B rồi %

# Di chuyển giữa các pane
# Ctrl+B rồi phím mũi tên

# Detach (session vẫn tiếp tục chạy)
# Ctrl+B rồi d

# Reattach
tmux attach -t training

# Liệt kê session
tmux ls

# Kill một session
tmux kill-session -t training
```

Một session workflow AI điển hình:

```bash
tmux new -s train

# Pane 1: bắt đầu training
python train.py --epochs 100 --lr 1e-4

# Ctrl+B, " để chia, rồi chạy GPU monitor
watch -n1 nvidia-smi

# Ctrl+B, % để chia dọc, tail logs
tail -f logs/experiment.log

# Bây giờ detach với Ctrl+B, d
# SSH ra ngoài, đi uống cà phê, rồi quay lại
# tmux attach -t train
```

### Bước 5: Giám sát với htop và nvtop

```bash
# Các tiến trình hệ thống (tốt hơn top)
htop

# Các tiến trình GPU (nếu bạn có GPU NVIDIA)
# Cài đặt: sudo apt install nvtop (Ubuntu) hoặc brew install nvtop (macOS)
nvtop

# Kiểm tra GPU nhanh không cần nvtop
nvidia-smi

# Theo dõi mức sử dụng GPU cập nhật mỗi giây
watch -n1 nvidia-smi

# Xem tiến trình nào đang dùng GPU
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
```

Các phím tắt của `htop` bạn sẽ dùng:
- `F6` hoặc `>` để sắp xếp theo cột (sắp xếp theo memory để tìm memory leak)
- `F5` để chuyển sang chế độ xem tree (xem các process con)
- `F9` để kill một process
- `/` để tìm tên process

### Bước 6: SSH cho các máy GPU remote

Khi bạn thuê một GPU cloud (Lambda, RunPod, Vast.ai), bạn kết nối qua SSH.

```bash
# Kết nối cơ bản
ssh user@gpu-box-ip

# Với một key cụ thể
ssh -i ~/.ssh/my_gpu_key user@gpu-box-ip

# Copy file lên remote
scp model.pt user@gpu-box-ip:~/models/

# Copy file từ remote
scp user@gpu-box-ip:~/results/metrics.json ./

# Đồng bộ cả một thư mục (nhanh hơn cho nhiều file)
rsync -avz ./data/ user@gpu-box-ip:~/data/

# Port forward (truy cập Jupyter/TensorBoard remote ngay trên máy local)
ssh -L 8888:localhost:8888 user@gpu-box-ip
# Bây giờ mở localhost:8888 trên trình duyệt của bạn

# Cấu hình SSH cho tiện lợi
# Thêm vào ~/.ssh/config:
# Host gpu
#     HostName 192.168.1.100
#     User ubuntu
#     IdentityFile ~/.ssh/gpu_key
#
# Sau đó chỉ cần:
# ssh gpu
```

### Bước 7: Các alias hữu ích cho công việc AI

Thêm những dòng này vào `~/.bashrc` hoặc `~/.zshrc` của bạn:

```bash
source phases/00-setup-and-tooling/10-terminal-and-shell/code/shell_aliases.sh
```

Hoặc copy những cái bạn muốn. Các alias chính:

```bash
# Trạng thái GPU nhìn nhanh
alias gpu='nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader'

# Kill tất cả các tiến trình training Python
alias killtraining='pkill -f "python.*train"'

# Kích hoạt nhanh virtual environment
alias ae='source .venv/bin/activate'

# Theo dõi training loss
alias watchloss='tail -f logs/*.log | grep --line-buffered "loss"'
```

Xem `code/shell_aliases.sh` để có bộ đầy đủ.

### Bước 8: Các pattern terminal AI phổ biến

Những cái này xuất hiện lặp đi lặp lại trong thực tế:

```bash
# Chạy training, log mọi thứ, thông báo khi xong
python train.py 2>&1 | tee train.log; echo "DONE" | mail -s "Training complete" you@email.com

# So sánh hai log experiment cạnh nhau
diff <(grep "accuracy" exp1.log) <(grep "accuracy" exp2.log)

# Tìm các file model lớn nhất (dọn dẹp dung lượng ổ đĩa)
find . -name "*.pt" -o -name "*.safetensors" | xargs du -h | sort -rh | head -20

# Tải một model từ Hugging Face
wget https://huggingface.co/model/resolve/main/model.safetensors

# Giải nén một dataset
tar xzf dataset.tar.gz -C ./data/

# Đếm số dòng trong tất cả file Python (xem project của bạn lớn cỡ nào)
find . -name "*.py" | xargs wc -l | tail -1

# Kiểm tra dung lượng ổ đĩa (dữ liệu training lấp đầy ổ đĩa rất nhanh)
df -h
du -sh ./data/*

# Kiểm tra biến môi trường trước khi training
env | grep -i cuda
env | grep -i torch
```

## Sử dụng

Đây là lúc mỗi tool phát huy tác dụng trong khóa học này:

| Tool | Khi nào bạn dùng nó |
|------|----------------|
| tmux | Mọi training run (Phase 3+) |
| `tail -f` + `grep` | Giám sát training log |
| `nohup` / `&` | Các tác vụ nền nhanh |
| `htop` / `nvtop` | Debug training chậm, lỗi OOM |
| SSH + `rsync` | Làm việc trên các GPU cloud |
| Piping + redirect | Xử lý kết quả experiment |
| Alias | Tiết kiệm thời gian cho các lệnh lặp lại |

## Bài tập

1. Cài tmux, tạo một session với ba pane, và chạy `htop` ở một pane, `watch -n1 date` ở pane khác, và một Python script ở pane thứ ba. Detach rồi reattach.
2. Thêm các alias từ `code/shell_aliases.sh` vào cấu hình shell của bạn và reload bằng `source ~/.zshrc` (hoặc `~/.bashrc`).
3. Tạo một training log giả bằng `for i in $(seq 1 100); do echo "epoch $i loss: $(echo "scale=4; 1/$i" | bc)"; sleep 0.1; done > fake_train.log` rồi dùng `grep`, `tail`, và `awk` để trích xuất chỉ các giá trị loss.
4. Thiết lập một mục SSH config cho một server bạn có quyền truy cập (hoặc dùng `localhost` để luyện tập cú pháp).

## Thuật ngữ chính

| Thuật ngữ | Người ta hay gọi | Nó thực sự có nghĩa là gì |
|------|----------------|----------------------|
| Shell | "Cái terminal" | Chương trình thông dịch các lệnh của bạn (bash, zsh, fish) |
| tmux | "Terminal multiplexer" | Chương trình cho phép bạn chạy nhiều terminal session bên trong một cửa sổ, và detach/reattach |
| Pipe | "Cái vạch ngang đó" | Toán tử `\|` gửi output của lệnh này làm input cho lệnh khác |
| PID | "Process ID" | Một con số duy nhất được gán cho mỗi tiến trình đang chạy, dùng để giám sát hoặc kill nó |
| nohup | "No hangup" | Chạy một lệnh miễn nhiễm với tín hiệu hangup, để đóng terminal không giết nó |
| SSH | "Kết nối đến server" | Secure Shell, một giao thức mã hóa để chạy lệnh trên máy remote |
