# KahnemanGuard System 1 Training on Google Colab NVIDIA A100

Thư mục này chứa mã nguồn và notebook huấn luyện mô hình **System 1 (ModernBERT-large 395M)** trên **GPU NVIDIA A100** phục vụ đề tài Khóa luận tốt nghiệp.

---

## 1. Cấu trúc thư mục

```
colab_A100/
├── README.md                           # Hướng dẫn chi tiết thiết lập và thực thi
├── train_a100.py                       # Module huấn luyện tối ưu cho kiến trúc Ampere (A100)
└── kahneman-guard-colab-a100.ipynb     # Notebook Jupyter hoàn chỉnh chạy trực tiếp trên Colab
```

---

## 2. Các tối ưu hóa cốt lõi dành riêng cho A100

1. **Native Bfloat16 (`torch.bfloat16`)**:
   - Khắc phục triệt để hiện tượng tràn số (Gradient Underflow / Overflow) khi cộng nhiễu Gaussian và tính Brier score trong thuật toán RLCD.
   - Không cần dùng GradScaler phức tạp như trên FP16 của Tesla T4.
2. **FlashAttention-2**:
   - ModernBERT-large được thiết kế nguyên bản để chạy với FlashAttention-2. Trên A100, tốc độ Attention tăng 2.5x – 3x và tiết kiệm một nửa bộ nhớ đệm attention.
3. **Kích thước Micro-Batch lớn**:
   - VRAM 40GB/80GB cho phép thiết lập `batch_size = 32` hoặc `64` (thay vì 8 trên T4).
   - Tốc độ huấn luyện 3 epochs chỉ mất khoảng **15 – 25 phút** (nhanh gấp 3x – 4x so với 2x T4).
4. **Hỗ trợ 2 chế độ huấn luyện song song**:
   - `--mode ce`: Huấn luyện **System 1 Baseline (Cross-Entropy)** để làm mốc đối chứng.
   - `--mode rlcd`: Huấn luyện **System 1 Calibrated (RLCD)** với hàm thưởng Brier reward.

---

## 3. Hướng dẫn sử dụng trên Google Colab

### Bước 1: Mở Notebook trên Colab
* Tải file `kahneman-guard-colab-a100.ipynb` lên Google Drive hoặc mở trực tiếp trên Colab.
* Vào **Runtime** -> **Change runtime type** -> Chọn Hardware accelerator: **GPU**, GPU type: **A100**.

### Bước 2: Chạy các ô lệnh theo trình tự
1. **Kiểm tra GPU**: Xác nhận GPU A100 và Bfloat16 support.
2. **Cài đặt thư viện**: `transformers`, `datasets`, `flash-attn`.
3. **Kết nối Google Drive**: Để tự động lưu checkpoints và báo cáo vào `/content/drive/MyDrive/KahnemanGuard/`.
4. **Nạp & Tokenize dữ liệu**: Xử lý dữ liệu Prompt-Only alignment từ ToxicChat và BeaverTails.
5. **Huấn luyện**:
   - Chạy ô 6A: Huấn luyện Baseline Cross-Entropy (`model_ce_baseline`).
   - Chạy ô 6B: Huấn luyện RLCD (`model_rlcd_calibrated`).
6. **Đánh giá ECE & Xuất ONNX**: Đo lường sai số hiệu chuẩn kỳ vọng ECE, vẽ Reliability Diagram và xuất sang ONNX Dynamic INT8.
