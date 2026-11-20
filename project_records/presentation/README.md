# PromptAlign AI — Slide Overleaf

Upload ZIP thành project mới; chọn **main.tex**, compiler **XeLaTeX**, rồi Recompile. Không ghép main.tex này vào main.tex của báo cáo vì Beamer là tài liệu riêng.

- 16:9, 15 slide chính + 6 hỏi đáp + 1 demo dự phòng.
- `assets/`: logo, đồ thị vector, ảnh giao diện toàn trang; không phụ thuộc đường dẫn máy local.
- `sources/`: bảng số liệu, thư mục nguồn từ báo cáo để đối chiếu; không cần chạy code ML.
- `SPEAKER_NOTES.md`: lời dẫn, phân công và thời lượng gợi ý, kịch bản demo.
- `BUILD_CHECK.json`: kết quả biên dịch và kiểm PDF khi hoàn tất.

Các ảnh demo là kết quả ghi trước ngày 31/10/2026, không phải demo live. Chưa kiểm lại server hoặc rehearsal trong nhiệm vụ soạn slide. Luồng so sánh nhiều ảnh chỉ demo sau khi thử trước. Tên và MSSV, giảng viên, lớp lấy từ thông tin đã được người dùng xác nhận.

Màu, cỡ chữ và lề chỉnh ở đầu main.tex. Nội dung không có hiệu ứng overlay để PDF có đúng một trang cho mỗi slide. Nguồn đầy đủ ở references.bib; các số liệu phải được giữ đúng split và mô hình khi sửa.
