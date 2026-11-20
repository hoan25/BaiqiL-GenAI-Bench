# Báo cáo PromptAlign AI — LaTeX tiếng Việt

Bản thảo sáu chương, tóm tắt, bảng phân công dự kiến, thuật ngữ, tài liệu tham khảo và phụ lục. Soạn theo writing_guidelines.md; chưa phải bản đã được giảng viên/nhóm nghiệm thu.

## Mở trên Overleaf

1. Chọn **New Project → Upload Project**, tải **PromptAlign_Overleaf.zip** trong project_records/.
2. Chọn file chính **main.tex** và compiler **XeLaTeX**. Tài liệu dùng Unicode/fontspec theo [hướng dẫn XeLaTeX của Overleaf](https://www.overleaf.com/learn/latex/XeLaTeX).
3. Nhấn **Recompile**. Nếu trích dẫn chưa hiện, chọn Recompile from scratch.
4. Logo và bìa đã ghép từ **pka_logo.png**, **00_cover.tex** người dùng cung cấp. **metadata.tex** đã điền ba họ tên/MSSV, giảng viên Phạm Tiến Lâm, học phần Học máy nâng cao và lớp Học máy nâng cao-1-1-26(N01) theo xác nhận của người dùng.
5. Kiểm PDF: mục lục, số trang, dấu tiếng Việt, hình/bảng và trích dẫn; tải PDF sau khi hoàn tất.

Không cần upload code huấn luyện, checkpoint hoặc dataset để biên dịch. ZIP tự chứa phần LaTeX và hình.

## Cấu trúc

- main.tex: report 12pt, Times New Roman (fallback TeX Gyre Termes), lề và giãn dòng.
- metadata.tex: thông tin bìa cần điền.
- phenikaa_template_cover.tex, logo.png: mẫu bìa đã điều chỉnh và logo người dùng cung cấp. Bìa dùng TikZ calc, đường dẫn logo tương đối và khôi phục lề sau trang bìa.
- chapters/: sáu chương và phụ lục.
- frontmatter/: tóm tắt, phân công, thuật ngữ và cầu nối đến mẫu bìa.
- references.bib: 13 tài liệu tham khảo đã đối chiếu nguồn chính.
- figures/: biểu đồ PDF vector, screenshot thật và JSON phản hồi API; ảnh có hậu tố _full giữ toàn trang.
- tables/: bảng LaTeX dựng từ artifact.
- evidence/: bản sao kết quả và manifest checksum.
- VALIDATION.json: kiểm tra tĩnh, không thay thế biên dịch.

## Đã làm và giới hạn

Đã chụp ba ca bằng head MLP gốc + BLIP-ITM: táo, ô tô với prompt xe đạp, lỗi hai/ba quả cam. Hình in dùng ảnh toàn trang từ browser, giữ prompt, ảnh, điểm và phiên bản mô hình. Ảnh có metadata 300 DPI và số pixel đủ cho khổ in; biểu đồ/sơ đồ là vector.

Bảng validation/test/seed dựng từ JSON đã lưu. Không train lại, không đánh giá lại holdout và không dùng nhãn v2 mô phỏng làm nhãn người.

**Biên dịch PDF local: PASS (01/11/2026).** Tectonic 0.17.0/XeTeX tạo PDF 39 trang, đủ sáu chương, tài liệu tham khảo và phụ lục. Không có lỗi LaTeX, tham chiếu/trích dẫn thiếu hoặc overfull box. Hai underfull box ở phụ lục đã được xem bố cục. Đã xem các trang bảng kết quả, ba ảnh toàn trang và phụ lục. Overleaf trực tiếp: NOT RUN; chọn XeLaTeX khi upload. BUILD_CHECK.json ghi chi tiết kiểm tra.

Kế hoạch tái cấu trúc nằm ở project_records/REPORT_REVISION_PLAN.md trong repository. Gói hiện tại đã sửa lỗi kỹ thuật và ảnh; vòng biên tập toàn diện theo kế hoạch chưa hoàn tất.

Thông tin bìa và phân công cần người dùng xác nhận. Lịch sử dùng lại test/external20, khác biệt head gốc/PR/web và giới hạn mô hình được công khai trong nội dung.

## Tái tạo từ repository

Từ gốc dự án chạy Python của workspace với code/scripts/build_report_assets.py rồi code/scripts/validate_report.py. Script dựng biểu đồ dùng matplotlib riêng trong .cache/report-tools/python; không thay môi trường ML.

Script code/scripts/capture_report.mjs cần web local, Playwright và browser cache. Không cần chạy lại khi chỉ sửa văn bản.
