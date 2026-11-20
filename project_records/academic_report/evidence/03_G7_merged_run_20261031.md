# Kiểm bản GitHub sau merge — 2026-10-31

- Repo: https://github.com/hoan25/BaiqiL-GenAI-Bench; PR#1 itm-gate đã merge. Commit tải về: `f22ee4034626fb37be2dd97caee6da7934073a16`.
- Clone riêng `.cache/github-merged-20261031`, không pull/reset vào working tree chính có2file người dùng sửa. Source chạy web là code/ trong clone này, không phải code/ ở root.
- Dùng Python/dependencies có sẵn của workspace; frontend `npm ci --offline --no-audit --no-fund`:20packages. Không tuyên bố cài mới sạch toàn bộ Python.
- Pytest toàn bộ clone:156PASS,1SKIP CUDA,99,32s. Có1cảnh báo AnyIO và2cảnh báo decode log Unicode trong subprocess test trên Windows. Test bỏ PYTHONUTF8 khỏi env nên thử đặt env không giải quyết; sửa riêng test_score_external.py trong clone thêm `-X utf8` và `encoding=utf-8`. Kiểm lại4test với warning thread thành error:4PASS/25,77s. Source ứng dụng vẫn đúng merge; chỉ file test này có diff local, chưa push.
- Frontend build PASS/1,63s. Browser baseline PASS trước khi tải BLIP, evidence Merged-20261031-baseline.
- User cho phép tải BLIP qua câu trả lời trong phiên. Tải đúng revision bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c; cả7file khớp receipt PR. Trọng số895.139.697byte; JSON download/checksum tại BLIP_download_20261031.json. Không tải dataset hoặc CLIP mới.
- Khởi động GatedPredictor với MLP reviewed cũ + BLIP thật, CPU4threads. Health version `mlp-b8dba09efa0e-gate_sqrt-bed8ad38cb2d`. Backend wrapper18328/uvicorn18836; frontend2544; logs .cache/merged-web-20261031. URL http://127.0.0.1:5173.

## Browser thật

5ca chạy/chụp thành công, kiểm công thức `1+(mlp-1)*sqrt(itm)`, tiếng Việt bỏ gate và có cảnh báo. Bằng chứng/ảnh tại ../figures/Merged-20261031-BLIP/.

|Ca|MLP gốc|Điểm sau gate|Ghi chú|
|---|---:|---:|---|
|Táo đúng prompt|4,072926|4,068936|ITM0,997405|
|Ô tô, prompt xe đạp tiếng Anh|4,662652|1,255516|ITM0,004867; sửa được lỗi đã biết|
|Ô tô, prompt xe đạp tiếng Việt|4,085478|4,085478|gated=false, cảnh báo đúng|
|Ảnh2cam, prompt2cam|3,897068|3,896514|ITM0,999617|
|Ảnh2cam, prompt3cam|3,784884|3,784131|ITM0,999459; vẫn không phát hiện rõ sai số lượng|

HTTP elapsed của4request gated≈2,10–2,71s,1request tiếng Việt≈0,35s. Chỉ là5mẫu smoke, không p95/SLA benchmark.

## Giới hạn cần giữ

Runtime PASS; không nghiệm thu toàn bộ chất lượng từ5ca. Bảng metrics trên web vẫn là đối chứng MLP/Ridge/mean, không phải metric mới của điểm fused; PR chỉ thêm metadata gate. Bộ nhận diện ngôn ngữ heuristic không phải nhận diện mọi ngôn ngữ chính xác. V2 nhãn mô phỏng không được dùng như người chấm; chưa chạy full external20/v2 trong phiên này. Không train, không mở lại holdout, không xác nhận độc lập tính hợp lệ của lần holdout mới ghi trong PR.

Lần chạy này đã dùng checkpoint reviewed thật của máy gốc, khắc phục thiếu artifact serving được ghi trong PR. Bước tiếp theo nếu tiếp tục: đánh giá external20 với provenance rõ, cập nhật metrics UI cho gate và review lỗi đếm/trạng thái. Không tự nâng model card thành release DONE.
