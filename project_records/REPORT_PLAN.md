# Kế hoạch báo cáo học thuật — PromptAlign AI

> Điều chỉnh theo bài mẫu và phản hồi mới: xem REPORT_REVISION_PLAN.md. Cấu trúc mục tiêu tách tổng quan tài liệu và cơ sở lý thuyết; ngay sau lý thuyết là các giai đoạn thực hiện, vấn đề, giải pháp và kết quả. Không dùng ảnh cắt vùng trong bản sửa.

Cập nhật **31/10/2026**, dành cho bài tập lớn cuối kỳ của sinh viên năm 4. Đây là kế hoạch viết báo cáo, không phải biên bản nghiệm thu. Bản này thay thế kế hoạch viết cũ trong `result/PLAN_BAO_CAO.md`; không thay đổi kế hoạch phát triển `PROJECT_PLAN.md`.

Ưu tiên mẫu của giảng viên khi có. Tên môn học, giảng viên, mã sinh viên, hạn nộp và yêu cầu trình bày cần điền trước khi xuất bản cuối. Dung lượng đề xuất bên dưới không phải quy định của môn học.

## 1. Định hướng đề tài

**Tên đề xuất: Đánh giá mức độ phù hợp giữa ảnh và mô tả văn bản bằng đặc trưng CLIP, mô hình hồi quy và BLIP-ITM.**

Trọng tâm là bài toán học máy: xây dựng dữ liệu, thiết kế phương pháp, đánh giá định lượng, phân tích lỗi và triển khai ứng dụng minh họa. Website là sản phẩm ứng dụng của phương pháp.

Nếu tên đăng ký có “Ranking Learning”, cần giải thích rõ: phiên bản đã thực nghiệm xếp hạng bằng điểm dự đoán, chưa huấn luyện bằng pairwise ranking loss. CLIP và BLIP dùng trọng số pretrained, không được nhóm huấn luyện từ đầu hoặc fine-tune.

Đóng góp phù hợp với phạm vi bài tập lớn:

1. Quy trình QA, chia tập theo nhóm prompt, trích đặc trưng và lưu bằng chứng tái lập.
2. So sánh Mean/cosine/Ridge/MLP trên đặc trưng CLIP đóng băng.
3. Khảo sát độ nhạy với prompt và phương án kết hợp BLIP-ITM, bao gồm kết quả không cải thiện.
4. Tích hợp FastAPI–React, kiểm thử chức năng và đánh giá giới hạn khi sử dụng thực tế.

Không tuyên bố đề xuất mô hình nền tảng mới, đạt SOTA hoặc thay thế hoàn toàn người chấm.

## 2. Câu hỏi nghiên cứu

| Mã | Câu hỏi | Bằng chứng cần trình bày |
|---|---|---|
| RQ1 | Hồi quy trên đặc trưng CLIP cải thiện dự đoán điểm của con người so với các baseline như thế nào? | Mean, cosine, Ridge, MLP trên cùng split; metric thích hợp |
| RQ2 | Mô hình phản ứng ra sao khi prompt thay đổi đối tượng, số lượng hoặc trạng thái? | External20, các cặp prompt v2 và phân tích lỗi |
| RQ3 | BLIP-ITM cải thiện khía cạnh nào, đánh đổi và hạn chế gì? | MLP/gate trong cùng đợt đánh giá, độ trễ và ca thất bại |

Không viết quyết định xuất hiện sau khi xem kết quả như thể đó là giả thuyết đã đăng ký trước.

## 3. Bố cục dự kiến

Khoảng **30–40 trang nội dung**, chưa gồm bìa, mục lục, tài liệu tham khảo và phụ lục; điều chỉnh theo mẫu môn học.

| Phần | Trang dự kiến | Trọng tâm |
|---|---:|---|
| Tóm tắt | 1 | Khoảng 200–300 từ: bài toán, dữ liệu, phương pháp, kết quả và giới hạn |
| Chương 1. Giới thiệu | 3–4 | Động cơ, mục tiêu, câu hỏi nghiên cứu, phạm vi và đóng góp |
| Chương 2. Cơ sở lý thuyết và công trình liên quan | 5–6 | CLIP, hồi quy, BLIP-ITM và thước đo |
| Chương 3. Dữ liệu và phương pháp nghiên cứu | 7–8 | QA, split, kiến trúc, huấn luyện và protocol đánh giá |
| Chương 4. Thiết kế và triển khai hệ thống | 4–5 | Kiến trúc, chức năng, triển khai và kiểm thử |
| Chương 5. Kết quả thực nghiệm và thảo luận | 8–11 | So sánh, độ ổn định, phân tích lỗi và giới hạn |
| Chương 6. Kết luận và hướng phát triển | 2–3 | Trả lời câu hỏi nghiên cứu, đóng góp và hướng tiếp tục |

### Chương 1 — Giới thiệu

- Động cơ: kiểm tra ảnh sinh bởi AI có đáp ứng mô tả hay không; phân biệt độ phù hợp ngữ nghĩa với thẩm mỹ.
- Đầu vào: ảnh và prompt. Đầu ra: điểm tổng thể 1–5 và thứ hạng các ảnh cho cùng prompt.
- Tình huống ứng dụng: hỗ trợ sàng lọc nhiều ảnh, phát hiện sai lệch rõ ràng, cung cấp tín hiệu tham khảo cho người đánh giá.
- Nêu RQ1–RQ3, phạm vi thực nghiệm chính bằng tiếng Anh, đóng góp và bố cục báo cáo.
- Tránh kể lịch sử sửa lỗi theo ngày hoặc khẳng định hệ thống chấm chính xác từng tiêu chí.

### Chương 2 — Cơ sở lý thuyết và công trình liên quan

- Biểu diễn đa phương thức; CLIP, tiền huấn luyện tương phản và cosine similarity.
- Học chuyển giao với backbone đóng băng; chuẩn hóa đặc trưng, Ridge, MLP và early stopping.
- BLIP và image–text matching; phân biệt điểm matching với xác suất đúng đã được hiệu chỉnh.
- Định nghĩa và công thức MAE, RMSE, Spearman, pairwise accuracy; ý nghĩa và hạn chế từng metric.
- GenAI-Bench và các hướng đánh giá ảnh–văn bản liên quan; bảng so sánh phương pháp và lý do chọn hướng triển khai.
- VQAScore có thể thuộc tổng quan/hướng phát triển, không trình bày như thực nghiệm đã hoàn tất của nhóm.

Tra bài báo và trang dự án gốc trước khi trích dẫn; không tự điền tác giả, năm, DOI hoặc số liệu từ trí nhớ.

### Chương 3 — Dữ liệu và phương pháp nghiên cứu

**3.1. Dữ liệu và kiểm soát chất lượng**

- Nêu nguồn/revision GenAI-Bench, đơn vị mẫu và cách tổng hợp nhãn. Phân biệt người chấm của dataset gốc với thành viên nhóm.
- 9.600 cặp danh nghĩa, giữ 9.598 cặp sau QA. Loại shard 1, row 97/DALLE_3 và row 118/DeepFloyd_I_XL_v1; không điền/sửa nhãn.
- Chia theo nhóm prompt: train/validation/test = 1.120/240/240 nhóm, tương ứng 6.718/1.440/1.440 cặp.
- Giải trình giữ “puppy's head”/“puppy's paw” vì khác nghĩa; giữ cặp bàn làm việc khác dấu phẩy cùng train, không thay split sau khi xem kết quả.
- External20 có bảng chấm mang tên Hoan/Huy/An: mô tả nguồn nhãn theo hồ sơ, không khẳng định độc lập nếu chưa xác minh.
- Bộ v2 có nhãn AI/mô phỏng đã được người dùng xác nhận; dùng kiểm tra hành vi theo prompt, không làm ground truth của con người.

**3.2. Phát biểu bài toán và mô hình**

Ký hiệu mẫu `(I, p, y)` là ảnh, prompt và điểm mục tiêu. Chuyển các biểu thức sau thành Equation/LaTeX trong bản báo cáo:

- `v = CLIP_image(I)`, `t = CLIP_text(p)`, mỗi vector 512 chiều; `x = concat(v,t)` có 1.024 chiều.
- Scaler chỉ fit trên train. Mean baseline dùng trung bình nhãn train.
- Cosine đánh giá thứ hạng; không tự quy đổi sang 1–5 để tính MAE/RMSE.
- Ridge tối thiểu hóa sai số bình phương có phạt L2; mô tả intercept/clipping theo implementation.
- MLP: `1024 → 64 (ReLU) → 1`; đầu ra `1 + 4 × sigmoid(z)`. Huấn luyện MSE, Adam, learning rate 0,001, tối đa 100 epoch, patience 15; đối chiếu artifact trước khi chốt bảng tham số.
- Gate: `score = 1 + (score_MLP − 1) × sqrt(p_ITM)`. BLIP giữ trọng số pretrained; đây là quy tắc kết hợp điểm.
- Nêu hành vi bỏ gate với tiếng Việt theo bộ kiểm tra ngôn ngữ hiện có; không suy ra đã kiểm chứng đa ngôn ngữ.

**3.3. Huấn luyện và lựa chọn mô hình**

- Pipeline gốc: GPU T4 trên Kaggle trích embeddings; CPU trong Kaggle huấn luyện head Ridge/MLP. Không fine-tune CLIP.
- Seed 42 cho kết quả chính; 43/44 để khảo sát độ ổn định. Mean ± population std không phải khoảng tin cậy.
- Tách phiên bản code hỗ trợ CUDA bổ sung sau này khỏi cấu hình đã tạo ra kết quả gốc. Đổi CPU sang GPU không tự làm tăng chất lượng dự đoán.
- Đợt tái huấn luyện trong PR BLIP có checkpoint/môi trường riêng; không gán tất cả kết quả cho cùng một head.
- Interaction/hybrid, nhãn âm tổng hợp và ensemble là mở rộng thăm dò; nhãn âm tổng hợp là giả định giám sát yếu, không phải nhãn người chấm.

**3.4. Thiết kế đánh giá và chống sai lệch**

- Ghi tập dữ liệu, số mẫu, nguồn nhãn, mục đích, checkpoint và thời điểm cho từng phép đánh giá.
- Pairwise accuracy: so sánh trong cùng nhóm prompt; ghi ngưỡng chênh nhãn 0,5, quy tắc hòa và số cặp hợp lệ/bị loại theo code.
- Công khai test gốc đã mở ngày 27/10 và được dùng lại khi đánh giá phương án sau đó. Lần đánh giá gate không phải kiểm chứng trên tập test hoàn toàn chưa từng được quan sát trong toàn dự án.
- External20 đã tham gia định hướng cải tiến sau lần đánh giá đầu; kết quả về sau trên tập này mang tính thăm dò.

### Chương 4 — Thiết kế và triển khai hệ thống

- Sơ đồ React → FastAPI → tiền xử lý → CLIP/head/BLIP → điểm và thứ hạng.
- Luồng VS Code → GitHub → Kaggle → checkpoint → web local; notebook gọi code thay vì chứa toàn bộ logic.
- Chức năng: tải ảnh, chấm/so sánh nhiều ảnh, hội thoại theo luật, thông tin mô hình. Không gọi bộ định tuyến hội thoại là LLM sinh giải thích.
- Quản lý revision/checksum, giới hạn upload, xử lý lỗi và session RAM.
- Kiểm thử unit/integration/E2E, phân biệt chạy được hệ thống với chất lượng dự đoán.
- Ghi phiên bản web ở ảnh minh họa. Metrics dashboard hiện vẫn là baseline, không gán cho điểm kết hợp BLIP.

### Chương 5 — Kết quả thực nghiệm và thảo luận

Trình bày theo câu hỏi nghiên cứu:

1. Bảng Mean/cosine/Ridge/MLP trên validation và test gốc; ghi checkpoint, số mẫu và metric N/A đúng nghĩa.
2. Độ ổn định ba seed; đường học từ log thật nếu có. Không vẽ lại lịch sử huấn luyện từ metric cuối.
3. External20 ban đầu: kết quả chuyển miền và lỗi điểm cao dù sai đối tượng.
4. Các mở rộng: đặc trưng, nhãn âm tổng hợp, ensemble; giữ kết quả âm, không chỉ chọn cấu hình đẹp.
5. BLIP-ITM: so sánh MLP/gate cùng đợt chạy; phân biệt head tái huấn luyện trong PR với head gốc đang phục vụ web.
6. Kiểm tra v2: số cặp đúng thứ tự, độ giảm điểm, lỗi số lượng/trạng thái; không dùng nhãn mô phỏng để tuyên bố phù hợp người chấm.
7. Hiệu năng và kiểm thử: máy, cấu hình, batch, số lần đo. Không coi latency từ hai máy khác nhau là so sánh công bằng.
8. Thảo luận: trả lời RQ1–RQ3; giới hạn do tập ngoài nhỏ, nhãn lệch điểm cao, dùng lại test, tính độc lập nhãn, lỗi đếm/vị trí, ngôn ngữ và hiệu chỉnh điểm.

Mốc số liệu tham chiếu để định hướng, cần truy lại artifact khi dựng bảng cuối:

| Phép đánh giá | Kết quả | Cách diễn giải |
|---|---|---|
| MLP gốc, validation | MAE ≈ 0,7738; Spearman ≈ 0,4806 | Chỉ thuộc checkpoint gốc |
| MLP gốc, test 27/10 | MAE ≈ 0,7919; Spearman ≈ 0,4371 | Kèm lịch sử sử dụng test |
| MLP gốc, external20 ban đầu | MAE ≈ 1,4565; Spearman ≈ −0,3075 | Hạn chế chuyển miền cần công khai |
| PR, MLP → gate trên cùng test | MAE 0,791966 → 0,790387; Spearman 0,436959 → 0,471556 | MAE cải thiện rất nhỏ; RMSE tăng 0,966937 → 0,977287; chưa có kiểm định ý nghĩa thống kê |
| Web: ô tô với prompt xe đạp | 4,6627 → 1,2555 | Một ca sửa được lỗi, không đại diện toàn bộ dữ liệu |
| Web: ảnh hai quả cam | Prompt hai quả ≈ 3,8965; ba quả ≈ 3,7841 | Gate còn phạt lỗi đếm rất ít |

### Chương 6 — Kết luận và hướng phát triển

- Trả lời từng RQ bằng kết quả và giới hạn tương ứng.
- Tóm tắt đóng góp thực tế và mức hoàn thiện ứng dụng; chưa đủ bằng chứng để thay người chấm hoặc chấm độc lập từng tiêu chí.
- Ưu tiên tương lai: bộ đánh giá mới có nhãn độc lập, hiệu chỉnh điểm, đánh giá theo loại lỗi; sau đó cân nhắc ranking loss, fine-tuning/VQA.
- Không biến công việc chưa chạy thành kết quả hoàn thành.

## 4. Bảng, hình và phụ lục cần chuẩn bị

| Sản phẩm | Nội dung/điều kiện |
|---|---|
| Bảng công trình liên quan | Phương pháp, dữ liệu, đầu ra, điểm mạnh/yếu; nguồn đã xác minh |
| Bảng dữ liệu | Split, nguồn nhãn, QA; không trộn nhãn AI và nhãn người |
| Bảng cấu hình | Backbone/head, phần frozen/trained, CPU/GPU, seed và checkpoint |
| Bảng thực nghiệm chính | Validation/test gốc, ba seed; không trộn protocol |
| Bảng mở rộng | Đặc trưng/ensemble/gate; ghi rõ dữ liệu đã dùng phát triển |
| Bảng lỗi và hiệu năng | Nhóm lỗi, số cặp đúng thứ tự, latency theo từng môi trường |
| Hình pipeline | Đánh dấu khối đóng băng và khối được học |
| Hình kiến trúc/UI | Sơ đồ hệ thống và screenshot thật có phiên bản |
| Hình đường học | Chỉ dựng từ log epoch thật; không dùng chung trục MSE và MAE như cùng đại lượng |
| Hình phân tích lỗi | Có prompt, ảnh, điểm; cả ca thành công và thất bại |
| Phụ lục | Lệnh tái lập, cấu hình, checksum, rubric, kiểm thử, phân công và kịch bản demo |

Mỗi bảng/hình phải có chú thích, được nhắc và phân tích trong nội dung. Ghi nguồn cho hình lấy từ tài liệu khác.

## 5. Bản đồ bằng chứng

Đường dẫn tính từ gốc workspace. Quy ước `R = project_records/reports/results/`, `M = .cache/github-merged-20261031/project_records/reports/results/`.

| Nội dung | Nguồn |
|---|---|
| Mục tiêu/kiểm thử/tiến độ | `project_records/PROJECT_PLAN.md`, `project_records/TEST_PLAN.md`, `project_records/docs/PROGRESS.md` |
| QA | `R/G1_kaggle_full_qa_review.json` và bản `.md` |
| Training gốc | `R/G3_full_training_review.json`, `project_records/reports/model_card.md` |
| Rubric và lịch sử huấn luyện | `project_records/docs/SCORING_AND_TRAINING.md` |
| Test gốc | `R/G7_holdout_seed42_20261027.json` và bản `.md` |
| External20 | `R/G7_external20_evaluation_20261027.json` và bản `.md` |
| Mở rộng | `R/G7_improvement_round1_20261029.md`, `R/G7_improvement_round2_20261029.md`, `R/G7_synthetic_ensembles_20261029.json` |
| V2 | `R/G7_v2_prompt_changes_20261030/` |
| Gate trong PR | `M/G7_itm_gate_full_20261030.md`, `M/G7_itm_gate_holdout_20261030.md` và thư mục artifact cùng tên |
| Web mới | `R/G7_merged_run_20261031.md`, `project_records/reports/figures/Merged-20261031-BLIP/` |
| Hiệu năng baseline | `R/G7_cpu_benchmark_20261026.json`, `R/G7_cpu_memory_benchmark_20261027.json` |
| Nguồn/quyền sử dụng | `project_records/reports/SOURCES_AND_LICENSES.md` |

Các bảng/tổng hợp cũ ở `project_records/result/` chưa mặc nhiên chứa thực nghiệm mới. Kiểm tra artifact trước khi tái sử dụng; không đổi tên mô hình trên bảng số liệu cũ.

Bản merge đang ở clone riêng trong `.cache/`, khác commit với root. Bước chuẩn bị báo cáo cần sao lưu bằng chứng gate cần trích dẫn vào hồ sơ bền vững, kèm đường dẫn gốc, checksum và commit `f22ee4034626fb37be2dd97caee6da7934073a16`. Không xóa bằng chứng cũ hoặc đưa checkpoint/dataset lớn vào Git.

## 6. Lịch thực hiện và phân công

Thứ tự theo buổi làm việc, có thể gộp theo hạn nộp; không cần chạy lại QA/training đã đạt chỉ để viết báo cáo.

| Bước | Công việc | Điều kiện hoàn thành |
|---|---|---|
| 1 | Chốt thông tin môn, phiên bản và danh mục bằng chứng | Mỗi kết quả có dataset/checkpoint/nguồn; không nhầm head gốc và PR |
| 2 | Viết chương 3, tra nguồn để viết chương 2 | Công thức khớp code, cấu hình khớp artifact, nguồn xác minh được |
| 3 | Dựng bảng/hình | Mỗi số liệu có nguồn; không trộn protocol |
| 4 | Viết chương 5 | Có kết quả âm, đánh đổi và nguy cơ sai lệch |
| 5 | Viết chương 1, 4, 6; tóm tắt cuối cùng | Phạm vi, phương pháp và kết luận nhất quán |
| 6 | Review chéo | Kiểm số liệu, trích dẫn, thuật ngữ, định dạng và đóng góp |
| 7 | Xuất Word/PDF, chuẩn bị slide/demo | Theo mẫu môn học; demo gồm ca đúng và ca còn lỗi |

Phân công dưới đây chỉ là đề xuất, không phải xác nhận đóng góp đã diễn ra:

| Thành viên | Phần chính | Review chéo |
|---|---|---|
| Hoan | Dữ liệu, QA, quy trình thực nghiệm | Số liệu chương 5 |
| Huy | Lý thuyết, phương pháp, kết quả ML | Mô tả mô hình trong chương 4 |
| An | Hệ thống, kiểm thử, hình và định dạng | Khả năng tái lập chương 3 |
| Cả nhóm | Giới thiệu, kết luận, tóm tắt, trình bày | Xác nhận đóng góp thực tế |

## 7. Quy cách học thuật và checklist nộp

Theo chuẩn của môn học; nếu chưa quy định, đề xuất IEEE nhất quán. Dự kiến 8–15 nguồn liên quan thực chất, không thêm chỉ để đủ số lượng. Ưu tiên bài báo CLIP, BLIP, GenAI-Bench và nguồn gốc phương pháp/metric; tài liệu framework dành cho chi tiết triển khai. Repository/log là bằng chứng thực nghiệm, không thay bài báo nền tảng.

- [ ] Điền thông tin môn, giảng viên, thành viên, mã sinh viên, hạn nộp và tên đề tài.
- [ ] Phân biệt pretrained với trained head; ghi đúng CPU/GPU và nơi chạy.
- [ ] Công thức, split, tham số khớp code/artifact; không trộn checkpoint.
- [ ] Mọi bảng ghi dữ liệu, số mẫu, mô hình và metric thích hợp.
- [ ] Công khai lịch sử dùng lại test/external20; không gọi nhãn mô phỏng là nhãn người.
- [ ] Không khẳng định cải thiện có ý nghĩa thống kê khi chưa kiểm định.
- [ ] Có kết quả bất lợi và lỗi đếm/trạng thái; không chỉ chọn ca demo đẹp.
- [ ] Phân biệt kiểm thử phần mềm, chất lượng mô hình và nghiệm thu của nhóm.
- [ ] Không gọi rubric là các đầu ra riêng của hệ thống; mô hình hiện cho điểm tổng thể.
- [ ] Xác minh mọi trích dẫn; có chú thích và phân tích cho bảng/hình.
- [ ] Ghi đúng nguồn ảnh Muse theo hồ sơ; không khẳng định quyền tái phân phối khi điều khoản chưa xác minh.
- [ ] Ghi nhận sử dụng công cụ AI theo quy định môn học; nhóm chịu trách nhiệm nội dung và số liệu.
- [ ] Việc chưa làm nằm ở giới hạn/hướng phát triển, không đánh dấu DONE để phục vụ báo cáo.
- [ ] Review chéo, kiểm PDF và chạy kịch bản demo cuối.

**Bước tiếp theo:** lập danh mục bằng chứng gắn checkpoint, sau đó viết chương 3. Chưa cần tạo thêm ảnh hoặc huấn luyện lại để bắt đầu bản thảo.
