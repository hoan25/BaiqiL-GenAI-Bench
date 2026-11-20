# PromptAlign AI — Nhật ký tiến độ xuyên suốt

## Checkpoint hiện tại

- Ngày cập nhật: **2026-10-29**, múi giờ Asia/Saigon.
- Chẩn đoán sau demo: predictor và encoder/head trực tiếp khớp delta0; ảnh ô tô nhận4,63–4,71 với cả prompt đúng và sai, range0,079919. Xem G7_prompt_sensitivity_20261029.json/.md. Không sửa model, không chạy lại holdout. Kế hoạch vòng cải thiện riêng tại docs/MODEL_IMPROVEMENT_PLAN.md; chưa huấn luyện, chưa nghiệm thu chất lượng.
- **Checkpoint mới nhất:** dependency sạch trên cùng máy PASS; holdout của ứng viên MLP seed42 đã khóa PASS thực thi (1.440 cặp/240 prompt): MAE0,791899, RMSE0,966854, Spearman0,437097, pairwise0,670466. Xem G7_holdout_seed42_20261027.json/.md và configs/holdout_seed42_20261027.json. Không tuning theo test. Những chỉ dẫn holdout NOT RUN bên dưới là lịch sử đã được thay thế.
- External20 đã có 60 điểm hợp lệ và inference: MAE 1,456520; RMSE 1,623083; Spearman -0,307534. Xem reports/results/G7_external20_evaluation_20261027.json/.md. Các bản tổng hợp result/ trước đó chưa chứa kết quả mới này.
- Đã tạo bộ tài liệu báo cáo `result/`: dàn ý/phân công/trình tự hoàn thiện, tổng hợp phương pháp và kết quả, 5 CSV, screenshot thật và 12 file bằng chứng nhỏ có SHA256. Xem `result/README.md`; chỉ là tổng hợp validation/local, không phải nghiệm thu release.
- Đã nhận và kiểm training Kaggle thật: **9.598 cặp, 3 seed PASS**, CPU replay 9 head PASS; MLP seed 42 được chọn, validation MAE 0,773777. Dữ liệu và quyết định loại/giữ đã được người dùng xác nhận; xem reports/DATA_DECISIONS.md.
- G4/G5 đã tích hợp checkpoint thật: smoke HTTP, 17 test liên quan và browser E2E PASS; benchmark CPU batch 1/6 và concurrency 5 PASS. Không cần chạy lại QA/training Kaggle. External20 đã đánh giá; RAM đã bổ sung trong G7_cpu_memory_benchmark_20261027.json. Còn máy sạch toàn stack, holdout, review/UAT/release.
- **ENV-01/02/04/05 PASS local**. `.venv-repro` CPython 3.13.5 Windows x64 tái tạo đúng 31 package; torch 2.8.0+cpu, transformers 4.57.6, huggingface-hub 0.36.0, pytest 8.4.2; import CLIP và pip check đạt. **10 pytest PASS**, CPU smoke và auto fallback PASS.
- Luồng mới: VS Code → GitHub `hoan25/BaiqiL-GenAI-Bench` → Kaggle → artifact về máy. Notebook clone GitHub và xuất `g0-<thời_gian>.zip`; không dùng bundle upload trong luồng chính.
- Người dùng đã gửi ZIP và notebook Kaggle chạy commit `f48f135`: 13 test PASS, CPU/CUDA PASS, đủ checksum. Bản sửa bootstrap có 16 test local PASS và phép thử venv thật PASS. ENV-06 được hoãn đến tích hợp GPU; hiện không yêu cầu người dùng chạy 00b.
- Checkpoint thật local: `.cache/reviewed-training-20261020T174855207187Z/training-seed42`. Model/hash/tokenizer và receipt được kiểm khi load. Các mục nhật ký cũ bên dưới giữ nguyên để truy vết; checkpoint này thay thế chỉ dẫn tiếp tục cũ.

## Quy tắc khôi phục sau hết quota / phiên mới

1. Đọc đầy đủ `PROJECT_PLAN.md`, `TEST_PLAN.md`, file này và `AGENTS.md`.
2. Kiểm tra file thực tế, Git status/diff nếu đã khởi tạo Git, môi trường và bằng chứng trong `reports/results/`. Đối chiếu cả thay đổi chưa ghi vào nhật ký do phiên trước bị ngắt.
3. Xác định nhiệm vụ chưa nghiệm thu đầu tiên theo thứ tự phụ thuộc. Không suy ra hoàn thành chỉ từ việc file tồn tại hoặc kế hoạch ghi đã làm trên Kaggle.
4. Giữ nguyên phần đã hoàn thành và kiểm thử đạt. Chỉ kiểm thử lại khi có thay đổi liên quan, nghi ngờ hồi quy hoặc thiếu bằng chứng tương ứng với trạng thái hiện tại.
5. Sau mỗi nhóm nhiệm vụ, thêm mục nhật ký và cập nhật checkpoint, bằng chứng, blocker, nhiệm vụ tiếp theo. Ghi sớm trước khi dừng; không thể bảo đảm ghi thêm sau khi quota đã hết.

## Trạng thái các mốc

| Mốc | Trạng thái | Bằng chứng / phần còn thiếu |
|---|---|---|
| G0 | LOCAL/KAGGLE execution PASS; review toàn mốc còn chờ | Bootstrap sạch, GPU T4, pipeline training 30 test PASS |
| G1 | FULL-DATA checks PASS; quyết định dữ liệu đã xác nhận | 12 shard/1.600 prompt, 9.598 cặp; lock reviewer hoan; giải trình trong DATA_DECISIONS.md |
| G2 | FULL-DATA extraction PASS | 9.598×512 vectors, frozen fingerprint; baseline validation có số liệu thật |
| G3 | FULL-DATA training/CPU replay PASS | 3 seed, 9 head, scaler train-only; chọn MLP seed 42; holdout chưa đánh giá |
| G4 | REAL MODEL HTTP PASS; full acceptance pending | Chấm/so sánh/metrics qua CLIP + MLP thật; còn concurrency/performance/UAT |
| G5 | REAL MODEL E2E PASS; full acceptance pending | Browser upload/score/compare/dashboard với checkpoint thật PASS; còn UAT và ảnh ngoài dataset |
| G6 | NOT RUN | Optional; chỉ sau MVP |
| G7 | IN PROGRESS; chưa nghiệm thu | CPU latency/concurrency có bằng chứng; intake 20 ảnh PASS; còn human ratings/phân tích lỗi, peak RAM, holdout, máy sạch, minh bạch tài liệu và UAT/demo |

## 2026-10-19 — Khảo sát và bootstrap G0

### Trạng thái thực tế trước khi thay đổi

- Workspace chỉ chứa `PROJECT_PLAN.md` và `TEST_PLAN.md`; đã đọc đầy đủ cả hai.
- Chưa có README, source, test, PROGRESS, artifact, notebook hoặc `.git`. `git status --short` báo `not a git repository`.
- Các kết quả shard mẫu được nhắc trong kế hoạch không có artifact ở đây để kiểm chứng; không coi là PASS và không làm lại xử lý shard trong phiên này.
- Python 3.11.9 tại `C:\msys64\ucrt64\bin\python.exe`; Node v24.11.1; npm.cmd 11.6.2. `py -0p` không tìm thấy Python đã đăng ký.

### File tạo mới

- `AGENTS.md`: quy trình bắt buộc đọc kế hoạch/nhật ký và khôi phục tiến độ.
- `docs/PROGRESS.md`: checkpoint, trạng thái gate và nhật ký này.
- `README.md`: lệnh kiểm tra, phạm vi bootstrap và hạn chế môi trường.
- `.gitignore`: loại secrets, môi trường, cache, Parquet và checkpoint khỏi Git về sau.
- `scripts/check_environment.py`: kiểm tra import thư viện/symbol CLIP và pip check, lưu JSON; không tải model hoặc dữ liệu.
- `tests/unit/test_environment.py`: 4 test bootstrap dùng unittest, kiểm import thành công, thiếu thư viện, thiếu symbol và conflict pip.
- `reports/results/environment.json`, `reports/results/G0_bootstrap_tests.txt`, `reports/results/G0_validation.md`: bằng chứng và biên bản.

### Kiểm thử thực tế

| Lệnh / kiểm tra | Kết quả |
|---|---|
| `python -m pip check` | PASS — No broken requirements found; không chứng minh đã cài thư viện cần thiết |
| `python -m pytest --version` | FAIL — No module named pytest |
| `python scripts/check_environment.py --output reports/results/environment.json` | FAIL, exit 1 — thiếu torch, transformers, huggingface_hub, pytest; pip check PASS |
| `python -m unittest discover -s tests/unit -p "test_*.py" -v` | PASS — 4 passed, 0 failed, 0 skipped; log tại `reports/results/G0_bootstrap_tests.txt` |
| `npm.cmd --version` | PASS — 11.6.2 |

Test bootstrap xác minh script phát hiện lỗi đúng; không thay thế ENV-01–06 và không chứng minh model hoạt động.

### Vấn đề và quyết định

- `npm` gọi `npm.ps1` bị ExecutionPolicy chặn; dùng `npm.cmd` thành công, không thay policy hệ thống.
- Thiếu thư viện bắt buộc: ENV-01 FAIL; các ca inference CPU, môi trường sạch, Kaggle/notebook chưa chạy.
- ENV-05 mới có `.gitignore`; chưa có Git để kiểm chứng trạng thái tracking.
- Kế hoạch yêu cầu commit và người khác review cho DONE, trong khi yêu cầu người dùng không cho tự commit/push. Không tự commit, không giả lập review; ghi nhận phần này chưa nghiệm thu.
- PROJECT_PLAN yêu cầu import trên Kaggle ở gate G0; TEST_PLAN ghi GPU tùy chọn nhưng yêu cầu ENV-01–06. Chưa có bằng chứng Kaggle/clean notebook, nên giữ G0 BLOCKED, không bỏ qua gate.
- Chưa tải dataset/checkpoint, chưa huấn luyện, không có metric thực nghiệm.

### Thứ tự tiếp tục G0

1. ENV-01/04: chuẩn bị môi trường riêng và requirements khóa phiên bản, xác minh import và test runner; lưu phiên bản môi trường.
2. ENV-02: chuẩn bị fixture nhỏ và smoke CLIP CPU; ghi rõ tài nguyên model cần dùng trước khi tải checkpoint lớn.
3. ENV-03/06: chuẩn bị notebook tái sử dụng script; chạy clean kernel trên Kaggle khi có quyền truy cập và lưu log thực tế.
4. ENV-05: khởi tạo/kiểm tra Git và hygiene, không commit/push khi chưa được yêu cầu.
5. Tổng hợp ENV-01–06 và review chéo để xét gate G0; chỉ sau đó chuyển G1.

## 2026-10-19 — Tiếp tục ENV-01/04; dừng tại trở ngại ENV-02

- Đã đọc lại kế hoạch, test plan, AGENTS và nhật ký; kiểm tra file và Git thực tế. Chưa có Git repository.
- Python trên PATH là MSYS2 với platform tag `mingw_x86_64_ucrt`. Wheel C extension của MSYS2 không tương thích CPython chuẩn: [tài liệu MSYS2](https://www.msys2.org/docs/python/).
- Tìm thấy CPython 3.13.5 tại `C:\Users\20146\AppData\Local\Programs\Python\Python313\python.exe`, platform `win-amd64`; đã tạo `.venv` thành công. Dùng Python 3.13 có sẵn thay vì cài thêm Python 3.11; import thực tế đã đạt.
- Mạng trong sandbox báo `WinError 10013`. Kiểm tra/cài với quyền mạng thành công; đã cài PyTorch CPU từ `https://download.pytorch.org/whl/cpu` vào `.venv`. Chỉ tải thư viện, không tải checkpoint/dataset.
- Pip lần đầu gặp `UnicodeEncodeError` với đường dẫn tiếng Việt và kết thúc exit 1 dù packages đã cài. Chạy lại bằng `python -X utf8 -m pip ... --progress-bar off` thành công exit 0; không nâng dependency toàn cục.
- Thêm `requirements-g0.in` khóa dependencies trực tiếp, `requirements-g0-win-cpu.lock.txt` ghi đủ 31 package đã cài (kể cả pip), `pyproject.toml` cấu hình pytest. Lock này chỉ cho Windows CPU/CPython 3.13; ENV-04 vẫn NOT RUN vì chưa tái tạo môi trường thứ hai từ lock.
- Thêm `scripts/smoke_clip.py`: chỉ chạy inference CPU với checkpoint local/cache; fixture ảnh vuông đỏ ghi nhãn synthetic, không tạo metric chất lượng giả.
- Thêm `notebooks/00_environment.ipynb`: tái sử dụng script môi trường/test/smoke; đã kiểm tra cú pháp cell, chưa thực thi notebook. Không coi kiểm tra cú pháp là ENV-06 PASS.
- Khởi tạo Git, không stage/commit/push; `git ls-files` rỗng. Kiểm tra 10 đường dẫn mẫu nhạy cảm/dữ liệu/môi trường/checkpoint đều bị ignore; ENV-05 PASS cho trạng thái hiện tại.
- Cập nhật README với Python đúng, UTF-8, smoke và notebook; `.gitignore` thêm môi trường `.venv-*`.

### Lệnh và bằng chứng

| Lệnh / kiểm tra | Kết quả | Bằng chứng |
|---|---|---|
| `.venv\Scripts\python.exe -X utf8 scripts/check_environment.py --output reports/results/environment-venv.json` | PASS / exit 0; toàn bộ import và pip check đạt | `reports/results/environment-venv.json` |
| `.venv\Scripts\python.exe -X utf8 -m pytest tests/unit -q` | 4 PASS, 0 FAIL, 0 SKIP | `reports/results/G0_pytest.txt` |
| `.venv\Scripts\python.exe -X utf8 scripts/smoke_clip.py --output reports/results/G0_clip_cpu.json` | BLOCKED / exit 2; thiếu tài nguyên CLIP local, không load được processor | `reports/results/G0_clip_cpu.json` |
| `git check-ignore --no-index ...`, `git ls-files`, `git status --short` | PASS cho 10 đường dẫn mẫu; không track file nào | `reports/results/G0_git_hygiene.json` |
| `pip freeze --all` | Ghi 31 package vào lock | `requirements-g0-win-cpu.lock.txt`, `reports/results/environment.txt` |

Log cài: `reports/results/G0_torch_install.log`, `G0_dependencies_install.log` (lần lỗi encoding), `G0_dependencies_utf8_install.log` (exit 0). Không có tiến trình cài đặt còn chạy khi kết thúc phiên.

**Trở ngại cần giải quyết tiếp:** CLIP checkpoint/processor local chưa có; chưa có phiên Kaggle hoặc log Run All; chưa có review chéo. G0 chưa PASS, chưa bắt đầu G1. Không coi lock đã xuất là bằng chứng tái tạo ENV-04.

## 2026-10-19 — Tải CLIP được cho phép, tiếp tục G0

- Người dùng cho phép tải CLIP và tiếp tục G0; đã ghi ngoại lệ này trong AGENTS.md để không hỏi lại.
- Tải 8 file cần thiết từ `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, vào `.cache/models/clip-vit-base-patch32/<revision>/`. Trọng số `pytorch_model.bin` 605.247.071 byte. Không tải dataset hoặc bản TensorFlow/Flax.
- Revision, đường dẫn, kích thước và SHA-256: `reports/results/clip_download.json`. Script: `scripts/download_clip.py`.
- ENV-02 **PASS**, exit 0: `scripts/smoke_clip.py --model .cache/models/clip-vit-base-patch32/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 --output reports/results/G0_clip_cpu_pass.json` bằng `.venv\Scripts\python.exe -X utf8`. Text/image embedding `[1,512]`, không NaN/Inf, fixture tổng hợp chỉ kiểm tra pipeline.
- Đã thêm lựa chọn thiết bị cpu/cuda/auto; auto fallback về CPU khi không có CUDA, yêu cầu CUDA tường minh phải báo lỗi nếu không có. 6 test mới PASS, 0 FAIL: `python -m pytest tests/unit/test_smoke_device.py -q`.
- Đã cài lock đầy đủ vào `.venv-repro` sạch, exit 0; log `reports/results/G0_repro_install.log`. ENV-04 **PASS**: đối chiếu đúng 31/31 package, không thiếu/thừa (`reports/results/G0_repro_lock_comparison.json`), import/pip check và pytest thực tế đạt.
- Chuẩn bị `scripts/run_g0_checks.py`, cập nhật notebook, thêm `scripts/package_g0.py` và `docs/G0_KAGGLE.md` để bàn giao chạy Kaggle. Notebook thực tế chưa chạy trên Kaggle.
- Chạy mã cell notebook bằng tiến trình Python mới trong `.venv-repro`: toàn bộ lệnh environment, pytest, clip_cpu, clip_auto, versions đều exit 0. **10 PASS, 0 FAIL, 0 SKIP**; CPU và auto smoke PASS, `cuda_available=false`, auto dùng CPU. Log: `reports/results/G0_notebook_local/`; biên bản process: `reports/results/G0_notebook_local_process.json`. Đây không phải Jupyter kernel run, không đánh dấu ENV-06 PASS.
- Bundle `artifacts/G0_kaggle_bundle.zip` đã tạo: 608.886.973 byte, 21 file, gồm source/test/notebook/checkpoint. Đã kiểm tra CRC ZIP và checksum checkpoint trước đóng gói; manifest/checksum ZIP: `reports/results/G0_bundle.json`.
- Kiểm tra ignore checkpoint `.bin`, bundle và `.venv-repro` PASS; `git ls-files` vẫn rỗng. Bằng chứng: `reports/results/G0_checkpoint_hygiene.json`. Không stage/commit/push hoặc upload tài khoản ngoài.
- README và `reports/results/G0_validation.md` đã cập nhật. Không có tiến trình download/cài đặt còn chạy khi kết thúc phiên.
- **Blocker còn lại:** chưa có quyền điều khiển phiên Kaggle hoặc log từ người dùng; cần notebook Run All trên kernel sạch và review chéo. Chưa chuyển G1.

## 2026-10-19 — Đồng bộ GitHub và chuẩn bị chạy Kaggle

- Người dùng yêu cầu commit/push lên `https://github.com/hoan25/BaiqiL-GenAI-Bench.git`; đã ghi quyền này trong AGENTS.md.
- `git ls-remote` thành công, không có refs: remote hiện trống; local có identity và credential manager.
- Notebook đổi sang clone/fetch GitHub, bảo toàn dirty checkout; hỗ trợ private repository bằng Kaggle Secrets, không lưu token vào URL.
- Thêm `scripts/kaggle_g0.py`: venv Kaggle riêng, PyTorch CUDA/CPU, tải CLIP pinned revision, kiểm tra, lưu provenance và ZIP log kể cả lỗi. Linux dependencies chưa được nghiệm thu.
- Downloader thêm destination/output và pin revision. Runner thêm `--require-cuda` để tránh báo GPU PASS khi chỉ dùng CPU.
- Cập nhật hướng dẫn và README; ignore verbose install logs và trọng số `.bin`.
- Kiểm thử: **13 PASS, 0 FAIL, 0 SKIP**; có ca lỗi setup vẫn tạo ZIP, clone mới/resume thành công và dirty checkout được giữ nguyên. Log: `reports/results/G0_github_workflow_tests.txt`.
- GitHub đang chuẩn bị commit/push, chưa khẳng định đã upload trước khi kiểm tra remote. ENV-03/06 vẫn NOT RUN trên Kaggle.

## 2026-10-19 — Khôi phục sau quota, hoàn tất cập nhật GitHub

- Đã đọc lại PROJECT_PLAN.md, TEST_PLAN.md, nhật ký; kiểm tra index, working tree, remote và lịch sử. Trước khi tiếp tục: nhánh main chưa có commit, 46 file đã stage; hướng dẫn và notebook còn bản sửa Unicode chưa stage.
- Lần commit ở phiên trước bị bộ xét duyệt tự động chặn do hết quota, không phải kết luận thao tác không an toàn; lệnh đó chưa thực thi. Phiên này đã thực thi thành công với quyền đã được cấp.
- Stage bản sửa Unicode, kiểm tra diff; giữ hai Markdown hard break có sẵn trong PROJECT_PLAN.md. Không thay đổi logic hoặc chạy lại phần đã có bằng chứng PASS (13 test trong G0_github_workflow_tests.txt).
- Tạo commit `970e304` (46 file), push `main` lên origin thành công, thiết lập tracking origin/main. Không đưa .venv, checkpoint, dataset hoặc bundle ZIP lên GitHub.
- Cập nhật checkpoint và biên bản G0 để phản ánh GitHub đã hoàn tất. Nhiệm vụ đầu tiên chưa nghiệm thu vẫn ENV-03/06: người dùng chạy Kaggle và gửi `g0-*.zip` cùng notebook có output. Review chéo còn chờ; chưa chuyển G1.

## 2026-10-20 — Kiểm tra kết quả Kaggle và sửa bootstrap

- Đã đọc kế hoạch/nhật ký và kiểm tra Git; người dùng bổ sung `reports/results/kaggle/g0-20261019T175231Z.zip` cùng `genai-bench-data-preparation.ipynb`. Giữ nguyên file gốc, không thực thi code notebook do người dùng gửi. File gốc được ignore khỏi Git, chỉ commit báo cáo kiểm chứng.
- ZIP CRC PASS, đủ 5 lệnh exit 0, commit `f48f135752e769fa5025a39896fcbb0475900e05`; revision và SHA-256 của 8 file CLIP khớp local. Notebook có execution counts 1–5, không có error output; phiên chạy 00:52 ngày 20/10 giờ Việt Nam.
- Kaggle Python 3.13.15, torch 2.8.0+cu126, 2 Tesla T4 được liệt kê. **13 test PASS**, CLIP CPU và CUDA thực sự PASS, embedding `[1,512]`. **ENV-03 PASS**. Báo cáo: `reports/results/G0_kaggle_review.json`; versions thực tế: `G0_kaggle_packages.txt`.
- Phát hiện notebook người dùng thêm cell tạo venv `--without-pip` rồi dùng pip gốc `--python` để cài pip, trong khi code GitHub cũ dùng ensurepip mặc định. Ngoài ra 9 log có `Error in sitecustomize / No module named wrapt` dù exit 0; không coi toàn bộ G0 sạch chỉ vì result.json ghi PASS.
- Sửa `scripts/kaggle_g0.py`: tạo venv không phụ thuộc ensurepip, cài pip 26.2.1 bằng pip gốc, loại PYTHONPATH/PYTHONHOME kế thừa ở subprocess, dùng isolated startup probe, phát hiện lỗi startup kể cả exit 0; không xóa venv/checkpoint cũ. Nguyên nhân sitecustomize từ đường dẫn kế thừa là giả thuyết cần xác nhận Kaggle; không tự cài wrapt để che lỗi.
- Thêm `--bootstrap-only`: venv mới có tên riêng, chỉ kiểm startup và pip check, không cài torch/tải CLIP/inference. Notebook `00b_bootstrap_check.ipynb` dùng chế độ này để chỉ nghiệm thu phần thay đổi.
- Sửa `check_environment.py` không báo PASS khi pip check chứa lỗi sitecustomize/usercustomize. Thêm regression tests cho bootstrap không dùng ensurepip, lọc env và zero-exit startup errors.
- **16 test PASS, 0 FAIL, 0 SKIP** (`G0_bootstrap_fix_tests.txt`). Phép thử bootstrap thật local lần đầu phát hiện lỗi encoding đường dẫn tiếng Việt; đã thêm UTF-8 cho subprocess. Lần sau **PASS**, venv tách biệt và pip check sạch (`G0_bootstrap_local_validation.json` lưu cả lần lỗi và lần sửa đạt).
- Không chạy lại CLIP/GPU đã đạt. **G0 vẫn BLOCKED**: cần xác nhận bootstrap sửa trên Kaggle và review; chưa bắt đầu G1.

## 2026-10-20 — Điều chỉnh lộ trình và bắt đầu G1-local

- Đọc kế hoạch/test/nhật ký, đối chiếu Git sạch tại `c61f3d7`; chưa có `src/`. Người dùng yêu cầu phát triển trong VS Code trước, tránh lặp sửa notebook.
- Sửa `PROJECT_PLAN.md`, `TEST_PLAN.md`, `AGENTS.md`, README và hướng dẫn Kaggle: tách cổng local với nghiệm thu thực nghiệm; giữ yêu cầu full-data QA trước train và toàn bộ gate trước release. Không hạ ENV-06 thành PASS.
- Thêm `src/data/validate.py`, `manifest.py`, `split.py`, `scripts/data_smoke.py`, `tests/unit/test_data.py`. Contract chuẩn hóa độc lập với Parquet; giữ ratings gốc/mean/std, nguồn shard-row-model, checksum ảnh, lý do loại mẫu. Feature input chỉ prompt + image.
- Split chuẩn hóa Unicode NFKC/casefold/khoảng trắng, nhóm cùng prompt cùng split, seed ổn định không phụ thuộc thứ tự hàng. Tối thiểu 3 nhóm; tỷ lệ trên fixture nhỏ có làm tròn, thống kê thực được ghi ra.
- Lệnh `.venv\Scripts\python.exe -X utf8 -m pytest tests/unit/test_data.py -q`: **13 PASS, 0 FAIL**, exit 0, 0.44 giây. Bằng chứng: `reports/results/G1_local_tests.txt`.
- Lệnh `.venv\Scripts\python.exe -X utf8 scripts/data_smoke.py --output reports/results/G1_fixture_smoke.json`: exit 0, 10 hàng/60 cặp tổng hợp, train/val/test = 42/6/12. Output từ chối ghi đè. Không phải số liệu GenAI-Bench hoặc metric mô hình.
- Không thay dependency hoặc chạy lại CLIP/GPU. Các test G0 đã đạt được giữ nguyên.
- **Còn thiếu:** adapter Parquet xác minh schema nguồn thật; integration test file nhỏ; báo cáo exact/near-duplicate và provenance; DATA-01–12 trên toàn bộ dữ liệu; review chéo. Nhiệm vụ tiếp theo là adapter và QA local, chưa yêu cầu chạy Kaggle.

## 2026-10-20 — Adapter Parquet và QA G1-local

- Đọc kế hoạch/test/nhật ký và kiểm tra repo sạch tại `ea6b5b1` (đã push ở phiên trước). Giữ các kiểm chứng CLIP đã đạt, không tải lại model/dataset.
- Đối chiếu schema công bố trên `https://huggingface.co/datasets/BaiqiL/GenAI-Bench/blob/main/README.md`: Prompt, HumanRatings, sáu cột ảnh. Chưa đọc file Parquet thật; không coi tài liệu nguồn là nghiệm thu dataset.
- Cài `pyarrow==21.0.0` vào `.venv`, ghi `requirements-data.in`; không thay lock G0 lịch sử. `pip check`: **PASS**, No broken requirements found.
- Thêm `src/data/ingest.py`, `qa.py`, `scripts/prepare_data.py`: đọc batch nhỏ, ID tương đối gồm shard/hàng/model, checksum file/manifest, provenance Git/package, thống kê lỗi/count/split, exact/normalized/near-duplicate report. Thiếu cột FAIL; ảnh/nhãn lỗi loại có log; run cần review trả exit 2. Không tải dataset và không ghi đè output.
- Thêm `tests/integration/test_parquet_pipeline.py`: nhiều shard/row group, prompt trùng xuyên shard, manifest tái lập, ảnh hỏng, cột thiếu, path ảnh ngoài, CLI và bảo toàn output. Lần đầu unit data + integration **18 PASS**; sau thêm provenance chạy toàn suite do thêm dependency: **34 PASS, 0 FAIL, 0 SKIP**, 3.60 giây, exit 0. Log tự lưu: `reports/results/G1_parquet_tests.txt`.
- Hướng dẫn: `docs/DATA_PIPELINE.md`. Các file Parquet kiểm thử được tạo trong thư mục tạm; không commit dữ liệu ảnh/Parquet.
- **G1-local checks PASS; toàn mốc chưa DONE:** thiếu full-data QA, review, xử lý ứng viên gần trùng và khóa split. ENV-06 sạch vẫn chờ tích hợp Kaggle. Near-duplicate là heuristic từ vựng, không chứng minh tương đồng ngữ nghĩa.
- Tiếp theo G2-local theo kế hoạch local-first: implement metrics (Spearman constant = N/A, pairwise cùng prompt), mean baseline và frozen encoder/extraction với fixture; không công bố metric thật trước QA đầy đủ.

## 2026-10-20 — G2-local metrics, encoder và extraction

- Đọc kế hoạch/test/nhật ký, xác nhận Git sạch tại `8f99c81` đã push. Không đổi dependency, không tải thêm model/dataset.
- Thêm `src/evaluation/metrics.py`, `baselines.py`: MAE/RMSE, Spearman average-rank ties/constant null, pairwise chỉ cùng prompt; M0 fit train, M1 cosine thô, validation không đọc nhãn test; chặn prompt leakage.
- Thêm frozen `src/models/clip_encoder.py` và `src/training/extract_embeddings.py`: CPU/CUDA rõ ràng, model local, batch, text truncation, đối chiếu nguồn/checksum, giữ thứ tự pair ID, không đưa ratings/generator vào encoder.
- Thêm CLI `scripts/extract_embeddings.py` yêu cầu `--development`, lưu NPZ (Git ignore), result/checksum, fingerprint model trước/sau; từ chối ghi đè run. Entry point thực nghiệm chính thức vẫn chưa có.
- 13 test mới PASS: metric tham chiếu, ties, input lỗi, leakage, nguồn stale, thứ tự manifest và batch cuối thiếu; log `reports/results/G2_local_tests.txt` (0.54 giây, exit 0). Không chạy lại suite G0/G1 vì không thay code/dependency liên quan.
- `scripts/check_encoder.py --model .cache/models/clip-vit-base-patch32/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 --output reports/results/G2_encoder_checks.json`: PASS, batch/single max delta 1.7881393432617188e-07, [2,512], unit norm, truncation, frozen weights/no gradients. Đây là test module mới, không lặp lại G0 environment smoke.
- Tạo fixture Parquet 3 prompt/18 cặp trong `.cache/g2-pipeline-fixture`, QA CHECKS_PASS ở scope fixture. Chạy extraction CPU batch 4 từ manifest vào `reports/results/G2_fixture_extraction`: PASS, 18x512, 6.95 giây. M0 MAE=0 do toàn nhãn tổng hợp bằng 2; không dùng làm chất lượng mô hình. File NPZ giữ local và được ignore.
- Hướng dẫn `docs/EMBEDDINGS.md`; biên bản `reports/results/G2_validation.md`. **G2-local checks PASS**, full-data/GPU/review còn chờ. Thiếu provenance Git/config/tokenizer cho thực nghiệm chính thức được ghi rõ.
- Tiếp theo G3-local: scaler/Ridge/MLP, fit chỉ train, early stopping theo val, save/load và overfit fixture. Không chạm test holdout.

## 2026-10-20 — G3-local Ridge/MLP và checkpoint

- Đã đọc kế hoạch/test/nhật ký; tiếp tục từ `73b354a`. Khi người dùng nhắc tiếp tục, có ba file training chưa track/chưa kiểm thử; đã đối chiếu và hoàn thiện, không viết lại G0–G2.
- Thêm `src/models/regression_head.py`, `src/training/train_regression.py`, `scripts/train_regression.py`: nối features text/image, scaler chỉ train, Ridge L2/intercept không penalty, MLP ReLU/sigmoid đầu ra 1–5; Adam full-batch CPU, seed, chọn best epoch theo val MAE, early stopping. Mean/Ridge clamp [1,5]; chọn mean/Ridge/MLP theo cùng val, không ép MLP thắng.
- Checkpoint chứa config/scaler/weights, load CPU `weights_only=True`, không ghi đè. CLI xác minh checksum manifest/embedding từ G2, lưu config/Git/versions/history/checksum/reload delta; chỉ cho chạy `--development`.
- `tests/unit/test_regression.py`: **9 PASS**, 9.63 giây. Overfit 32 mẫu tổng hợp đạt ngưỡng test; Ridge so lời giải tham chiếu; scaler không fit val, không đọc test target/features; seed/best-epoch/reload/range/invalid config đạt.
- CLI dùng lại embeddings G2, không chạy lại CLIP: `python scripts/train_regression.py --manifest .cache/g2-pipeline-fixture/qa/manifest.jsonl --extraction reports/results/G2_fixture_extraction --output reports/results/G3_fixture_training --epochs 30 --patience 5 --development`: **PASS**, exit 0. Cả ba reload delta = 0; mean được chọn trên fixture toàn nhãn 2, không phải metric GenAI-Bench.
- Thêm CLI integration kiểm checksum sai → FAIL, train/reload thành công và output không bị ghi đè. Unit + integration **10 PASS, 0 FAIL, 0 SKIP**, 22.41 giây, exit 0; log `reports/results/G3_local_tests.txt`. Không đổi dependency hoặc chạy lại các test G0–G2 đã đạt.
- Hướng dẫn `docs/TRAINING.md`, biên bản `reports/results/G3_validation.md`. Chưa full-data train, review/multi-seed trên dataset; không đánh dấu toàn mốc DONE. Tiếp theo predictor/HTTP contract G4-local; checkpoint thật và gate Kaggle vẫn chờ.

## 2026-10-20 — Checkpoint đang triển khai G4/G5-local

- Người dùng yêu cầu tiếp tục tự động đến khi cần họ hoặc hết quota. Repo bắt đầu sạch tại `3a1310b`; đã đọc lại kế hoạch/test/nhật ký.
- Thêm predictor nối CLIP/head, checksum/fingerprint, chỉ cho checkpoint fixture khi bật development rõ ràng. API mặc định không cấu hình model trả 503, không fake score.
- Thêm backend routes health/evaluate/compare/metrics/sessions/uploads/chat; session riêng TTL/giới hạn RAM, validate bytes/dimensions, request size kể cả chunked, lỗi an toàn. Cài API deps vào .venv, `pip check` PASS.
- API test lần đầu có lỗi pytest setup do parameter ID chứa 10 MB payload làm vượt giới hạn biến môi trường Windows; sửa ID ngắn. Sau sửa **10 test PASS**; thêm test chunked đang chờ chạy cùng suite cuối. Có một DeprecationWarning Starlette/AnyIO, không ảnh hưởng kết quả.
- `check_predictor_api.py` dùng CLIP thật và checkpoint G3 tổng hợp: **PASS**, evidence `reports/results/G4_predictor_http.json`. Không coi đây là model/dataset acceptance.
- Thêm frontend React/Vite, upload/preview/chat/ranking/metrics/error/empty states; build **PASS**. Cài browser trong `.cache/playwright`; lệnh đầu fail do PowerShell Get-Location không có Parent và npx.cmd không tồn tại, đã đổi sang Split-Path + Node CLI. E2E desktop/mobile đang chuẩn bị chạy, chưa đánh dấu PASS.
- Hướng dẫn local: `docs/WEB_LOCAL.md`. Chưa commit/push nhóm G4/G5 tại checkpoint này; kiểm Git thực tế trước khi resume.

## 2026-10-20 — Hoàn tất kiểm thử G4/G5-local và chuẩn bị handoff dữ liệu

- Toàn suite Python sau thêm API dependencies: **68 PASS**, 40.66 giây, exit 0, 1 cảnh báo deprecation Starlette/AnyIO (`G4_python_tests.txt`). Sau chỉnh follow-up giữ index ảnh thứ hai và thêm runner QA: **14 test liên quan PASS**, 1.55 giây (`G4_handoff_tests.txt`).
- React build PASS; Chromium E2E **10 PASS**, 15.2 giây (`G5_browser_tests.txt`). Test desktop/mobile dùng HTTP mock chỉ trong test. Đã xem ảnh `reports/figures/G5-desktop.png`, `G5-mobile.png`; giao diện không tràn ngang. Vite cần quyền ngoài sandbox để esbuild đọc parent; không phải lỗi source.
- Thêm `scripts/download_dataset.py` chỉ tải khi có --allow-download; pin revision từ HF trước download. Agent chưa tải toàn bộ dataset. Người dùng chạy cell DOWNLOAD_DATASET=True mới thực hiện download ở Kaggle.
- `scripts/kaggle_data.py` dựng môi trường CPU riêng chỉ cho data, startup/pip check/tests, QA, đóng gói ZIP cả khi FAIL; REVIEW_REQUIRED không bị hiểu nhầm là nghiệm thu/train PASS. Không đóng gói raw images/Parquet/checkpoint; không chạy lại CLIP.
- `notebooks/01_data_qa.ipynb` tái sử dụng cell GitHub đã kiểm thử, cell sau chỉ gọi runner. Cú pháp cell được compile local; notebook chưa chạy trên Kaggle. Hướng dẫn `docs/KAGGLE_DATA_QA.md`.
- Runner unit tests 3 PASS; `Kaggle_data_runner_tests.txt`. Test venv thật local lần đầu gặp ownership Git (đổi user do escalation); lần sau bootstrap/install/pip check đạt nhưng pytest temp chung bị từ chối quyền. Sửa dùng --basetemp riêng dưới venv và tắt pytest cache; không xóa/ghi đè run cũ. Đang kiểm chứng lại bản sửa, chưa coi Linux/Kaggle đã PASS.
- G4/G5 toàn mốc còn thiếu artifact nghiệm thu, full-stack E2E/model thật, concurrency/performance sâu và review/UAT. Hướng dẫn web `docs/WEB_LOCAL.md`; biên bản `reports/results/G4_G5_validation.md`.
- Kiểm chứng runner sau sửa: venv sạch thứ ba chạy **thành công**, exit 0; 18 data tests PASS, pip check/startup sạch, QA fixture trả REVIEW_REQUIRED do subset. ZIP CRC PASS, không chứa Parquet. Evidence lưu cả hai lần lỗi và lần sửa trong `reports/results/Kaggle_data_local_validation.json`; không ghi đè bằng chứng cũ. Không coi lần local này là ENV-06 Kaggle PASS.

## 2026-10-20 — Kiểm tra notebook Kaggle lỗi bootstrap_pip

- Đọc lại kế hoạch/test/nhật ký, repo sạch tại `76276cd`. Đọc JSON notebook người dùng ở `C:/Users/20146/Downloads/genai-bench-data-preparation.ipynb`; không thực thi code đính kèm, không sửa file gốc.
- Notebook chạy hai code cell, clone/fetch đúng `76276cd32977db185ec874920924239521a92fcd`. Runner in create_venv rồi bootstrap_pip, FAIL, exit 1; ZIP `data-qa-20261020T060426867085Z.zip`. Chưa đến dependencies/data download/QA.
- Output notebook không có chi tiết bootstrap_pip.log. Kiểm thư mục Downloads và reports/results/kaggle không thấy ZIP lần này. **Nguyên nhân gốc UNKNOWN**, không suy đoán là pip version/Internet/sitecustomize khi chưa có log.
- Sửa lỗi quan sát: `scripts/kaggle_data.py` in stage, returncode, tail log (giới hạn 6000 ký tự, che credential phổ biến) ngay ra notebook; lưu các trường tương ứng trong result.json. ZIP vẫn giữ log đầy đủ, không che lỗi startup exit 0.
- Regression tests: **6 PASS**, 0.64 giây, exit 0; `reports/results/Kaggle_data_diagnostic_tests.txt`. Có ca bootstrap pip fail, startup error exit 0 và redaction/giới hạn log. Chỉ chạy test runner liên quan.
- Evidence hash/nhận xét notebook: `reports/results/Kaggle_bootstrap_notebook_review.json`. Chưa đánh dấu Kaggle bootstrap PASS. Cần người dùng gửi ZIP đã tạo (không cần chạy lại để lấy lỗi cũ), hoặc chạy Run All để code main mới hiện lỗi trực tiếp.

## 2026-10-20 — Sửa lỗi startup chung cho QA Kaggle và G0 từ ZIP thật

- Repo bắt đầu sạch tại `52248a1`; đối chiếu PROJECT_PLAN.md, TEST_PLAN.md, nhật ký và source thực tế. Đọc ZIP người dùng `C:/Users/20146/Downloads/data-qa-20261020T060426867085Z.zip` bằng zipfile, CRC PASS; không thực thi nội dung đính kèm.
- **Nguyên nhân đã có bằng chứng:** bootstrap_pip exit 0, pip 26.2.1 cài thành công, nhưng log có `Error in sitecustomize` / thiếu `wrapt`. Runner từ chối đúng lỗi startup; chưa đến dependencies/download/QA. ZIP không ghi đường dẫn hook nên không xác định được file hook cụ thể. Thay kết luận UNKNOWN trước đó bằng chẩn đoán này, giữ nguyên bằng chứng lịch sử.
- Thêm `scripts/clean_python.py`: interpreter `-I -S`, gọi site.main để giữ đường dẫn venv và package, bỏ hai customization hook. Bootstrap chỉ nạp package pip của interpreter notebook vào interpreter đích, không thêm toàn bộ site-packages cha và không dùng pip --python tái khởi động thiếu cờ cách ly. Dùng chung trong kaggle_data/kaggle_g0 và subprocess G0/check_environment; CLI integration dùng cùng launcher.
- Thêm `requirements-kaggle-data.in` gom đủ dependency CPU QA; runner kiểm import PyArrow/Pillow/HF Hub/pytest sau pip check, lưu versions trước test/download. Không cần torch/CUDA/API/frontend cho notebook QA. Hướng dẫn cập nhật ở docs/KAGGLE_DATA_QA.md; notebook hiện có vẫn fetch main khi Run All.
- Lệnh `.venv/Scripts/python.exe -X utf8 -m pytest tests/unit/test_clean_python.py tests/unit/test_kaggle_data.py tests/unit/test_kaggle_export.py tests/unit/test_environment.py tests/integration/test_parquet_pipeline.py -q -p no:cacheprovider --basetemp .cache/pytest-bootstrap-fix`: **21 PASS, 6.43 giây**, exit 0. Ca mới tạo venv thật và hook thiếu wrapt: Python thường báo lỗi dù exit 0; launcher sạch, giữ đúng sys.prefix/site-packages, import package và chạy pip bootstrap được.
- `python scripts/kaggle_data.py --workdir .cache/data-bootstrap-fix --data-root .cache/g2-pipeline-fixture`: exit 0; venv mới cài dependency/import/pip check PASS; **18 data tests PASS, 2.09 giây**. QA fixture REVIEW_REQUIRED do subset, không coi là full-data acceptance. ZIP CRC PASS, path `.cache/data-bootstrap-fix/data-qa-20261020T164710807775Z.zip`.
- `python scripts/kaggle_g0.py --workdir .cache/g0-bootstrap-fix --bootstrap-only`: **PASS**, exit 0; `.cache/g0-bootstrap-fix/g0-20261020T164745206619Z.zip`, CRC PASS. Không tải CLIP hoặc chạy lại inference/GPU.
- `.venv/Scripts/python.exe -X utf8 -I -S scripts/clean_python.py scripts/check_environment.py --output reports/results/Kaggle_clean_launcher_ml_imports.json`: **PASS**, import torch/CLIPModel/CLIPProcessor/HF Hub/pytest và pip check qua launcher trên môi trường local hiện có. Không chứng minh CUDA mới.
- Bằng chứng tổng hợp/hash ZIP/source/logs: `reports/results/Kaggle_bootstrap_fix_validation.json`. Runs dùng working tree bản sửa trên base 52248a1; report ghi rõ base commit chưa chứa fix, kèm source hashes. `git diff --check` PASS.
- **Kaggle bản sửa: NOT RUN; full-data QA: NOT RUN.** Nhiệm vụ chưa nghiệm thu đầu tiên: người dùng Run All notebook QA hiện có sau khi source được push, gửi ZIP mới; kiểm startup sạch và QA 12 shard, xử lý near-duplicate/rejections trước khóa split/extraction/train chính thức. Agent chưa tải dataset đầy đủ. Source/docs/evidence chuẩn bị commit/push về đúng origin được người dùng cho phép.

## 2026-10-21 — Nhận full-data QA Kaggle thành công và sửa hiển thị tải ZIP

- Đọc kế hoạch/test/nhật ký và AGENTS.md; repo source tại `7b621d1`. Có các ZIP/notebook người dùng mới lưu trong G0_notebook_local và G3_fixture_training; giữ nguyên, không stage chúng hoặc checkpoint fixture cũ.
- Đọc `reports/results/G3_fixture_training/data-qa-20261020T165712283760Z.zip` và notebook kèm output bằng JSON/zipfile, không chạy code đính kèm. CRC PASS. Kaggle dùng đúng 7b621d1, working tree sạch; Python 3.13.15; bootstrap/dependencies/import/pip check đều PASS, không còn lỗi customization hook. **18 data tests PASS, 0.66 giây**.
- Đọc đủ **12 shard / 1.600 prompt** revision `94e543b0801feade1419873335191de90b68d164`. Giữ **9.598 cặp**, loại 2 do rating không hợp lệ. Hai ứng viên prompt gần trùng đều ở train; normalized leakage 0. REVIEW_REQUIRED là chờ review dữ liệu, không phải lỗi thực thi.
- Kiểm độc lập qua `.venv/Scripts/python.exe -X utf8 .cache/review_received_qa.py`: exit 0; CRC/hash manifest/ID/mapping/ratings/mean/std/counts và split đảo thứ tự seed 42 **PASS**. 0 nhóm ảnh trùng checksum. Train/val/test = 6.718/1.440/1.440 cặp. Không đọc lại raw dataset, chạy CLIP/training hoặc tính holdout metrics.
- Biên bản `reports/results/G1_kaggle_full_qa_review.md` và JSON cùng tên lưu provenance/logs/kết quả audit. Đề xuất giữ loại hai nhãn lỗi; giữ prompt head/paw khác nghĩa và hai prompt chỉ khác dấu phẩy trong cùng train; giữ manifest hash `4ed1e3c7909c81c239beaa2890f4adbcaef7545217e1d309a8b023e084182ca2` làm ứng viên khóa. Không tự nhận đã có review chéo.
- 404 được xác nhận từ HTML output: FileLink tạo href đường dẫn filesystem `/kaggle/working/...`. Sửa `notebooks/01_data_qa.ipynb` bỏ link đó, in tên/kích thước ZIP và tải qua Output / Files; cập nhật docs/KAGGLE_DATA_QA.md. Hai code cell compile **PASS**; không chạy lại pipeline đã đạt chỉ vì đổi hiển thị. UI Kaggle bản sửa NOT RUN.
- **Tiếp theo:** review quyết định loại mẫu/near-duplicate, khóa manifest chính thức rồi tích hợp runner GPU extraction/training. Không cần người dùng chạy lại QA hiện có. Full G0/G1 còn review; chưa có kết quả training dữ liệu thật. Commit/push chỉ source/docs/biên bản, không ZIP/notebook output/manifest raw.

## 2026-10-21 — Checkpoint tích hợp extraction/training Kaggle

- Người dùng yêu cầu tiếp tục đến khi cần họ/quota. Repo base `a6e33e0`, chỉ có các ZIP/notebook người dùng chưa track; giữ nguyên. Đọc lại kế hoạch/test/nhật ký, tiếp tục từ review/split và tích hợp ML thật.
- Thêm `configs/genai_bench_review.json` chốt checksum ZIP/manifest/shards/revision và ba quyết định dữ liệu từ biên bản. `src/data/acceptance.py` đọc đúng archive đã review, cần tên reviewer rõ ràng mới tạo lock; kiểm manifest/spec/shards không đổi, không extract đường dẫn ZIP tùy ý. Chưa tạo approval chính thức thay người review.
- CLI extraction/training thêm chế độ `--data-lock` tách với `--development`; extraction kiểm checksum shard và lưu hash các file model/tokenizer, Git; training kiểm lock trùng provenance extraction. Dataset downloader hỗ trợ revision đã chốt.
- `scripts/kaggle_train.py` dựng venv sạch theo launcher đã kiểm chứng; kiểm import/GPU/tests, tái dùng cache dataset hoặc opt-in download revision cố định, CLIP frozen, 3 seed head CPU; seed 42 là run chính cố định, 43/44 báo ổn định, không chọn seed theo kết quả đẹp. ZIP chứa logs/manifest/embeddings/head/checksums, không chứa dataset hoặc CLIP weights; lỗi cũng xuất ZIP.
- Thêm `requirements-train.txt` và `notebooks/02_train.ipynb` chỉ gọi script. Notebook mặc định chưa xác nhận review; cần người review đọc biên bản, điền tên và bật xác nhận trước khi chạy. Clone cell tái sử dụng logic đã kiểm chứng; không dùng FileLink filesystem.
- 16 test acceptance/runner/training CLI/extraction **PASS, 13.68 giây**, exit 0. `read_bundle` kiểm ZIP thật khớp spec **PASS**, không tạo approval. Notebook code compile **PASS**. `pip install --dry-run --no-index -r requirements-train.txt` **PASS** với môi trường local hiện có, chưa phải môi trường GPU mới.
- Đang kiểm tra extraction CLI vừa sửa bằng CLIP cache và fixture mới dưới `.cache/handoff-fixture-extraction`, chưa nghiệm thu kết quả ở checkpoint này. Tiếp theo bổ sung kiểm gate CLI, ghi bằng chứng/hướng dẫn, commit/push rồi bàn giao user chạy GPU. Chưa chạy experiment dữ liệu thật, chưa đánh dấu G1/G2/G3 DONE.

## 2026-10-21 — Hoàn tất handoff training local, chờ reviewer và GPU

- Extraction CLI cập nhật chạy CLIP thật trên fixture: **PASS**, 18×512, frozen fingerprint không đổi, 9.71 giây; `.cache/handoff-fixture-extraction/result.json`. Training nối kết quả này qua clean launcher: **PASS**, 5 epoch fixture, cả ba head reload max delta 0; `.cache/handoff-fixture-training/result.json`. Metric tổng hợp không phải chất lượng GenAI-Bench.
- Gate CLI chính thức với lock chưa duyệt: **2 PASS, 11.44 giây**. Bổ sung nhận QA ZIP hoặc thư mục giải nén, kiểm từng member theo hash gốc; tránh phụ thuộc việc upload Kaggle còn giữ đuôi ZIP hay không. Bộ acceptance/runner/CLI gate sau bổ sung: **13 PASS, 12.06 giây**, `Kaggle_training_gate_tests.txt`.
- Spec lock hash dùng JSON canonical để Git LF/CRLF giữa Windows/Linux không làm mất khả năng xác minh cùng nội dung; dataset/manifest vẫn dùng byte hash nguyên bản. Test acceptance sau chỉnh portability: **8 PASS, 0.27 giây**, `Kaggle_lock_portability_tests.txt`; thay nội dung spec vẫn bị từ chối.
- `reports/results/Kaggle_training_handoff_validation.json` lưu kết quả thật, lệnh/chỉ số test, source hashes và giới hạn. Đọc ZIP QA thật qua gate mới **PASS**, chưa tạo lock mang tên người review. Notebook code compile PASS; `git diff --check` PASS. Không tải dataset/model mới hoặc cài GPU local.
- Cập nhật trạng thái đầu PROJECT_PLAN.md/TEST_PLAN.md và hướng dẫn `docs/KAGGLE_TRAINING.md`; `notebooks/02_train.ipynb` dành cho GPU. Các source/bằng chứng chuẩn bị commit/push về origin đã cho phép; không stage artifact người dùng, NPZ hoặc checkpoint.
- **Cần người dùng tiếp theo:** review ba quyết định cụ thể ở `G1_kaggle_full_qa_review.md`; nếu đồng ý điền REVIEWER và ACCEPT_DATA_REVIEW=True trong notebook mới, bật Internet/GPU, cung cấp QA ZIP/thư mục và Run All. Tải `training-*.zip` về để kiểm checkpoint/metrics và tích hợp web. Cần xác nhận này vì PROJECT_PLAN.md yêu cầu review trước khóa split/thực nghiệm; không tự nhận agent đã được người khác review.
- **NOT RUN:** runner mới trên Kaggle GPU, full-data extraction/training, acceptance checkpoint thật/release/holdout. G0/G1 toàn mốc không tự chuyển DONE; QA thành công đã giữ nguyên, không yêu cầu chạy lại.

## 2026-10-26 — Khôi phục phần review training và tích hợp model thật

- Repo base `2b48cca`; phiên trước để lại source review_training/predictor/API/UI và hai bằng chứng chưa commit. Đã đối chiếu file thực, đọc kế hoạch/test/nhật ký. Người dùng đã đồng ý quyết định dữ liệu; không hỏi lại và không chạy lại QA/training.
- `reports/DATA_DECISIONS.md` ghi rõ lý do loại 2 nhãn sai, giữ head/paw khác nghĩa và dấu phẩy cùng train; có hạn chế tăng trọng số nội dung trùng, không tự sửa nhãn, không tuyên bố loại hết tương đồng ngữ nghĩa.
- ZIP training thật PASS trên Tesla T4, 30 pipeline tests PASS; source `2b48cca`. `G3_full_training_review.json` chứng minh CPU replay 9 head, hash/scaler/metrics/early stopping PASS. MLP seed 42 MAE 0,773777; 3-seed MAE mean±population std 0,771642±0,002564. Không chọn lại seed theo điểm; holdout NOT EVALUATED.
- Artifact local tại `.cache/reviewed-training-20261020T174855207187Z`. `G4_full_model_http.json` phiên trước đã PASS qua chấm/so sánh/metrics thật; không chạy lại smoke giống hệt khi source không đổi.
- Hoàn thiện receipt cho loader, cảnh báo đúng scope validation, dashboard thêm M1 cosine và pairwise. `pytest tests/unit/test_artifact_review.py tests/integration/test_api.py -q -p no:cacheprovider --basetemp .cache/pytest-real-artifact-20261026`: **17 PASS, 34.81 giây**, 1 deprecation warning AnyIO/Starlette.
- Build frontend trong sandbox FAIL do esbuild không được đọc thư mục cha; chạy ngoài sandbox **PASS**, 1.45 giây; không thay môi trường. Thêm `frontend/playwright.real.config.js` và `tests-real/model.spec.js`, dùng backend/CLIP/head thật, offline HF, không mock API.
- E2E lần đầu FAIL do test quên xóa ảnh cũ trước khi chọn 2 ảnh mới (UI cộng dồn đúng, nhận 4 kết quả lịch sử thay vì 3). Đã sửa test thao tác xóa, đang chạy lại tại checkpoint này; chưa ghi PASS trước kết quả.
- Đã cập nhật checkpoint đầu trang, kế hoạch và hướng dẫn docs/WEB_LOCAL.md. Tiếp theo: chốt E2E thật, commit/push source/docs/evidence; còn hiệu năng/concurrency, ảnh mới ngoài dataset, UAT và holdout sau chốt release.

## 2026-10-26 — E2E thật PASS, tiếp tục kiểm hiệu năng local

- E2E lần hai phát hiện header bảng được accessibility tree nhận là cell; bổ sung `scope=col`. E2E lần ba **1 PASS, 17.9 giây** (test 1.9 giây); build cuối **PASS, 1.19 giây**. Không mock API; server tự dừng sau test.
- Bằng chứng `reports/results/G4_G5_real_model_validation.json`; screenshot `reports/figures/G5-real-model-20261026.png` đã xem, hiển thị điểm model thật, các metrics M0/M1/Ridge/MLP và cảnh báo chưa test holdout. Synthetic ảnh đỏ chỉ là kiểm luồng, không đánh giá chất lượng ngoài dataset.
- Cập nhật `docs/WEB_LOCAL.md` lệnh chạy model thật không cần development override. Thêm benchmark HTTP in-process với model CPU thật: batch 1/6 mỗi loại 20 request sau warmup, 5 request đồng thời; đang chạy, chưa ghi PASS trước kết quả. Peak RAM chưa đo.
- Tiếp theo cần UAT và tối thiểu 20 ảnh mới ngoài dataset do nhóm lựa chọn; không đánh giá holdout trước chốt model/release. Chưa tự chuyển toàn bộ mốc thành DONE.

## 2026-10-26 — Checkpoint bàn giao demo local

- `scripts/benchmark_local_api.py` chạy **PASS**, exit 0; bằng chứng `reports/results/G7_cpu_benchmark_20261026.json`. 20 request sau 1 warmup cho từng batch; p95 batch 1 = khoảng 242,5 ms, batch 6 = khoảng 967,9 ms. 5 request đồng thời: score delta <1e-5 (chi tiết trong JSON). Đây là ảnh tổng hợp 224×224, HTTP in-process, CPU local với OMP/MKL 4 threads; không coi là network SLA hoặc chất lượng ảnh thật. Peak RAM NOT MEASURED.
- Source/docs/evidence hoàn tất để commit/push đúng origin; không stage ZIP/notebook người dùng, raw manifest/embeddings/checkpoint. Bảng tiến độ đầu trang đã sửa để phiên tiếp theo không quay lại bootstrap/training.
- **Cần nhóm tiếp theo:** chạy demo theo docs/WEB_LOCAL.md, UAT luồng chấm/so sánh/chat/dashboard và cung cấp ≥20 ảnh mới kèm prompt để phân tích lỗi. Giữ MLP seed 42 theo chính sách đã chốt, chưa đánh giá test holdout hoặc gọi toàn bộ release DONE. Không cần thêm phiên Kaggle lúc này.

## 2026-10-26 — Chuẩn bị bộ 20 ảnh ngoài dataset theo yêu cầu người dùng

- Tạo `data/external20/PLAN.md`, `samples.csv` (20 kế hoạch duy nhất), `ratings.csv` (60 dòng để 3 người chấm độc lập), thư mục images/results và Git ignore ảnh/kết quả. Chưa tạo ảnh, chưa điền điểm hoặc metric.
- Năm nhóm, mỗi nhóm bốn mẫu; 6 ca mismatch có chủ đích. Tách prompt tạo ảnh với prompt đánh giá; planned_relation không phải ground truth. Hướng dẫn tự tạo/tự chụp, ghi nguồn/giấy phép nếu lấy Internet, chấm trước khi xem dự đoán để tránh thiên lệch.
- Kiểm CSV bằng csv.DictReader: **PASS**, 20 ID duy nhất, 6 mismatch, 60 score trống. Không chạy lại test/model vì chỉ thêm kế hoạch/template.
- Cần người dùng thu thập ảnh vào `data/external20/images/`, điền nguồn và nhãn thật nếu có người chấm. Sau đó kiểm checksum/provenance, chạy model đã chốt và phân tích lỗi; không train trên bộ này hoặc coi 20 mẫu là holdout đại diện.

## 2026-10-27 — Kiểm tra tiến độ và tiếp nhận 20 ảnh mới

- Đối chiếu kế hoạch, test plan, nhật ký và Git. Có thay đổi sẵn của người dùng ở tên đề tài PROJECT_PLAN.md (bỏ chữ AI); giữ nguyên. Không stage ZIP/notebook đính kèm và không chạy lại QA/training đã đạt.
- `.venv/Scripts/python.exe -X utf8 .cache/audit_external20.py`: exit 0, **PASS** giải mã đầy đủ 20 PNG, giới hạn 10 MB/20 MP, 20 ID duy nhất và 20 SHA256 khác nhau. Không suy ra ảnh mới so với dataset hoặc nội dung đúng prompt từ kiểm tra này.
- `samples.csv`: sửa đường dẫn từ images/NN.png thành images/images/NN.png theo vị trí thực tế, không di chuyển/ghi đè ảnh hoặc sửa prompt/nhãn. Bằng chứng metadata/checksum tại `reports/results/G7_external20_intake_20261027.json`.
- Tạo `data/external20/results/human_review.html` để người chấm xem ảnh và evaluation_prompt_en; không hiện creation_prompt_en, planned_relation hay dự đoán model. HTML/ảnh nằm trong thư mục được ignore, không upload.
- **BLOCKED phần đánh giá sai số external20:** ratings.csv có 0/60 điểm được điền, metadata nguồn 20/20 còn trống. Đã hỏi người dùng nguồn/công cụ và việc đổi prompt. Không tự tạo nhãn con người. Inference **NOT RUN** để giữ việc chấm độc lập trước khi xem điểm model theo PLAN của external20.
- Kế hoạch gốc **chưa hoàn thành**. G0–G5 có bằng chứng kỹ thuật nhưng không thay thế review toàn mốc/UAT; G6 optional chưa làm. G7 còn phân tích ảnh mới, test holdout sau khóa release, peak RAM, chạy máy sạch, model card/minh bạch và demo/nghiệm thu. Không yêu cầu chạy lại Kaggle lúc này.
- Bước tiếp theo: người dùng bổ sung nguồn và người chấm thật (ưu tiên 3; nếu ít hơn phải báo giới hạn), sau đó chạy MLP seed42 cố định trên 20 ảnh, xuất bảng dự đoán/sai số và phân tích ví dụ; không dùng bộ này để tuning.

## 2026-10-27 — Người dùng xác nhận nguồn external20

- Người dùng xác nhận cả 20 ảnh được tạo bằng **Muse AI**, không chỉnh prompt so với creation_prompt_en. Cập nhật samples.csv: source_type=ai_generated, source_name=Muse AI, nguồn xác nhận và ghi chú giữ nguyên prompt. Không tự suy ra phiên bản model, URL dịch vụ, ngày tạo ảnh hoặc quyền sử dụng; collected_date/license_or_permission giữ trống.
- Biên bản intake trước đó phản ánh thời điểm trước xác nhận; không ghi đè bằng chứng lịch sử. Đã có thông tin nguồn, nhưng điểm người chấm vẫn chưa được cung cấp. Bước tiếp theo: chấm độc lập trong ratings.csv, sau đó inference/phân tích lỗi; không cần tạo lại ảnh hoặc chạy lại Kaggle.

## 2026-10-27 — Kiểm tra ratings.csv người dùng vừa bổ sung

- Đọc trực tiếp CSV trên đĩa: 60 dòng, chưa có điểm số hợp lệ. 24 dòng của ảnh 01–08 chứa hoan/huy/an trong cột score_1_to_5 (tên người nằm nhầm cột); 36 dòng ảnh 09–20 còn trống điểm. Cột reviewer vẫn là A/B/C. Không sửa hoặc suy đoán nhãn thay người dùng.
- Đánh giá external20 **BLOCKED** do nhãn chưa hợp lệ; model inference/MAE/RMSE/Spearman **NOT RUN**. Cần người dùng lưu đúng bản CSV: reviewer là tên/mã người, score_1_to_5 là số nguyên 1–5. Nếu đã điền trong editor/Excel thì kiểm tra lưu đúng file.
- Phát hiện thư mục result/ chưa track chứa tài liệu/tổng hợp bằng chứng; giữ nguyên, chưa coi là nghiệm thu release mới.

## 2026-10-27 — Sửa cột người chấm theo xác nhận người dùng

- Người dùng xác nhận A=hoan, B=huy, C=an. Ghi ratings.csv FAIL do PermissionError (có thể file đang mở và bị khóa); file gốc giữ nguyên. Đã tạo ratings_corrected.csv với 60 dòng theo mapping, xóa 24 tên người điền nhầm trong score_1_to_5, không tự điền điểm. Kiểm tra 60 dòng và tên reviewer đúng mapping PASS; điểm còn trống. Cần đóng file gốc rồi thay bằng bản sửa, bổ sung số nguyên 1–5 trước đánh giá external20.

## 2026-10-27 — Chép ba cột theo yêu cầu người dùng

- Đọc lại ratings.csv trên đĩa và chép nguyên score_1_to_5/comment/rated_date sang ratings_corrected.csv, ghép bằng sample_id và mapping A=hoan/B=huy/C=an; giữ tên reviewer ở file mới. Kiểm đọc lại 60 dòng PASS. File gốc vẫn chứa 24 tên trong cột điểm, chưa có điểm số; bản sao phản ánh nguyên trạng theo yêu cầu, chưa hợp lệ để tính metric. Nếu người dùng đã nhập điểm trong Excel cần lưu file gốc trước khi đồng bộ lại.

## 2026-10-27 — Hoàn tất inference và metric external20

- File ratings.csv mới đã có 60 điểm nhưng thiếu header; kiểm ban đầu FAIL KeyError score_1_to_5. Bổ sung đúng header và đồng bộ ratings_corrected.csv, không sửa điểm/nhận xét. Lưu bytes gốc trong data/external20/results/evaluation_20261027/ratings_original.csv.
- `.venv/Scripts/python.exe -X utf8 .cache/evaluate_external20.py`: exit 0; kiểm 60 khóa ảnh/người, 3 người/ảnh, điểm 1–5 và hash ảnh intake PASS. CPU inference MLP seed42 PASS 20/20. MAE 1.456520, RMSE 1.623083, Spearman -0.307534. Đây là kết quả chất lượng yếu, không coi inference PASS là quality PASS.
- Bằng chứng reports/results/G7_external20_evaluation_20261027.json và .md; predictions.csv trong thư mục kết quả local. Đã xem trực tiếp ảnh20: ô tô đỏ nhưng evaluation prompt yêu cầu xe đạp; model4.663 so với nhãn1.0. Nhận xét ảnh khác trong báo cáo ghi rõ dựa trên người chấm.
- G7 IN PROGRESS: external20 đã có kết quả; giữ model cố định, không tuning theo bộ này, holdout chưa đánh giá. Còn review/UAT, peak RAM, máy sạch, tài liệu/release. Nguồn ảnh Muse AI theo xác nhận người dùng; độc lập của ba người chấm chưa được xác minh riêng.

## 2026-10-27 — Đo RAM và hoàn thiện tài liệu nghiệm thu

- Giữ thay đổi người dùng ở PROJECT_PLAN.md, CSV và result/. README có chỉ dẫn lỗi thời chưa QA dữ liệu, đã cập nhật theo artifact thật. Bộ tổng hợp result/ chưa cập nhật external20/RAM mới; không ghi đè bằng chứng của phiên khác.
- scripts/benchmark_local_api.py bổ sung GetProcessMemoryInfo Windows bằng ctypes với kiểu HANDLE/pointer Windows64. Peak working set tính cả import/load model/TestClient, không gồm browser. Không cài dependency mới; ngoài Windows báo rõ chưa hỗ trợ phép đo này.
- Benchmark --model CLIP cache, --training checkpoint reviewed seed42, --output reports/results/G7_cpu_memory_benchmark_20261027.json; HF_HUB_OFFLINE=1, OMP/MKL=4: exit0, PASS 20 request warm mỗi batch1/6, concurrency5 delta0; p95 237,518/856,789 ms; peak working set 1.107.554.304 bytes = 1056,246 MiB. Chạy bổ sung vì lần trước thiếu RAM; không chạy lại quality/training.
- Tạo reports/model_card.md và docs/G7_ACCEPTANCE.md: nguồn/revision, metrics thật và giới hạn, kịch bản UAT. Giấy phép tái phân phối chưa xác minh, không giả định được phép. README cập nhật trạng thái và liên kết.
- git diff --check README/script/nhật ký PASS. Không chạy lại test app do không thay inference/API/UI; benchmark thật kiểm nhánh đo RAM mới. G7 còn máy sạch toàn stack, license, khóa release/holdout và review/UAT/demo. Không tuyên bố chất lượng đạt từ runtime PASS.

## 2026-10-27 — Checkpoint kiểm môi trường sạch toàn stack

- Tạo venv mới `.cache/g7-clean-20261027/venv` (không system-site-packages) và bản frontend source riêng, không copy node_modules. npm ci --offline --no-audit --no-fund PASS (20 package); Vite production build PASS (2,07 giây), chạy ngoài sandbox do hạn chế esbuild đã biết.
- Cài Python từ G0 lock + API trong sandbox FAIL không tìm thấy certifi; retry ngoài sandbox resolve được các package từ cache/index. Tại checkpoint này pip đang cài, chưa ghi PASS cho backend/browser.
- Phát hiện thiếu bước PyArrow trong hướng dẫn máy mới: predictor import qa.py có dependency PyArrow. Thêm requirements-web-win-cpu.txt gồm G0 lock/API/data và hướng dẫn cài mới trong docs/WEB_LOCAL.md. Không thay code model hoặc checkpoint.
- Chuẩn bị config Playwright riêng dùng venv mới/backend thật, frontend node_modules mới; dùng browser/CLIP/artifact có sẵn, không tải dataset hoặc checkpoint. Kết quả này sẽ là môi trường dependency sạch trên cùng máy, không được gọi là nghiệm thu trên máy vật lý thứ hai. Không ghi đè screenshot/test evidence cũ.

## 2026-10-27 — Môi trường dependency sạch toàn stack PASS

- Pip cài xong G0 lock/API và bổ sung requirements-web-win-cpu.txt (PyArrow21); pip check PASS, 45 package ghi trong reports/results/G7_clean_packages_20261027.txt. Venv include-system-site-packages=false; không copy site-packages/node_modules từ môi trường cũ.
- `.cache/g7-clean-20261027/venv/Scripts/python.exe -X utf8 -m pytest tests/integration/test_api.py tests/unit/test_artifact_review.py -q -p no:cacheprovider --basetemp .cache/g7-clean-20261027/pytest`: exit0, 17 PASS/70,62 giây; 1 deprecation warning AnyIO.
- Frontend sạch: npm ci offline PASS20 package, Vite build PASS2,07 giây. Playwright config local dùng venv mới, HF offline, CLIP/head đã review; exit0, 1 PASS30,4 giây (test4,5 giây), không mock API. Screenshot reports/figures/G7-clean-real-model-20261027.png; report G7_clean_stack_20261027.json.
- Đã cập nhật docs/WEB_LOCAL.md và G7_ACCEPTANCE.md. Phạm vi đúng: dependency sạch trên cùng máy, dùng browser/artifact có sẵn; chưa nghiệm thu máy vật lý thứ hai hoặc tải/review artifact lại. Không chạy lại training/full-data QA.
- Tiếp theo: kiểm giấy phép/bàn giao artifact, khóa release và test holdout theo giao thức, người dùng review/UAT/demo. Model vẫn seed42, chất lượng external20 yếu được giữ trong model card; chưa DONE toàn dự án.

## 2026-10-27 — Khóa ứng viên và đánh giá holdout một lần

- Kiểm official dataset card hiện tại: Apache-2.0; CLIP repository: MIT. README CLIP đúng revision đọc được, dataset README theo revision không truy cập được qua web. Ghi phạm vi và nguồn trong reports/SOURCES_AND_LICENSES.md; không giả định đã xác minh quyền ảnh Muse AI khi chưa có URL dịch vụ.
- Thêm scripts/evaluate_holdout.py, tests/unit/test_holdout.py. Hai ca gate (hash/path tamper và output tồn tại) PASS7,38 giây. Không sửa pipeline training, không fit/scaler/seed selection theo test.
- Tạo configs/holdout_seed42_20261027.json trước tính metric: model/scaler/manifest/embedding/lock hashes, evaluator/metrics code hashes, primary42/MLP, gap0,5, tie credit0. Công khai đã xem external20 nhưng giữ nguyên checkpoint.
- Chạy scripts/evaluate_holdout.py --root .cache/reviewed-training-20261020T174855207187Z --protocol configs/holdout_seed42_20261027.json --output reports/results/G7_holdout_seed42_20261027.json: exit0. 1.440 cặp/240 prompt test, hash trước/sau PASS. MLP MAE0,791899/RMSE0,966854/Spearman0,437097/pairwise0,670466; 1.930 pair eligible. Mean/Ridge/cosine cùng được báo, không chọn model lại.
- Tạo báo cáo .md, cập nhật model card và G7_ACCEPTANCE. Sửa câu cảnh báo predictor để nói đúng bảng web là validation/chưa nghiệm thu release, bỏ khẳng định holdout chưa chạy đã lỗi thời; không đổi output score/receipt/metrics artifact. Kiểm diff whitespace PASS. Không chạy lại model/training chỉ vì sửa câu cảnh báo.
- Tiếp theo cần người dùng/nhóm review kết quả, UAT/demo theo docs/G7_ACCEPTANCE.md; URL Muse AI để kiểm điều khoản nếu bàn giao ảnh. Dependency sạch chỉ trên cùng máy; nghiệm thu máy thứ hai và release không tự đánh dấu PASS. Không chạy holdout lại hoặc cải thiện theo test đã mở.

## 2026-10-27 — Cập nhật nguồn Muse và kiểm cảnh báo sau holdout

- Người dùng xác nhận URL https://muse.ai/. Cập nhật source_url_or_reference trong samples.csv, không đổi prompt/ảnh/nhãn. Hash samples trong báo cáo external20 là bản tại thời điểm chạy, trước bổ sung URL; không ghi đè bằng chứng cũ hoặc tính lại model.
- Đọc link Terms chính thức từ trang muse.ai/business: https://muse.ai/terms yêu cầu đăng nhập, không xác minh được quyền output qua công cụ web. Ghi giới hạn trong SOURCES_AND_LICENSES.md; không yêu cầu mật khẩu và không dùng Connector Terms để suy ra quyền ảnh.
- Test artifact cũ kiểm từ holdout trong cảnh báo đã không còn phù hợp. Cập nhật assert validation/chưa nghiệm thu release; pytest test_reviewed_head_loads_without_development_override **1 PASS45,49 giây**, exit0. Không đổi receipt/score/metric model.
- Phần kỹ thuật holdout đã hoàn tất; chờ nhóm thực hiện UAT và review báo cáo, không tự ký nghiệm thu.

## 2026-10-27 — Chạy demo trên máy và chụp 9 ảnh

- Người dùng yêu cầu thao tác local theo UAT/demo và chụp kết quả. Thêm frontend/playwright.demo.config.js và tests-demo/uat.spec.js chạy Chromium có cửa sổ, API/model thật trên server đang chạy, không restart phiên người dùng hoặc dùng mock.
- Sửa 2 câu frontend còn ghi holdout chưa chạy; bảng vẫn là validation. Lệnh Playwright config demo exit0: **1 PASS20,8 giây**, test14,4 giây; 9 screenshot, evidence.json có score/rank thực và human_acceptance=PENDING.
- Thư mục reports/figures/UAT-2026-10-27T08-50-13-260Z, gallery index.html; biên bản reports/results/G7_demo_20261027.md. Đã xem screenshot03/09: rõ ảnh/prompt/score. API rank khớp score, nhưng model xếp ô tô4,633791 cao hơn táo4,072926 khi prompt yêu cầu táo. Ca ô tô/xe đạp cũng chấm4,662652 dù nhãn1.0. Ghi lỗi chất lượng, không coi runtime PASS là quality PASS.
- Chấm đơn/so sánh cùng prompt/follow-up/metrics, chặn prompt rỗng/file text/7ảnh đều có screenshot. Không ghi session token. Đây là agent thực hiện demo theo ủy quyền, không ký thay review độc lập hoặc giả video5phút.
- Cần người dùng review gallery và quyết định nghiệm thu demo với giới hạn hay mở vòng cải thiện model mới; không tự tuning theo holdout đã mở.

## 2026-10-29 — Tiếp tục chẩn đoán lỗi model sau demo

- Đọc kế hoạch/test/nhật ký và kiểm Git: HEAD619e761; nhiều source/tài liệu/bằng chứng từ các phiên27/10 chưa commit, giữ nguyên. Không stage ZIP/notebook/ảnh người dùng; không reset các thay đổi hiện có.
- Thêm scripts/diagnose_prompt_sensitivity.py, chạy CLIP local + head đã review, hai ảnh đã biết × bốn prompt. Exit0; output reports/results/G7_prompt_sensitivity_20261029.json. Hash ảnh trước/sau khớp; predictor vs direct head max delta0, không qua UI/session.
- Ảnh ô tô: score4,633791(táo),4,700003(ô tô),4,662652(xe đạp),4,713710(phi hành gia); range0,079919. Cosine tương ứng0,167455/0,236960/0,175912/0,055483. Đây là chẩn đoán mẫu đã thấy, không thêm metric chất lượng độc lập hoặc đọc lại test holdout.
- Báo cáo .md phân biệt quan sát với giả thuyết head phụ thuộc tín hiệu ảnh; chưa chứng minh nguyên nhân training. Code hiện nối text/image, không có cosine/product/distance explicit; không tự đổi kiến trúc hoặc deploy model khác.
- docs/MODEL_IMPROVEMENT_PLAN.md đề xuất cosine regression và features tương tác fit train/so validation, cần bộ độc lập mới trước tuyên bố cải thiện sau khi đã mở test. Chưa chạy training/download hoặc sửa nhãn/checkpoint. G7 còn quyết định review/quality acceptance của nhóm.

## 2026-10-29 — Vòng cải thiện đã được người dùng cho phép

- User yêu cầu tiếp tục tới kết quả ổn định. Thêm interaction_features.py, experiment_interactions.py và check_interaction_candidates.py; không đổi predictor/web/checkpoint đang phục vụ. Fit/scaler chỉ train, chọn theo validation; holdout không đánh giá lại.
- Hai test feature PASS0,29 giây; sau thêm hybrid, 2 PASS0,26 giây. Chạy 2 feature ×3seed tại .cache/interactions-20261029, sau đó hybrid×3seed tại .cache/hybrid-20261029: exit0, reload mọi head delta0. Check hash manifest/embedding/data lock trước train. Không tải dataset/model.
- MLP validation mean±std: cosine0,923569±0,001431; interaction0,836740±0,001509; hybrid0,780171±0,005307. Baseline cũ0,771642±0,002564. Không chọn seed đẹp hoặc tự promote.
- Chạy candidate diagnostics 18 ứng viên Ridge/MLP (trong đó Ridge lặp seed cho cùng kết quả), 20 ảnh đã thấy +8 tổ hợp prompt: exit0. Cosine sửa thứ tự táo/ô tô nhưng validation kém; interaction/hybrid MLP vẫn sai ca này cả3seed. Bằng chứng G7_candidate_diagnostics_20261029.json và báo cáo G7_improvement_round1_20261029.md. Đây là dữ liệu development đã thấy, không metric độc lập mới.
- Tạo data/development40/pairs.csv (40 khóa duy nhất, đường dẫn ảnh tồn tại) và rate.html để chấm/xuất CSV đúng cột. Không điền nhãn; cần người dùng chấm thật các cặp bổ sung. Bộ này là development, ảnh external20 không còn được coi là kiểm chứng độc lập cho model mới. Trước nghiệm thu model mới cần tập ảnh/prompt mới chưa dùng điều chỉnh.
- Browser kiểm form xuất CSV PASS: 40 ca, header+40 dòng, ô điểm trống giữ nguyên, mã TEST_NOT_HUMAN chỉ trong download tạm đã đóng cùng browser; không ghi vào dữ liệu người chấm. Sửa escape newline/BOM trước kiểm để tránh lỗi CSV. Trang không tự lưu khi đóng, README hướng dẫn tải CSV trước khi rời.
- Kết quả chưa đủ để thay baseline; dừng các thử cấu hình lặp vô hạn vì thiếu bằng chứng cho cải thiện. Nhiệm vụ tiếp theo phụ thuộc nhãn bổ sung và kiểm chứng độc lập; không tự gọi G7 DONE.

## 2026-10-29 — Tự tạo weak negatives theo ủy quyền, ứng viên tạm đạt

- Người dùng cho phép agent tự tạo/đánh giá/test đến kết quả tạm chấp nhận. Kiểm working tree và đọc kế hoạch/test/nhật ký; giữ thay đổi cũ và các file người dùng. Không yêu cầu nhãn development40 để chặn thử nghiệm weak supervision; không điền nhãn máy vào file người chấm.
- Thêm src/training/synthetic_negatives.py, tests/unit/test_synthetic_negatives.py và scripts/experiment_synthetic_negatives.py. Cặp tổng hợp chỉ lấy từ train, khác nhóm và text similarity<0,5; target1 ghi rõ synthetic_assumption_not_human. Protocol/checksum/source indices tại .cache/synthetic-negatives-20261029; không ghi đè checkpoint cũ.
- pytest test_synthetic_negatives: **2PASS/0,44s**, exit0. Training tỷ lệ10%/25%/50% ×seed42/43/44: exit0,9runs;27head reload delta0. Lệnh dùng .venv/Scripts/python.exe -X utf8, OMP/MKL/OPENBLAS4, root reviewed-training-20261020T174855207187Z. Summary: reports/results/G7_synthetic_training_20261029.json.
- check_interaction_candidates với experiment mới: exit0, CLIP thật offline; reports/results/G7_synthetic_diagnostics_20261029.json. Mọi MLP sửa cả ba ordering checks; **không cấu hình đơn nào đạt toàn bộ ngưỡng ở cả ba seed**. Không hạ ngưỡng hoặc chọn seed đẹp.
- Đăng ký và kiểm riêng ensemble trung bình đều cả ba seed cho cả ba tỷ lệ, giữ nguyên ngưỡng sai số; scripts/check_synthetic_ensembles.py exit0. Ensemble25% đạt gate phát triển: validation MAE0,758046; external20 đã thấy MAE1,145833/Spearman0,320541;3/3ordering. Các ensemble10%/50% FAIL ngưỡng external20. Kết quả/checksum và batch-single delta<1e-5: G7_synthetic_ensembles_20261029.json. Đây là ứng viên sau quan sát dao động seed, không làm thay đổi kết luận FAIL của cấu hình đơn.
- Báo cáo G7_improvement_round2_20261029.md và cập nhật docs/MODEL_IMPROVEMENT_PLAN.md. Giảm external20MAE khoảng21,3%; lỗi ô tô/xe đạp4,663→1,322. **PASS_WITH_LIMITATIONS chỉ ở development**, chưa ổn định tổng quát; external20 đã dùng chọn mô hình, nhãn tổng hợp có thể sai. Holdout không đánh giá lại; không tải dataset/model hoặc sửa ratings.
- Kiểm cú pháp3Python và parse các JSON kết quả PASS. git diff --check toàn working tree báo trailing whitespace ở PROJECT_PLAN.md dòng3 (Markdown hard break từ thay đổi có sẵn, giữ nguyên); kiểm diff riêng nhật ký/kế hoạch cải thiện PASS.
- Baseline web chưa thay; không chạy lại các test API/UI không liên quan. G7/release chưa DONE. Bước tiếp theo: bộ đánh giá độc lập mới và review; nếu tích hợp ensemble cần loader/receipt/version/metrics riêng, E2E và benchmark API. Không cần chạy lại Kaggle cho vòng thử CPU này. Source và báo cáo mới chưa commit/push.

## 2026-10-30 — Tiếp nhận bộ20ảnh v2; chờ xác nhận nguồn bảng chấm

- Người dùng gửi data/image_eval_dataset_v2_20_anh. Đọc kế hoạch/test/nhật ký và kiểm Git; giữ nguyên ảnh, prompts.csv và ratings_simulated_3_students.csv. Chưa thay ứng viên ensemble25% đã chốt ngày29/10.
- Thêm scripts/audit_external_v2.py; chạy `.venv/Scripts/python.exe -X utf8 scripts/audit_external_v2.py`: exit0, **PASS_STRUCTURE**.20PNG giải mã thành công, đúng giới hạn upload,20prompt khác nhau,60khóa ảnh/người hợp lệ, đủ Hoan/Huy/An, điểm nguyên1–5. Không trùng byte giữa20ảnh hoặc với external20 cũ; không chứng minh không có ảnh gần giống bằng hash.
- Bằng chứng reports/results/G7_external_v2_intake_20261030.json có checksum CSV/ảnh.54điểm5 và6điểm4; cả ba người cùng điểm ở từng ảnh. Tên file có simulated nên đã hỏi nguồn điểm (tự chấm độc lập / AI mô phỏng / một người chép ba tên). Không kết luận giả chỉ từ tên hoặc sự trùng điểm.
- **Inference NOT RUN; nghiệm thu BLOCKED chờ xác nhận nguồn nhãn.** Không đưa dự đoán ra trước khi xác định có cần chấm lại để tránh ảnh hưởng điểm. Nếu là nhãn mô phỏng, chỉ dùng kiểm kỹ thuật/minh họa, không gọi là đánh giá độc lập bởi ba người.
- Bộ mới chỉ có điểm4/5, mỗi prompt một ảnh: có thể đo hồi quy khi nguồn nhãn hợp lệ, nhưng chưa kiểm được từ chối mismatch nặng hoặc ranking cùng prompt. Không tự thêm nhãn thấp hoặc yêu cầu tạo lại ảnh. Nhiệm vụ tiếp theo: nhận xác nhận nguồn nhãn rồi khóa giao thức so baseline với ensemble25%, không train/tune trên bộ mới hoặc mở lại holdout GenAI-Bench.

## 2026-10-30 — Người dùng xác nhận bảng v2 là AI/mô phỏng

- Người dùng xác nhận ratings_simulated_3_students.csv là điểm do AI/mô phỏng tạo. Không coi tên Hoan/Huy/An trong file là bằng chứng ba người chấm; không dùng nhãn này nghiệm thu độc lập hoặc tuyên bố chất lượng model.
- Giữ nguyên CSV gốc và ảnh. Tạo data/image_eval_dataset_v2_20_anh/rating_provenance.json ghi xác nhận, cùng ratings_human_blank.csv gồm60dòng, ba tên người chấm và điểm/nhận xét để trống. Kiểm đọc lại60dòng và toàn bộ điểm trống **PASS**, exit0. Không chép nhãn AI sang bảng người chấm.
- Inference tiếp tục NOT RUN để giữ việc chấm mới không bị dự đoán tác động. Có thể dùng lại20ảnh; không cần tạo lại ảnh hoặc chạy Kaggle. Nghiệm thu độc lập BLOCKED đến khi có nhãn thật; nếu người chấm đã xem nhãn AI cần khai báo giới hạn đó, không gọi là chấm mù hoàn toàn.

## 2026-10-30 — Thử đổi prompt trên20ảnh v2 theo yêu cầu

- User cho phép chạy kiểm độ nhạy bằng prompt sửa sai, giữ ảnh. Thêm scripts/check_v2_prompt_changes.py;20prompt đổi một chi tiết +20prompt không liên quan, cùng20prompt gốc =60cặp inference. Protocol ghi trước chạy, ensemble25% cố định3seed so baselineMLP42 và raw cosine. Không sử dụng ratings mô phỏng, không train hoặc mở lại holdout.
- Kiểm20phép thay duy nhất PASS. Chạy Python .venv/HF offline/OMP-MKL4 exit0; hash checkpoint khớp, ảnh trước/sau không đổi. Evidence reports/results/G7_v2_prompt_changes_20261030/{protocol.json,result.json,scores.csv,README.md}.
- Đổi1chi tiết: baseline12/20,ensemble17/20,cosine17/20 có điểm gốc cao hơn; ensemble chỉ9/20giảm≥0,25điểm. Đổi nội dung không liên quan: baseline10/20,ensemble20/20,cosine20/20. Đây là expected-order diagnostic, không accuracy tổng quát hoặc ranking nhiều ảnh cùng prompt.
- Xem trực tiếp05/08/15 xác nhận2cam/5vịt/ôđóng; ensemble vẫn ưu tiên3cam/3vịt/ômở. Giữ ba lỗi trong báo cáo. Execution PASS nhưng chưa nghiệm thu chất lượng toàn bộ; không đổi model web. Chưa có nhãn1–5người chấm được xác minh để tính MAE độc lập. Bước tiếp theo: review giới hạn/ứng viên và chuẩn bị artifact/API nếu quyết định tích hợp thử; không tự tuning theo v2 rồi gọi v2 là test độc lập.

## 2026-10-30 — Thay web sang ensemble thử nghiệm và chụp demo mới

- User yêu cầu thay model web, mở và test/chụp kết quả. Thêm src/inference/ensemble.py, configs/ensemble_trial.json; configured_app chọn ensemble khi có PROMPTALIGN_ENSEMBLE_CONFIG và ALLOW_DEVELOPMENT=1. Giữ baseline receipt/encoder checks, kiểm hash báo cáo và3head, dimension hybrid; không ghi đè baseline. UI hiển thị rõ thử nghiệm và metrics validation riêng ensemble25, baseline là đối chứng cũ.
- tests/unit/test_ensemble_trial.py + tests/integration/test_api.py: **13PASS/8,92s**,1AnyIO deprecation. Frontend build sandbox FAIL do esbuild đọc thư mục cha; ngoài sandbox **PASS/3,17s**. Một lệnh sửa UI qua shell lỗi quoting trước khi ghi file, đã dùng apply_patch; không thay dữ liệu.
- Khởi động backend/frontend hidden: logs .cache/web-ensemble-20261030, backend wrapper14820/uvicorn19980, frontend828; health model_ready=true, ensemble25-d5cf6e89a7ea. URL127.0.0.1:5173. Không có server uvicorn/vite cũ lúc khởi động.
- Thêm frontend/tests-demo/ensemble.spec.js; Chromium headed thật qua API/model: **1PASS/15,9s**,test12,5s.9screenshot và evidence.json/gallery tại reports/figures/Ensemble-2026-10-30T07-31-24-391Z. Đã xem trực tiếp screenshot03/05/06, nội dung và version đúng.
- Web trả táo4,3443 so ôtô1,8019 cho prompt táo; follow-up đúng ảnh2; ôtô với prompt xeđạp1,3225; dashboard ensemble validationMAE0,758; prompt rỗng bị chặn. Chụp cả lỗi đếm cam còn tồn tại:2cam3,6291,3cam3,8193. Runtime PASS_WITH_KNOWN_MODEL_LIMITATIONS, không giả chất lượng hoàn hảo hoặc human acceptance.
- docs/WEB_LOCAL.md có cách bật và rollback; baseline còn nguyên. Chưa benchmark đầy đủ latency/RAM/concurrency của ensemble; chưa review nghiệm thu release. Source/evidence mới chưa commit/push; không upload ảnh. Bước tiếp theo: người dùng xem web/gallery, review giới hạn; nếu tiếp tục bàn giao cần kiểm hiệu năng ensemble và gói artifact riêng.

## 2026-10-30 — Quay lại mô hình cũ theo yêu cầu

- User yêu cầu rollback web. Xác minh backend ensemble PID19980/wrapper14820 rồi dừng đúng hai tiến trình; giữ frontend828. Khởi động backend baseline với PROMPTALIGN_ENSEMBLE_CONFIG không đặt, ALLOW_DEVELOPMENT=0 và checkpoint reviewed seed42 cũ. Không xóa code/checkpoint/evidence ensemble.
- Backend wrapper mới3180; log .cache/web-baseline-rollback-20261030-143744. Health **PASS**, model_version=mlp-b8dba09efa0e; HTTP evaluate ảnh20/promptxeđạp trả4,662652 như baseline lịch sử. Evidence reports/results/G7_baseline_rollback_20261030.json. Đây là xác minh rollback, không phải quality PASS.
- Web127.0.0.1:5173 hiện dùng baseline. Restart backend đã xóa session RAM; cần tải lại trang nếu còn hiển thị hội thoại ensemble cũ. Thử nghiệm ensemble chỉ còn lưu để tham khảo, không đang phục vụ.

## 2026-10-30 — Tài liệu yếu tố chấm điểm và lịch sử training

- Theo yêu cầu người dùng, tạo docs/SCORING_AND_TRAINING.md: rubric theo đối tượng/số lượng/thuộc tính/vị trí/hành động/bối cảnh/chi tiết, thang1–5 và phân biệt rubric người chấm với điểm tổng thể MLP. Không gán trọng số tiêu chí giả hoặc mô tả web có detector/OCR riêng.
- Đối chiếu model card, G3_full_training_review.json và code train/head. Nêu rõ CLIP pretrained frozen; Ridge/MLP đã train trên embeddings GenAI-Bench; Kaggle T4 trích embeddings, CPU trong Kaggle fit head, vòng synthetic/ensemble sau chạy CPU local. Web hiện baseline sau rollback. Không gọi nhãnAIv2 là ba người chấm độc lập.
- Chỉ thêm tài liệu, không đổi model/dữ liệu và không chạy lại training/test ML đã đạt. Tiếp theo giữ trạng thái release/review chưa nghiệm thu như nhật ký trước.

## 2026-10-30 — Checkpoint GPU trước khi sắp xếp thư mục

- Đã thêm device cpu/cuda cho fit_heads, Ridge solve/scaler CUDA, MLP CUDA, export CPU/parity≤1e-4; CLI train và Kaggle runner truyền --device. Môi trường local torch2.8.0+cpu, CUDA unavailable.
- Regression/Kaggle runner/trainingCLI:14PASS,1SKIP(CUDA thật),20,20s. Không có tiến trình train đang chạy; chưa chạy GPU thật, chưa tạo gói Kaggle mới, chưa push. Không khẳng định GPU cải thiện chất lượng hoặc hoàn tất yêu cầu GPU.
- Người dùng chuyển sang yêu cầu sắp xếp source và hồ sơ; giữ các thay đổi GPU chưa commit, không triển khai lên web. Sau sắp xếp, phần còn lại của yêu cầu GPU là kiểm CUDA thật và chuẩn bị handoff Kaggle.

## 2026-10-31 — Kiểm GitHub đã merge và chạy bản mới

- User yêu cầu kiểm PR đã merge/tải chạy. Remote main=f22ee4034626fb37be2dd97caee6da7934073a16, mergePR#1 itm-gate. Clone riêng .cache/github-merged-20261031; root ởa33c9e3 và2file data người dùng đang sửa giữ nguyên. Không reset/pull ghi đè.
- Clone pytest156PASS/1SKIP CUDA/99,32s. Sửa một lỗi encoding subprocess **chỉ file test trong clone**;4test liên quan PASS25,77s sau fix. npmci20packages offline; frontend buildPASS1,63s. Python dùng môi trường workspace hiện có, không phải clean install.
- User cho phép tải BLIP Salesforce/blip-itm-base-coco;7file/revision/hash đúng receipt. Evidence BLIP_download_20261031.json. Không tải dataset hoặc chạy holdout/training.
- Web mới đang chạy code từ clone với MLP reviewed+BLIP CPU thật, version mlp-b8dba09efa0e-gate_sqrt-bed8ad38cb2d. Browser5ca PASS,5screenshot+gallery/evidence tại project_records/reports/figures/Merged-20261031-BLIP. Ôtô/promptxeđạp4,662652→1,255516; tiếng Việt bỏ gate có cảnh báo;2cam/3cam vẫn điểm cao, không gọi qualityDONE.
- Biên bản chi tiết project_records/reports/results/G7_merged_run_20261031.md. Metrics UI vẫn baseline, chưa hiển thị metric fused riêng. Bộ v2 mô phỏng không dùng nghiệm thu. Web127.0.0.1:5173, logs .cache/merged-web-20261031. Source ứng dụng đúng merge; test encoding fix chưa commit/push. Bước tiếp theo: review/đánh giá external20 và metrics gate, không tự mở lại holdout.

## 2026-10-31 — Kế hoạch báo cáo học thuật cuối kỳ

- Theo yêu cầu người dùng, tạo `project_records/REPORT_PLAN.md`: tên đề tài đề xuất, RQ1–RQ3, đề cương sáu chương khoảng 30–40 trang, phương pháp, bảng/hình, bản đồ bằng chứng, thứ tự viết và checklist. Phân công Hoan/Huy/An chỉ là đề xuất.
- Đánh dấu `project_records/result/PLAN_BAO_CAO.md` là bản lịch sử và dẫn sang kế hoạch mới. Giữ kế hoạch phát triển gốc và các bằng chứng thực nghiệm.
- Đối chiếu Git status, danh sách artifact và hồ sơ đã đọc. Nêu rõ head gốc/PR/web khác nhau, nhãn v2 mô phỏng, lịch sử dùng lại test/external20, CPU/GPU thực tế và giới hạn gate. Không nâng trạng thái nghiệm thu hoặc tuyên bố cải thiện có ý nghĩa thống kê.
- Lệnh kiểm tra: `git status --short`, liệt kê results ở root và clone; kiểm tra UTF-8, cấu trúc đề cương và liên kết chuyển hướng bằng Python. Không chạy lại ML/E2E vì chỉ thay tài liệu; không commit/push.
- Một lần apply_patch thay toàn file bằng delete/add cùng đường dẫn bị từ chối trước khi ghi; chuyển sang tạo kế hoạch hiện hành ở cấp project_records và giữ bản cũ có cảnh báo.
- Bước tiếp theo: chốt thông tin môn/mẫu báo cáo, tập hợp bằng chứng gate từ clone vào hồ sơ bền vững với checkpoint/commit/checksum, rồi viết chương 3. Chưa viết bản báo cáo đầy đủ; chưa xác minh danh mục tài liệu học thuật mới.

## 2026-10-31 — Soạn báo cáo học thuật LaTeX tiếng Việt

- Đã đọc writing_guidelines.md cùng kế hoạch/test/nhật ký và đối chiếu source, artifact, Git status. Người dùng xác nhận tự bổ sung logo/thông tin bìa sau; tạo ảnh giữ chỗ logo.png, phenikaa_template_cover.tex và metadata.tex, không giả mẫu trường chính thức.
- Tạo project_records/academic_report/: main.tex report 12pt, Times New Roman/fallback, lề theo yêu cầu, giãn dòng 1,5, phần đầu số La Mã; sáu chương nội dung, tóm tắt, phân công dự kiến, thuật ngữ, phụ lục, BibTeX IEEEtran. Đã mở nguồn chính để đối chiếu 13 tài liệu tham khảo; SOURCES_VERIFIED.md lưu URL.
- Viết chi tiết QA, định danh cặp, group split bằng hash, trích đặc trưng frozen, scaler train-only, Ridge, MLP full-batch/Adam/MSE/early stopping, artifact và BLIP gate. Giữ rõ lịch sử test/external20, nhãn v2 mô phỏng, khác head gốc/PR/web và CPU/GPU thực tế.
- Thêm code/scripts/capture_report.mjs; chụp ba ca thực bằng Playwright ở model mlp-b8dba09efa0e-gate_sqrt-bed8ad38cb2d: táo 4,068936; ô tô/prompt xe đạp 1,255516; hai cam/prompt ba cam 3,784131. PASS, lưu JSON API và screenshot toàn trang/vùng prompt-kết quả trong figures/. Đã xem ảnh mismatch toàn trang và ca đếm trích vùng.
- Thêm code/scripts/build_report_assets.py: sao lưu 14 artifact với SHA-256, giữ quy định viết, dựng bảng từ JSON và hai biểu đồ PDF vector từ kết quả thật. Ảnh PNG có 300 DPI và đủ pixel cho khổ in. Lỗi BOM CSV ban đầu đã sửa bằng utf-8-sig; chạy lại PASS. Không sửa ratings, không train hoặc mở lại holdout.
- Thêm code/scripts/validate_report.py: kiểm input, label/ref, citation, environment, caption, thứ tự tham chiếu hình/bảng, tệp ảnh, DPI và checksum; đóng ZIP kiểm CRC. Kết quả static PASS; 7 hình, 10 bảng, 13 nguồn được trích dẫn. Gói project_records/PromptAlign_Overleaf.zip tự chứa source/hình/bằng chứng, README hướng dẫn XeLaTeX.
- Tải Tectonic portable vào .cache/report-tools và công cụ matplotlib/PyMuPDF vào thư mục dependency riêng, không đổi venv ML. Lệnh biên dịch Tectonic đã bị automatic approval review từ chối trước khi chạy do hết usage limit của cơ chế duyệt; không phải kết luận hành động không an toàn. Không thử vượt qua chặn. PDF compile/Overleaf/visual layout: BLOCKED hoặc NOT RUN, ghi rõ trong README/VALIDATION.json; không tuyên bố có PDF đã biên dịch.
- Một số lệnh patch lỗi cú pháp/ngữ cảnh bị từ chối trước ghi, đã áp dụng lại bản sửa hợp lệ. Source và hồ sơ chưa commit/push. Kế hoạch báo cáo 30–40 trang là mục tiêu, chưa xác minh số trang khi chưa có PDF.
- Bước tiếp theo: upload ZIP lên Overleaf, chọn main.tex + XeLaTeX, biên dịch và xử lý lỗi/cảnh báo nếu có; kiểm PDF trực quan, điền bìa và xác nhận phân công. Không cần chạy lại huấn luyện để hoàn thiện báo cáo.

## 2026-10-31 — Tham khảo bài mẫu, lập kế hoạch sửa và xử lý lỗi Overleaf (đang kiểm)

- Đọc ZIP báo_cáo.zip từ Downloads bằng zipfile, chỉ đọc nội dung; không chạy generate_figures.py của bài mẫu. Lưu outline và checksum trong reports/results/REPORT_REFERENCE_REVIEW_20261031.json.
- Tạo REPORT_REVISION_PLAN.md: sáu chương theo mẫu, tách tổng quan/lý thuyết, chương tiếp theo gồm các giai đoạn với quá trình–vấn đề–giải pháp–kết quả; kế hoạch hình toàn trang và cổng kiểm PDF. REPORT_PLAN.md dẫn sang bản điều chỉnh. Tái cấu trúc nội dung toàn diện còn là bước kế tiếp, không đánh dấu hoàn tất.
- Giữ ZIP cũ ở PromptAlign_Overleaf_before_revision.zip. Sửa build_report_assets.py tạo nguyên tabular trong file con, sửa chương 5 input ngoài alignment để xử lý lỗi bottomrule/noalign trong ảnh người dùng. Bổ sung validator từ chối input nằm trong tabular.
- Thay ba hình đang chèn bằng ảnh _full.png, giữ cảnh báo/prompt/ảnh/điểm. capture_report.mjs bỏ việc chụp crop cho lần tiếp theo. Bỏ đoạn mô tả chi tiết công cụ hỗ trợ soạn thảo trong phụ lục; giữ provenance dữ liệu và nhãn mô phỏng.
- Static PASS sau sửa, chưa coi là compile PASS. Lần này escalation biên dịch được duyệt; Tectonic chưa có bundle, endpoint relay/direct timeout. Đã dùng mirror chính thức data1b, index 1,3MB và HTTP range cache local để tránh tải toàn bundle 2,88GB. Quá trình đang tải gói/ngắt từ và tạo format; không thay dependency ML.
- Tiến trình đang chạy: compile_report.py exec session 4325; prefetch_tex.py session 76058. Log .cache/report-tools/compile-academic_report.txt. Script check_report_pdf.py sẵn sàng kiểm đủ nội dung và render trang khi có PDF. Cần cập nhật kết quả cuối trước bàn giao; chưa tuyên bố PDF đầy đủ.

## 2026-11-01 — Ghép bìa và logo người dùng cung cấp

- Đọc 00_cover.tex từ Downloads, thay đề tài SRS bằng ReportTitle của PromptAlign; bỏ đường dẫn final_report/figures, dùng logo.png trong gói. Sao chép nguyên ảnh pka_logo.png, không sửa ảnh nguồn. Thêm TikZ calc cho khung, đặt lề riêng và restoregeometry sau titlepage.
- Điền metadata theo xác nhận: Nguyễn Như Hoàn / 23010001; Nguyễn Quang Huy / 23010454; Đỗ Văn An / 23010189. Bảng phân công dùng họ tên đầy đủ, vẫn ghi phân công dự kiến. Tên giảng viên của bài mẫu không tự áp dụng; học phần, lớp và giảng viên còn chỗ điền.
- File sửa: main.tex, metadata.tex, phenikaa_template_cover.tex, logo.png, frontmatter/contribution.tex, chapters/appendix.tex, README.md. Không thay dữ liệu/mô hình hoặc các bản giải nén người dùng đã có.
- compile_report.py PASS exit 0; check_report_pdf.py PASS: 39 trang, không lỗi LaTeX/ref/citation/overfull; 2 underfull cũ ở phụ lục. Xem trực quan trang 1 và 3: logo/khung/họ tên/MSSV đúng, bìa gọn một trang, không số trang; trang phân công có số La Mã i. validate_report.py PASS, ZIP CRC PASS. Không chạy lại ML tests.
- Bằng chứng: academic_report/BUILD_CHECK.json, VALIDATION.json, reports/figures/cover_checked_20261101.png. Bàn giao mới PromptAlign_Overleaf_cover_20261101.zip và PromptAlign_report_cover_20261101.pdf; giữ bản fixed cũ. Overleaf trực tiếp NOT RUN, dùng main.tex + XeLaTeX.
- Tiếp theo: P2/P3 của REPORT_REVISION_PLAN; thông tin học phần/giảng viên/lớp và phân công thật cần hoàn thiện trước nộp.

## 2026-11-01 — Xác nhận giảng viên và lớp học phần

- Người dùng cung cấp Phạm Tiến Lâm; Học máy nâng cao-1-1-26(N01). Điền metadata: giảng viên Phạm Tiến Lâm, học phần Học máy nâng cao, lớp giữ nguyên chuỗi người dùng. Không tự bổ sung học hàm/học vị.
- Cập nhật ghi chú phụ lục và README, biên dịch lại PASS exit 0; check_report_pdf PASS 39 trang, không lỗi/tràn lề; xem bìa đúng thông tin và không vượt khung. Static/ZIP CRC PASS. Hai underfull cũ không đổi; Overleaf trực tiếp NOT RUN.
- Cập nhật PromptAlign_Overleaf_cover_20261101.zip, PromptAlign_report_cover_20261101.pdf và ảnh cover_checked_20261101.png. Tiếp theo vẫn P2/P3 kế hoạch biên tập; phân công thật chưa xác nhận.

## 2026-11-01 — Kế hoạch thuyết trình học phần

- Tạo PRESENTATION_PLAN.md theo yêu cầu: giả định 15 phút trình bày + 5 phút hỏi đáp, 15 slide chính và 6 dự phòng; nội dung, thông điệp, hình/nguồn, thời lượng và phân công thuyết trình đề xuất Hoàn/Huy/An.
- Có tiến trình thực hiện, vấn đề/giải pháp, mô hình thực sự được train, kết quả gốc và gate tách biệt, external20 và ca lỗi đếm, demo 120 giây với phương án dự phòng; hướng rút gọn 10 phút. Giữ đúng CPU/GPU, nguồn nhãn và giới hạn dùng lại test.
- Đối chiếu chương kết quả, metadata, kế hoạch chỉnh báo cáo và Git status. Kiểm cấu trúc: 15 dòng slide, lịch 900 giây, UTF-8 và đường dẫn nguồn chính tồn tại PASS. Không chạy lại ML hoặc web chỉ để lập plan.
- Chưa tạo file slide/video, chưa rehearsal và chưa kiểm lại server. Tiếp theo: dựng slide theo plan, chuẩn bị ca so sánh và chạy thử có bấm giờ. Việc tái cấu trúc báo cáo P2/P3 vẫn còn theo REPORT_REVISION_PLAN.

## 2026-11-01 — Soạn slide Beamer cho Overleaf

- Tạo presentation/main.tex, assets/, sources/, README.md, SPEAKER_NOTES.md và code/scripts/check_slides.py. Gồm 15 slide chính + 6 hỏi đáp + 1 ảnh demo dự phòng, khổ 16:9, tiếng Việt; dùng logo/thành viên/học phần đã xác nhận. Ghi chú có thời lượng và phân công nói, không suy diễn đóng góp thực tế.
- Dùng số liệu/bảng/biểu đồ đã có; phân biệt test gốc, head PR, web và external20. Ảnh web nguyên trang từ bằng chứng 31/10, ghi rõ kết quả ghi trước. Không chạy lại training/test hoặc giả demo live. Chưa rehearsal/chụp ca so sánh nhiều ảnh mới.
- Biên dịch Tectonic/XeTeX PASS exit 0, 22 trang. Ban đầu sửa font hệ thống không tìm thấy bằng font TeX Gyre Heros gọi qua tên tệp, ký tự underscore nguồn, khoảng cách slide 8 và phần nguồn bị Beamer hiểu nhầm thành phụ đề. Kiểm trực quan mọi trang qua 4 ảnh tổng quan, xem riêng trang sửa 16/21.
- check_slides.py PASS: 22 trang, 16:9, không lỗi LaTeX, không thiếu glyph, không overfull; ZIP CRC PASS. Giải nén ZIP độc lập tại .cache/report-tools/slides-package-check và biên dịch PASS 22 trang. Overleaf trực tiếp NOT RUN.
- Bằng chứng presentation/BUILD_CHECK.json; .cache/report-tools/compile-presentation.txt; compile-slides-package-check.txt; ảnh kiểm tại .cache/report-tools/slides-review/. Bàn giao PromptAlign_Slides.pdf và PromptAlign_Slides_Overleaf.zip, kèm ghi chú SPEAKER_NOTES.md.
- Tiếp theo: rehearsal có bấm giờ, kiểm web đúng phiên bản trước demo và chuẩn bị ca so sánh nếu dùng. Kế hoạch biên tập báo cáo P2/P3 vẫn còn, không coi tạo slide là hoàn tất báo cáo.

## 2026-11-02 — Đổi màu tiêu đề và bỏ chữ chân slide

- Theo yêu cầu, sửa presentation/main.tex: thanh tiêu đề nền xanh navy #18316B, chữ trắng; bỏ dòng PromptAlign AI | Học máy nâng cao ở footline, giữ số trang. Tiêu đề trang mở đầu cũng dùng nền xanh/chữ trắng.
- Biên dịch Tectonic/XeTeX PASS exit 0; chạy từ code/ `../.venv/Scripts/python.exe -X utf8 scripts/check_slides.py` PASS: 22 trang, không lỗi/thiếu glyph/overfull, ZIP CRC PASS. Xem đủ 22 trang qua ảnh tổng quan sau thay đổi.
- Cập nhật PromptAlign_Slides.pdf, PromptAlign_Slides_Overleaf.zip và presentation/BUILD_CHECK.json. Không sửa nội dung hoặc chạy lại test ML. Overleaf trực tiếp NOT RUN; vẫn chọn main.tex + XeLaTeX.
- Tiếp theo: rehearsal/demo theo kế hoạch; tái cấu trúc báo cáo P2/P3 vẫn chưa hoàn tất.

## Mẫu ghi cho nhóm công việc tiếp theo

- Ngày / giai đoạn / nhiệm vụ:
- Trạng thái repository trước khi làm:
- File tạo hoặc sửa:
- Lệnh chạy và kết quả thực (PASS/FAIL/SKIP, exit code):
- Bằng chứng:
- Lỗi và cách xử lý:
- Trạng thái nghiệm thu (PASS / FAIL / BLOCKED / NOT RUN):
- Review còn thiếu:
- Nhiệm vụ chưa nghiệm thu đầu tiên và bước tiếp theo:

## 2026-11-01 — Hoàn tất sửa kỹ thuật và kiểm gói báo cáo

- Tiếp tục từ checkpoint biên dịch, không chạy lại training/test mô hình. Giữ nguyên các thay đổi dữ liệu của người dùng và thư mục PromptAlign_Overleaf đã giải nén trước đó.
- Kế hoạch chỉnh nội dung: `project_records/REPORT_REVISION_PLAN.md`, dựa trên cấu trúc bài mẫu người dùng gửi. Vòng tái cấu trúc toàn bộ chương vẫn PLANNED; không coi sửa lỗi PDF là hoàn tất biên tập.
- Sửa bảng trong `academic_report/tables/` thành tabular hoàn chỉnh và input ngoài alignment; cập nhật generator/validator. Ba hình giao diện dùng ảnh toàn trang. Bỏ mô tả cụ thể công cụ hỗ trợ soạn thảo; giữ nguồn nhãn/dữ liệu đúng thực tế.
- Sửa định dạng checksum ở appendix để không tràn lề. Cập nhật README, thêm `code/scripts/check_report_pdf.py`. Phép kiểm tiêu đề bỏ khoảng trắng khi so khớp vì PDF extractor ghép một số từ tiếng Việt; đã đối chiếu nội dung và hình trang thực tế.
- Lệnh `.venv/Scripts/python.exe -X utf8 .cache/report-tools/compile_report.py`: PASS exit 0, Tectonic 0.17.0/XeTeX. PDF 39 trang; không lỗi LaTeX, không ref/citation thiếu, không overfull. Hai underfull tại phụ lục đã xem và chấp nhận về bố cục. Cảnh báo UTF-8 trong package algorithm2e không sinh lỗi thiếu glyph nội dung. Font Times New Roman được đọc từ Windows; Overleaf có fallback TeX Gyre Termes.
- `check_report_pdf.py`: PASS exit 0, đủ tiêu đề chương, tài liệu tham khảo, phụ lục và các metric kiểm tra. Xem trực quan các trang PDF 24, 27, 31, 32, 38, 39: bảng/biểu đồ, ba screenshot toàn trang và phụ lục không bị cắt/tràn. Không tuyên bố đã đọc duyệt từng câu toàn báo cáo.
- `validate_report.py`: PASS exit 0, 18 file TeX, 13 tài liệu đều được trích, 65 nhãn, 26 tham chiếu, 7 hình, 10 bảng; ZIP CRC PASS.
- Giải nén ZIP vào `.cache/report-tools/zip-verify-20261101`, biên dịch độc lập: PASS exit 0, PDF 39 trang, kiểm nội dung PASS. Sau cập nhật README/metadata kiểm tra, đối chiếu toàn bộ đầu vào TeX/Bib/ảnh/evidence với bản đã biên dịch: trùng khớp.
- Bằng chứng: `academic_report/BUILD_CHECK.json`, `VALIDATION.json`, `reports/results/REPORT_PACKAGE_CHECK_20261101.json`; log tại `.cache/report-tools/compile-academic_report.txt` và `compile-zip-verify-20261101.txt`.
- Bàn giao: `project_records/PromptAlign_Overleaf_fixed_20261101.zip`, `project_records/PromptAlign_report_checked_20261101.pdf`. Overleaf trực tiếp NOT RUN; hướng dẫn chọn main.tex và XeLaTeX trong project mới.
- Tiếp theo: P2/P3 trong REPORT_REVISION_PLAN — tách tổng quan/lý thuyết, tổ chức chương triển khai theo các giai đoạn, bổ sung vấn đề–giải pháp–kết quả và hình luồng so sánh. Sau biên tập phải biên dịch/kiểm PDF lại. Logo, thông tin bìa và phân công thật chờ người dùng điền theo quyền đã cấp.
