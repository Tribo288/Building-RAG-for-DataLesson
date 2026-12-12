# Ngữ cảnh RAG — 2026-12-12

## Đã triển khai

- `src/lib/rag/chunker.py`: làm sạch văn bản và chia thành các chunk.
- `src/lib/rag/embeddings.py`: tạo embedding bằng Gemini; mặc định 768 chiều.
- `src/lib/rag/vector_store.py`: `SupabaseVectorStore` dùng REST API để chèn chunk và tìm kiếm vector.
- `src/app/api/ingest.py`: hàm `ingest_document` nối chunking, embedding và lưu chunk kèm metadata.
- `src/app/api/chat.py`: `chat` và `stream_chat` nối embedding câu hỏi, tìm kiếm nguồn, Gemini generation dạng stream và xác thực citation.
- `src/app/main.py`: FastAPI entry point, cung cấp `/healthz`, `/api/ingest` và `/api/chat`; chat trả SSE `token`/`done`/`error`.
- `src/components/AiTutorChat.tsx`: component React độc lập hiển thị hội thoại và nguồn, chờ endpoint `/api/chat`.
- `requirements.txt`: khai báo FastAPI và Uvicorn để chạy backend.
- `render.yaml`: blueprint Render cho service `datalesson-rag-api`, build bằng `pip`, chạy Uvicorn và kiểm tra `/healthz`.
- `src/lib/rag/vector_store.py`: chuẩn hóa cả Supabase project URL và URL kết thúc `/rest/v1`.
- `tests/test_vector_store.py`: kiểm thử insert, search và kiểm tra đầu vào.
- `tests/test_ingest.py`: kiểm thử luồng ingest bằng mock, không gọi Gemini hoặc Supabase thật.
- `tests/test_chat.py`: kiểm thử retrieval, generation stream và citation bằng mock.
- `tests/test_api.py`: kiểm thử endpoint ingest, stream SSE của chat và xử lý lỗi.

## Điều kiện của Supabase

`vector_store.py` mặc định dùng bảng `documents`, cần có các cột `content`, `embedding` (pgvector 768 chiều) và `metadata`. Bảng đã được tạo trên Supabase.

RPC `match_documents` cần nhận các tham số `query_embedding`, `match_count`, `match_threshold`, `filter` và trả về các hàng kết quả phù hợp. Schema và RPC này chưa được tạo trong repo; cần xác nhận RPC đã tồn tại trên Supabase trước khi chạy truy vấn thật.

## Cấu hình bí mật

Backend cần các biến môi trường:

- `SUPABASE_URL`
- `SUPABASE_KEY` (module cũng nhận `SUPABASE_SERVICE_ROLE_KEY` hoặc `SUPABASE_ANON_KEY`)
- `GEMINI_API_KEY`

`vector_store.py` và `embeddings.py` đọc biến từ môi trường của tiến trình; chúng không tự đọc `website.env`. Không ghi giá trị API key thật vào file trong repo, HTML hoặc JavaScript. Khóa service-role phải được giữ ở backend vì nó có thể bỏ qua RLS.

Trạng thái kiểm tra ngày 2026-12-09:

- `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` và `GEMINI_API_KEY` đều đã có trong Codespaces.
- Secret Supabase hiện cần là secret key/service-role key (`sb_secret_*` hoặc `service_role`), không dùng publishable key cho backend.
- `SUPABASE_URL` có thể lưu dạng project URL hoặc kết thúc `/rest/v1`; code hiện chuẩn hóa cả hai dạng.
- Khi restart Codespace, chạy lại kiểm tra RPC trước khi nạp dữ liệu thật.

## Trạng thái backend/frontend

Backend FastAPI đã có entry point và các route HTTP, cùng CORS cho domain frontend và localhost. Website vẫn là frontend tĩnh HTML/CSS/JavaScript và chưa mount `AiTutorChat.tsx`; component React vẫn độc lập và chưa có React build trong repo.

Bước triển khai backend cần Supabase đã được cấu hình và các biến môi trường runtime đã được khai báo. Thư mục RAG hiện là phần backend riêng, chưa được gọi trực tiếp từ website tĩnh.

## Trạng thái deploy Render — 2026-12-12

- Đã tạo và push `render.yaml` lên branch `main` trong commit `0260779`.
- Blueprint cấu hình service Python `datalesson-rag-api`, dùng `uvicorn src.app.main:app`, health check `/healthz` và tự deploy từ `main`.
- Đã chạy thành công test endpoint API và kiểm tra local server trả `{"status":"ok"}` tại `/healthz`.
- Chưa deploy thật vì Render API token/CLI chưa được cấu hình trong Codespaces.
- Việc deploy tiếp theo cần làm trên Render Dashboard bằng **New → Blueprint**, kết nối repo và nhập secret.

Secret cần nhập trên Render:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- `GEMINI_API_KEY`

Không nhập publishable key của Supabase vào `SUPABASE_SERVICE_ROLE_KEY`. Không commit giá trị secret vào repo.

## Việc tiếp theo

1. Trên Render Dashboard, tạo service từ Blueprint `render.yaml` và nhập ba secret ở trên.
2. Kiểm tra URL Render `/healthz`, sau đó xác nhận `match_documents` tồn tại trên Supabase.
3. Chạy ingest thật để nạp tài liệu vào bảng `documents`.
4. Kiểm tra `/api/chat` bằng truy vấn thật tới Supabase và Gemini.
5. Nối `AiTutorChat.tsx` hoặc giao diện JavaScript hiện có tới URL `/api/chat` của backend.
6. Chạy lại bộ kiểm thử và kiểm tra luồng ingest/chat end-to-end.

## Tiếp tục trên máy khác

Commit và push file handoff này cùng các thay đổi cần thiết; trên máy khác clone repo hoặc chạy `git pull`. Không commit file chứa API key.
