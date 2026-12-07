# Ngữ cảnh RAG — 2026-12-07

## Đã triển khai

- `src/lib/rag/chunker.py`: làm sạch văn bản và chia thành các chunk.
- `src/lib/rag/embeddings.py`: tạo embedding bằng Gemini; mặc định 768 chiều.
- `src/lib/rag/vector_store.py`: `SupabaseVectorStore` dùng REST API để chèn chunk và tìm kiếm vector.
- `tests/test_vector_store.py`: kiểm thử insert, search và kiểm tra đầu vào.
- Lần chạy gần nhất: `python -m unittest discover -s tests -p "test_*.py"` — 7 tests passed.

## Điều kiện của Supabase

`vector_store.py` mặc định dùng bảng `documents`, cần có các cột `content`, `embedding` (pgvector 768 chiều) và `metadata`.

RPC `match_documents` cần nhận các tham số `query_embedding`, `match_count`, `match_threshold`, `filter` và trả về các hàng kết quả phù hợp. Schema và RPC này chưa được tạo trong repo.

## Cấu hình bí mật

Backend cần các biến môi trường:

- `SUPABASE_URL`
- `SUPABASE_KEY` (module cũng nhận `SUPABASE_SERVICE_ROLE_KEY` hoặc `SUPABASE_ANON_KEY`)
- `GEMINI_API_KEY`

`vector_store.py` và `embeddings.py` đọc biến từ môi trường của tiến trình; chúng không tự đọc `website.env`. Không ghi giá trị API key thật vào file trong repo, HTML hoặc JavaScript. Khóa service-role phải được giữ ở backend vì nó có thể bỏ qua RLS.

## Trạng thái backend/frontend

Website hiện là frontend tĩnh HTML/CSS/JavaScript, chưa có backend API. Các route `src/app/api/ingest.py` và `src/app/api/chat.py` mới là ý tưởng trong `work-tree.txt`, chưa được tạo.

## Việc tiếp theo

1. Tạo project Supabase, bật extension `vector`, tạo bảng `documents` và RPC `match_documents`.
2. Dựng backend Python (FastAPI là lựa chọn phù hợp) với endpoint ingest và chat:
   - Ingest: nhận tài liệu → `chunk_text` → `embed_documents` → `insert_documents`.
   - Chat: nhận câu hỏi → `embed_query` → `search` → tạo câu trả lời có trích dẫn.
3. Khai báo ba biến môi trường trên trong secrets của môi trường chạy backend.
4. Deploy backend riêng; website tĩnh không tự chạy được Python.
5. Nối giao diện tới URL `/api/chat` của backend; không gọi Supabase trực tiếp từ trình duyệt bằng khóa bí mật.
6. Chạy lại bộ kiểm thử và kiểm tra luồng ingest/chat end-to-end.

## Tiếp tục trên máy khác

Commit và push file handoff này cùng các thay đổi cần thiết; trên máy khác clone repo hoặc chạy `git pull`. Không commit file chứa API key.
