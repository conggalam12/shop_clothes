# AI Shopping Agent

Trợ lý mua sắm cho cửa hàng thời trang: tư vấn sản phẩm, trả lời chính sách bằng RAG, tạo đơn hàng và hỗ trợ thanh toán.
Xây dựng bằng LangGraph, FastAPI, PostgreSQL và ChromaDB. Chạy được với OpenAI, Gemini, Claude hoặc Ollama chỉ bằng cách đổi `.env`.

## Cài đặt nhanh

Cần Python 3.10 trở lên. Các lệnh dưới đây dùng PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Trên Linux/macOS: `source .venv/bin/activate` và `cp .env.example .env`.

### 1. Cấu hình LLM trong `.env`

| Muốn dùng | Cấu hình |
|---|---|
| OpenAI | `LLM_MODE=api`, `API_PROVIDER=openai`, `OPENAI_API_KEY=...` |
| Gemini | `LLM_MODE=api`, `API_PROVIDER=gemini`, `GOOGLE_API_KEY=...` |
| Claude | `LLM_MODE=api`, `API_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=...` |
| Ollama | `LLM_MODE=ollama`, `OLLAMA_MODEL=qwen3:8b` |

Với Ollama, cài từ https://ollama.com rồi tải model:

```powershell
ollama pull qwen3:8b
```

Chọn model có hỗ trợ **tool calling** (Qwen 3, Llama 3.1 trở lên...). Model dưới 7B thường gọi tool không ổn định.

### 2. Khởi chạy PostgreSQL

Chọn một trong hai cách. Có Docker:

```powershell
docker compose up -d postgres
```

Không có Docker (dùng PostgreSQL 16 đi kèm gói pip, chỉ để phát triển):

```powershell
python -m scripts.dev_postgres start
```

Dừng bằng `python -m scripts.dev_postgres stop`.

### 3. Tạo dữ liệu và nạp RAG

```powershell
python -m app.database.seed
python -m app.rag.pipeline ingest
```

`seed` từ chối chạy nếu đã có dữ liệu. `--reset` **xoá toàn bộ bảng** của ứng dụng rồi tạo lại. Lần `ingest` đầu tiên tải embedding model khoảng 220MB.

### 4. Chạy

```powershell
uvicorn app.main:app --port 8000
```

- Giao diện chat: http://localhost:8000
- Tài liệu API: http://localhost:8000/docs
- Kiểm tra cấu hình LLM, database, vector store: http://localhost:8000/api/health

### Chạy toàn bộ bằng Docker

```powershell
docker compose up --build
```

Lần đầu container tự seed và ingest. Các biến thể:

- Kèm Ollama: `docker compose --profile ollama up --build`, sau đó `docker compose exec ollama ollama pull qwen3:8b`.
- GPU server: thêm `-f docker-compose.yml -f docker-compose.gpu.yml` và `--profile ollama`.
- Ollama chạy sẵn trên máy chủ: đặt `DOCKER_OLLAMA_URL=http://host.docker.internal:11434` trong `.env`.

## Kiến trúc

```mermaid
graph LR
  U([Khách]) --> R[router]
  R --> D{dispatch}
  D --> S[shopping]
  D --> G[rag]
  D --> O[order]
  D --> P[payment]
  D -->|hết việc| A[respond]
  S & G & O & P -->|tool call| T[tools]
  O & P -->|thao tác nhạy cảm| H[approval: chờ khách xác nhận]
  T & H --> S & G & O & P
  S & G & O & P -->|xong| D
  A --> U
```

| Thành phần | Vai trò |
|---|---|
| Router | Phân loại yêu cầu (có thể nhiều loại trong một tin nhắn), viết lại câu hỏi cho đủ ngữ cảnh, ghi nhận size, ngân sách, phong cách |
| Shopping | Tìm và tư vấn sản phẩm, phối đồ, tồn kho, khuyến mãi |
| RAG | Chính sách, hướng dẫn, FAQ |
| Order | Giỏ hàng, thông tin nhận hàng, tạo, tra cứu, huỷ đơn |
| Payment | Tạo yêu cầu thanh toán, tra trạng thái giao dịch |
| Response | Gộp kết quả khi có nhiều agent; chỉ một agent thì giữ nguyên câu trả lời |

**Bộ nhớ.** State được checkpoint vào PostgreSQL sau mỗi bước, nên khởi động lại server không mất hội thoại hay yêu cầu đang chờ xác nhận.
Đầu mỗi lượt, giỏ hàng và đơn hàng được đọc lại từ database thay vì dựa vào lịch sử chat.

**Human-in-the-loop.** `place_order`, `cancel_order`, `create_payment` luôn dừng ở node `approval`. Khách duyệt đúng bản nào thì chỉ bản đó được thực hiện:
nếu giá, tồn kho hoặc địa chỉ thay đổi giữa chừng, hệ thống yêu cầu xác nhận lại. Tool cũng tự kiểm tra, nên LLM gọi thẳng vẫn bị từ chối.

**Dữ liệu động và RAG.** Giá, tồn kho, khuyến mãi, trạng thái đơn không nằm trong vector store. Tìm sản phẩm lọc bằng SQL trước, hybrid search chỉ xếp hạng.

### LLM Factory

[`app/llm/factory.py`](app/llm/factory.py) là nơi duy nhất khởi tạo LLM:

```python
get_llm()                          # theo .env
get_llm("ollama", "llama3.1:8b")   # ghi đè
```

Mọi provider trả về cùng interface `BaseChatModel`. Thêm provider: viết một hàm khởi tạo và đăng ký vào `API_PROVIDERS`.

### RAG

`ingestion` (database + Markdown) → `chunking` (theo tiêu đề) → `embedding` → Chroma → truy xuất vector + BM25, gộp bằng RRF → rerank (tuỳ chọn) → LLM.

```powershell
python -m app.rag.pipeline search "đồ ngủ có đổi được không"
python -m scripts.eval_rag
```

Bộ đánh giá gồm 22 câu, có cả câu gõ không dấu: hit@5 = 100%, hit@1 = 73%. Đây là bộ câu hỏi tự soạn và đã dùng khi tinh chỉnh, nên hãy bổ sung câu hỏi thật của khách.

Sửa tài liệu trong `data/documents/guides` hoặc dữ liệu trong database rồi chạy lại `ingest` (chỉ embed phần thay đổi) và khởi động lại server.
Riêng `data/documents/policies` được nạp vào bảng `store_policies` lúc seed; sau đó bảng này là nguồn chính.

### Đơn hàng và thanh toán

1. Khách xác nhận: tạo đơn `awaiting_payment` và hoá đơn, giữ hàng trong `ORDER_PAYMENT_TTL_MINUTES` phút. Quá hạn thì tự huỷ và trả hàng.
2. Khách xác nhận phương thức: tạo giao dịch `Pending` và liên kết thanh toán.
3. Cổng thanh toán gọi webhook có chữ ký: kiểm tra chữ ký, số tiền, rồi mới chuyển đơn sang `paid`, trừ kho, tạo vận đơn và nhắn vào khung chat.

Agent không có tool nào đánh dấu đơn đã thanh toán. Webhook gửi lặp chỉ xử lý một lần. Tiền về sau khi đơn đã huỷ, hoặc trả trùng, được đánh dấu `needs_refund`.

| `PAYMENT_GATEWAY` | Mô tả |
|---|---|
| `mock` | Trang giả lập `/sandbox/pay/...`, bị chặn khi `APP_ENV=production` |
| `vnpay` | VNPay 2.1.0. Cần `VNPAY_TMN_CODE`, `VNPAY_HASH_SECRET`, `PUBLIC_BASE_URL` công khai và đăng ký IPN `<PUBLIC_BASE_URL>/api/payments/webhook/vnpay` |

Cổng khác (MoMo, PayOS, Stripe...): kế thừa `PaymentGateway` trong [`app/services/gateways.py`](app/services/gateways.py) và thêm route webhook.

## API chính

| Endpoint | Chức năng |
|---|---|
| `POST /api/conversations` | Tạo hội thoại |
| `POST /api/chat` | Gửi tin nhắn |
| `POST /api/chat/confirm` | Xác nhận hoặc từ chối thao tác đang chờ |
| `GET /api/conversations/{id}/messages` | Lịch sử và thông báo mới |
| `GET /api/conversations/{id}/cart` | Giỏ hàng |
| `GET /api/products`, `/api/products/{id}` | Tìm và xem sản phẩm |

## Kiểm thử

```powershell
pytest
```

Test tự dựng một PostgreSQL tạm và dùng LLM chạy theo kịch bản, nên không cần API key. Phạm vi: dữ liệu mẫu, LLM factory, RAG, giỏ hàng, bán quá số lượng khi nhiều người mua cùng lúc, webhook giả mạo hoặc gửi lặp, và toàn bộ workflow qua HTTP.
Muốn dùng server có sẵn, đặt `TEST_DATABASE_URL` (tên database phải chứa `test`, dữ liệu trong đó sẽ bị xoá).

## Cấu trúc

```text
app/
  agents/      prompt và bộ tool của từng agent
  graph/       state, nodes, workflow LangGraph
  llm/         cấu hình và factory
  rag/         ingestion, chunking, embedding, retriever, pipeline
  database/    models, connection, repositories (truy vấn đọc), seed
  services/    nghiệp vụ: đơn hàng, thanh toán, cổng thanh toán, phiên chat
  tools/       lớp mỏng nối LLM với services
  api/         REST API và các trang HTML
  schemas/     kiểu dữ liệu đầu vào/đầu ra
  static/      giao diện chat
data/          tài liệu cửa hàng và dữ liệu gốc để seed
scripts/       PostgreSQL không cần Docker, đánh giá RAG
tests/
```

## Trước khi đưa vào sử dụng thật

- **Đăng nhập khách hàng:** hiện mỗi hội thoại là một khách vãng lai, mã hội thoại ngẫu nhiên là khoá truy cập duy nhất.
- **Giới hạn tần suất** gọi `/api/chat` để tránh lạm dụng chi phí LLM.
- **Hoàn tiền:** giao dịch `needs_refund` cần người xử lý, chưa gọi API hoàn tiền của cổng.
- **Đổi schema:** thêm Alembic; hiện ứng dụng chỉ tạo bảng còn thiếu, không sửa bảng đã có.
- **Nhiều worker:** dùng Chroma server (`CHROMA_HOST`) và đặt `PAYMENT_WEBHOOK_SECRET` cố định.
