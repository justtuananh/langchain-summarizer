# Document Summarization Tool

Công cụ tóm tắt tài liệu tự động sử dụng LangChain và Map-Reduce approach, hỗ trợ đa ngôn ngữ (Tiếng Việt, Tiếng Anh).

## 🚀 Cài đặt

### 1. Clone repository
```bash
git clone <repository-url>
cd sum
```

### 2. Cài đặt dependencies
```bash
pip install -r requirements.txt
```

### 3. Cấu hình API Key
Tạo file `.env` trong thư mục gốc:
```bash
# OpenAI API Key (bắt buộc)
OPENAI_API_KEY=your_openai_api_key_here

# Cấu hình tùy chọn
MODEL_NAME=gpt-4o-mini
MODEL_PROVIDER=openai
CHUNK_SIZE=1000
CHUNK_OVERLAP=0
TOKEN_MAX=1000
```

### 4. Chạy ứng dụng
```bash
python main.py
```

## 📁 Cấu trúc dự án

```
sum/
├── main.py                 # Entry point chính
├── document_processor.py   # Xử lý và load tài liệu
├── summarizer.py          # Tóm tắt sử dụng Map-Reduce
├── requirements.txt       # Dependencies
├── documents/            # Thư mục chứa tài liệu đầu vào
│   └── Untitled.pdf
├── output/               # Thư mục chứa kết quả tóm tắt
│   └── Untitled_summary.txt
└── img/                  # Hình ảnh pipeline
    └── image.png
```

## 🔧 Vai trò từng file

### `main.py`
- **Vai trò**: Entry point chính của ứng dụng
- **Chức năng**:
  - Kiểm tra API key và cấu hình
  - Quét thư mục `documents/` để tìm tài liệu
  - Điều phối quá trình xử lý và tóm tắt
  - Lưu kết quả vào thư mục `output/`

### `document_processor.py`
- **Vai trò**: Xử lý và tải tài liệu từ nhiều định dạng
- **Chức năng**:
  - Load tài liệu: `.txt`, `.pdf`, `.docx`, `.md`
  - Chia nhỏ tài liệu thành chunks với `CharacterTextSplitter`
  - Hỗ trợ encoding UTF-8 cho tiếng Việt

### `summarizer.py`
- **Vai trò**: Tóm tắt tài liệu sử dụng Map-Reduce approach
- **Chức năng**:
  - Phát hiện ngôn ngữ tự động (Tiếng Việt/Tiếng Anh)
  - Tạo prompt phù hợp với ngôn ngữ
  - Sử dụng LangGraph để thực hiện Map-Reduce
  - Xử lý tài liệu dài thông qua collapse mechanism

## 🔄 Pipeline xử lý

```mermaid
graph TD
    A[Tài liệu đầu vào] --> B[Document Processor]
    B --> C[Load & Parse]
    C --> D[Text Splitting]
    D --> E[Language Detection]
    E --> F[Map-Reduce Summarization]
    F --> G[Collapse if needed]
    G --> H[Tóm tắt cuối cùng]
    H --> I[Lưu kết quả]
```

### Chi tiết pipeline:

1. **Input**: Tài liệu trong thư mục `documents/`
2. **Load**: Sử dụng LangChain loaders cho từng định dạng
3. **Split**: Chia nhỏ thành chunks (mặc định 1000 tokens)
4. **Language Detection**: Phát hiện ngôn ngữ (Vi/En/Other)
5. **Map Phase**: Tóm tắt từng chunk song song
6. **Reduce Phase**: Tổng hợp các tóm tắt con
7. **Collapse**: Nếu quá dài, tiếp tục collapse
8. **Output**: Tóm tắt cuối cùng được lưu vào `output/`

## 🎯 Tính năng

- ✅ Hỗ trợ đa định dạng: PDF, TXT, DOCX, MD
- ✅ Phát hiện ngôn ngữ tự động
- ✅ Map-Reduce approach cho tài liệu dài
- ✅ Xử lý song song với LangGraph
- ✅ Tối ưu token usage
- ✅ Encoding UTF-8 cho tiếng Việt

## 📚 Tham khảo

Dự án được phát triển dựa trên hướng dẫn chính thức của LangChain:
- [LangChain Summarization Tutorial](https://python.langchain.com/docs/tutorials/summarization/)
- Map-Reduce approach với LangGraph
- Document loaders và text splitters

## 🛠️ Cấu hình nâng cao

### Environment Variables
```bash
# Model settings
MODEL_NAME=gpt-4o-mini          # Tên model
MODEL_PROVIDER=openai           # Provider (openai, anthropic, etc.)

# Text processing
CHUNK_SIZE=1000                 # Kích thước chunk
CHUNK_OVERLAP=0                 # Overlap giữa chunks
TOKEN_MAX=1000                  # Token limit cho collapse
```

### Hỗ trợ định dạng
- **PDF**: PyPDFLoader
- **TXT**: TextLoader với UTF-8
- **DOCX**: Docx2txtLoader  
- **MD**: UnstructuredMarkdownLoader

## 🚨 Lưu ý

- Cần API key OpenAI hợp lệ
- Tài liệu phải được đặt trong thư mục `documents/`
- Kết quả sẽ được lưu trong thư mục `output/`
- Hỗ trợ tối ưu cho tiếng Việt và tiếng Anh
