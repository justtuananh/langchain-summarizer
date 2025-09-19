#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Document Summarization Tool
Tóm tắt văn bản từ các tài liệu trong thư mục documents/
"""

import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from document_processor import DocumentProcessor
from summarizer import DocumentSummarizer

# Load environment variables
load_dotenv()

async def main():
    """Hàm chính để xử lý tài liệu"""
    # Kiểm tra API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Lỗi: OPENAI_API_KEY không được tìm thấy trong file .env")
        print("Vui lòng thêm API key vào file .env")
        return

    # Khởi tạo processor và summarizer  
    try:
        processor = DocumentProcessor()
        summarizer = DocumentSummarizer()
    except Exception as e:
        print(f"❌ Lỗi khởi tạo: {str(e)}")
        print("Vui lòng kiểm tra lại cấu hình và dependencies")
        return

    # Tìm tất cả tài liệu trong thư mục documents
    documents_dir = Path("documents")
    if not documents_dir.exists():
        print("❌ Thư mục 'documents' không tồn tại")
        return

    # Danh sách các định dạng file được hỗ trợ
    supported_formats = ['.txt', '.pdf', '.docx', '.md']
    document_files = []

    for ext in supported_formats:
        document_files.extend(documents_dir.glob(f"*{ext}"))

    if not document_files:
        print("❌ Không tìm thấy tài liệu nào trong thư mục 'documents'")
        print(f"Các định dạng được hỗ trợ: {', '.join(supported_formats)}")
        return

    print(f"🔍 Tìm thấy {len(document_files)} tài liệu:")
    for doc in document_files:
        print(f"  - {doc.name}")

    # Xử lý từng tài liệu
    for doc_path in document_files:
        print(f"\n📄 Đang xử lý: {doc_path.name}")

        try:
            # Load và chia nhỏ tài liệu
            documents = processor.load_document(str(doc_path))
            if not documents:
                print(f"⚠️  Không thể đọc tài liệu: {doc_path.name}")
                continue

            split_docs = processor.split_documents(documents)
            print(f"📋 Đã chia thành {len(split_docs)} phần")

            # Tạo tóm tắt
            print("🤖 Đang tạo tóm tắt...")
            try:
                summary = await summarizer.summarize_documents(split_docs)
                if not summary or summary.strip() == "":
                    print(f"⚠️  Không thể tạo tóm tắt cho: {doc_path.name}")
                    continue
            except Exception as e:
                print(f"❌ Lỗi khi tạo tóm tắt {doc_path.name}: {str(e)}")
                continue

            # Lưu kết quả
            try:
                output_file = Path("output") / f"{doc_path.stem}_summary.txt"
                # Đảm bảo thư mục output tồn tại
                output_file.parent.mkdir(exist_ok=True)
                
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(f"TÓM TẮT TÀI LIỆU: {doc_path.name}\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(summary + "\n")

                print(f"✅ Đã lưu tóm tắt vào: {output_file}")
            except Exception as e:
                print(f"❌ Lỗi khi lưu file {doc_path.name}: {str(e)}")
                continue

        except Exception as e:
            print(f"❌ Lỗi khi xử lý {doc_path.name}: {str(e)}")

    print("\n🎉 Hoàn thành xử lý tất cả tài liệu!")

if __name__ == "__main__":
    asyncio.run(main())
