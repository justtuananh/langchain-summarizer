"""
Document Processor Module
Xử lý và tải các loại tài liệu khác nhau
"""

import os
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader, 
    PyPDFLoader, 
    Docx2txtLoader,
    UnstructuredMarkdownLoader
)

class DocumentProcessor:
    """Class để xử lý và tải tài liệu"""

    def __init__(self):
        """Khởi tạo document processor"""
        chunk_size = int(os.getenv("CHUNK_SIZE", 1000))
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 0))

        self.text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def load_document(self, file_path: str) -> Optional[List[Document]]:
        """
        Load tài liệu từ file path

        Args:
            file_path: Đường dẫn đến file

        Returns:
            List of Document objects hoặc None nếu lỗi
        """
        if not os.path.exists(file_path):
            print(f"❌ File không tồn tại: {file_path}")
            return None

        file_ext = Path(file_path).suffix.lower()

        try:
            if file_ext == '.txt':
                loader = TextLoader(file_path, encoding='utf-8')
            elif file_ext == '.pdf':
                loader = PyPDFLoader(file_path)
            elif file_ext in ['.docx', '.doc']:
                loader = Docx2txtLoader(file_path)
            elif file_ext == '.md':
                loader = UnstructuredMarkdownLoader(file_path)
            else:
                print(f"❌ Định dạng file không được hỗ trợ: {file_ext}")
                return None

            documents = loader.load()
            print(f"✅ Đã load {len(documents)} document(s) từ {Path(file_path).name}")
            return documents

        except Exception as e:
            print(f"❌ Lỗi khi load document {file_path}: {str(e)}")
            return None

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chia nhỏ tài liệu thành các chunk

        Args:
            documents: List of Document objects

        Returns:
            List of split Document objects
        """
        try:
            split_docs = self.text_splitter.split_documents(documents)
            print(f"📋 Đã chia thành {len(split_docs)} chunks")
            return split_docs
        except Exception as e:
            print(f"❌ Lỗi khi split documents: {str(e)}")
            return documents

    def load_from_directory(self, directory_path: str) -> List[Document]:
        """
        Load tất cả tài liệu từ một thư mục

        Args:
            directory_path: Đường dẫn thư mục

        Returns:
            List of all loaded documents
        """
        all_documents = []
        directory = Path(directory_path)

        if not directory.exists():
            print(f"❌ Thư mục không tồn tại: {directory_path}")
            return all_documents

        supported_formats = ['.txt', '.pdf', '.docx', '.doc', '.md']

        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_formats:
                documents = self.load_document(str(file_path))
                if documents:
                    all_documents.extend(documents)

        return all_documents
