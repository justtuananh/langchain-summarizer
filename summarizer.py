"""
Document Summarizer Module  
Tóm tắt văn bản sử dụng LangChain với Map-Reduce approach
"""

import os
import operator
import re
from typing import Annotated, List, Literal, TypedDict
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain.chains.combine_documents.reduce import (
    acollapse_docs,
    split_list_of_docs,
)
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.constants import Send
from langgraph.graph import END, START, StateGraph

# Load environment variables
load_dotenv()

# Tắt LangSmith tracing để tránh lỗi 403
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_ENDPOINT"] = ""

class DocumentSummarizer:
    """Class để tóm tắt tài liệu sử dụng Map-Reduce approach"""

    def __init__(self):
        """Khởi tạo summarizer"""
        # Khởi tạo LLM
        model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
        model_provider = os.getenv("MODEL_PROVIDER", "openai")
        self.llm = init_chat_model(model_name, model_provider=model_provider)

        # Token limit cho việc collapse
        self.token_max = int(os.getenv("TOKEN_MAX", 1000))

        # Setup prompts (sẽ được cập nhật động dựa trên ngôn ngữ)
        self.map_prompt = None
        self.reduce_prompt = None

        # Setup state graph
        self._setup_graph()

    def _detect_language(self, text: str) -> str:
        """
        Phát hiện ngôn ngữ của văn bản
        
        Args:
            text: Văn bản cần phát hiện ngôn ngữ
            
        Returns:
            Mã ngôn ngữ ('vi' cho tiếng Việt, 'en' cho tiếng Anh, 'other' cho ngôn ngữ khác)
        """
        # Lấy một phần văn bản để phân tích (tối đa 1000 ký tự)
        sample_text = text[:1000]
        
        # Đếm ký tự tiếng Việt (có dấu)
        vietnamese_chars = len(re.findall(r'[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]', sample_text, re.IGNORECASE))
        
        # Đếm từ tiếng Việt phổ biến
        vietnamese_words = len(re.findall(r'\b(của|và|trong|với|cho|từ|được|này|đó|như|khi|nếu|để|về|theo|sau|trước|giữa|ngoài|trên|dưới|trong|ngoài|về|đến|từ|với|cho|được|này|đó|như|khi|nếu|để|về|theo|sau|trước|giữa|ngoài|trên|dưới)\b', sample_text, re.IGNORECASE))
        
        # Đếm từ tiếng Anh phổ biến
        english_words = len(re.findall(r'\b(the|and|in|of|to|a|is|that|for|as|with|was|be|on|have|he|at|by|this|from|they|she|or|an|had|but|not|what|all|were|when|we|there|can|an|your|which|their|said|each|which|do|how|if|will|up|other|about|out|many|then|them|these|so|some|her|would|make|like|into|him|time|has|two|more|go|no|way|could|my|than|first|water|been|call|who|oil|its|now|find|long|down|day|did|get|come|made|may|part)\b', sample_text, re.IGNORECASE))
        
        # Tính điểm cho tiếng Việt
        vietnamese_score = vietnamese_chars * 2 + vietnamese_words
        
        # Tính điểm cho tiếng Anh  
        english_score = english_words
        
        # Quyết định ngôn ngữ
        if vietnamese_score > english_score and vietnamese_score > 5:
            return 'vi'
        elif english_score > vietnamese_score and english_score > 3:
            return 'en'
        else:
            return 'other'

    def _create_prompts(self, language: str):
        """
        Tạo prompt dựa trên ngôn ngữ được phát hiện
        
        Args:
            language: Mã ngôn ngữ ('vi', 'en', 'other')
        """
        if language == 'vi':
            # Prompt tiếng Việt
            self.map_prompt = ChatPromptTemplate.from_messages([
                ("system", "Hãy viết một bản tóm tắt ngắn gọn và súc tích về nội dung sau:\n\n{content}\n\nTóm tắt phải được viết bằng tiếng Việt và tập trung vào những điểm chính, quan trọng nhất.")
            ])
            
            reduce_template = """
Sau đây là một tập hợp các bản tóm tắt:
{docs}

Hãy tổng hợp và chắt lọc những bản tóm tắt này thành một bản tóm tắt cuối cùng, thống nhất về các chủ đề chính.
Bản tóm tắt cuối cùng phải được viết bằng tiếng Việt.
"""
            self.reduce_prompt = ChatPromptTemplate([("human", reduce_template)])
            
        elif language == 'en':
            # Prompt tiếng Anh
            self.map_prompt = ChatPromptTemplate.from_messages([
                ("system", "Write a concise and comprehensive summary of the following content:\n\n{content}\n\nThe summary should be written in English and focus on the main, most important points.")
            ])
            
            reduce_template = """
The following is a set of summaries:
{docs}

Take these and distill it into a final, consolidated summary of the main themes.
The final summary should be written in English.
"""
            self.reduce_prompt = ChatPromptTemplate([("human", reduce_template)])
            
        else:
            # Prompt mặc định (tiếng Anh) cho các ngôn ngữ khác
            self.map_prompt = ChatPromptTemplate.from_messages([
                ("system", "Write a concise summary of the following content:\n\n{content}\n\nPlease provide the summary in the same language as the original content, or in English if the language is unclear.")
            ])
            
            reduce_template = """
The following is a set of summaries:
{docs}

Take these and distill it into a final, consolidated summary of the main themes.
Please provide the final summary in the same language as the original content, or in English if the language is unclear.
"""
            self.reduce_prompt = ChatPromptTemplate([("human", reduce_template)])

    def _setup_graph(self):
        """Setup LangGraph state graph cho Map-Reduce"""

        # State definitions
        class OverallState(TypedDict):
            contents: List[str]
            summaries: Annotated[list, operator.add]
            collapsed_summaries: List[Document]
            final_summary: str

        class SummaryState(TypedDict):
            content: str

        # Node functions
        async def generate_summary(state: SummaryState):
            prompt = self.map_prompt.invoke({"content": state["content"]})
            response = await self.llm.ainvoke(prompt)
            return {"summaries": [response.content]}

        def map_summaries(state: OverallState):
            return [
                Send("generate_summary", {"content": content}) 
                for content in state["contents"]
            ]

        def collect_summaries(state: OverallState):
            return {
                "collapsed_summaries": [
                    Document(page_content=summary) for summary in state["summaries"]
                ]
            }

        async def _reduce(docs: List[Document]) -> str:
            docs_content = "\n\n".join([doc.page_content for doc in docs])
            prompt = self.reduce_prompt.invoke({"docs": docs_content})
            response = await self.llm.ainvoke(prompt)
            return response.content

        async def collapse_summaries(state: OverallState):
            doc_lists = split_list_of_docs(
                state["collapsed_summaries"], 
                self._length_function, 
                self.token_max
            )

            results = []
            for doc_list in doc_lists:
                collapsed = await acollapse_docs(doc_list, _reduce)
                results.append(Document(page_content=collapsed))

            return {"collapsed_summaries": results}

        def should_collapse(state: OverallState) -> Literal["collapse_summaries", "generate_final_summary"]:
            num_tokens = self._length_function(state["collapsed_summaries"])
            if num_tokens > self.token_max:
                return "collapse_summaries"
            else:
                return "generate_final_summary"

        async def generate_final_summary(state: OverallState):
            response = await _reduce(state["collapsed_summaries"])
            return {"final_summary": response}

        # Build graph
        graph = StateGraph(OverallState)
        graph.add_node("generate_summary", generate_summary)
        graph.add_node("collect_summaries", collect_summaries)
        graph.add_node("collapse_summaries", collapse_summaries)
        graph.add_node("generate_final_summary", generate_final_summary)

        # Add edges
        graph.add_conditional_edges(START, map_summaries, ["generate_summary"])
        graph.add_edge("generate_summary", "collect_summaries")
        graph.add_conditional_edges("collect_summaries", should_collapse)
        graph.add_conditional_edges("collapse_summaries", should_collapse)
        graph.add_edge("generate_final_summary", END)

        self.app = graph.compile()

    def _length_function(self, documents: List[Document]) -> int:
        """Tính số token cho danh sách documents"""
        return sum(self.llm.get_num_tokens(doc.page_content) for doc in documents)

    async def summarize_documents(self, documents: List[Document]) -> str:
        """
        Tóm tắt danh sách documents

        Args:
            documents: List of Document objects

        Returns:
            String summary của tất cả documents
        """
        if not documents:
            return "Không có tài liệu để tóm tắt."

        # Chuyển documents thành contents
        contents = [doc.page_content for doc in documents]
        
        # Phát hiện ngôn ngữ từ nội dung đầu tiên
        first_content = contents[0] if contents else ""
        detected_language = self._detect_language(first_content)
        
        # Tạo prompt phù hợp với ngôn ngữ được phát hiện
        self._create_prompts(detected_language)
        
        print(f"🔍 Phát hiện ngôn ngữ: {detected_language}")

        # Chạy graph
        final_result = None
        async for step in self.app.astream(
            {"contents": contents},
            {"recursion_limit": 10}
        ):
            if "generate_final_summary" in step:
                final_result = step["generate_final_summary"]["final_summary"]

        return final_result or "Không thể tạo tóm tắt."

    async def simple_summarize(self, text: str) -> str:
        """
        Tóm tắt đơn giản cho văn bản ngắn

        Args:
            text: Văn bản cần tóm tắt

        Returns:
            String summary
        """
        if not text.strip():
            return "Không có nội dung để tóm tắt."

        # Phát hiện ngôn ngữ và tạo prompt phù hợp
        detected_language = self._detect_language(text)
        self._create_prompts(detected_language)
        
        print(f"🔍 Phát hiện ngôn ngữ: {detected_language}")

        prompt = self.map_prompt.invoke({"content": text})
        response = await self.llm.ainvoke(prompt)
        return response.content
