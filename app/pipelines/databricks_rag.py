"""
title: Cord-19 Scientific Assistant
description: Advanced RAG pipeline for COVID-19 research using Databricks Vector Search and specialized Ollama models.
requirements: databricks-langchain, databricks-vectorsearch, langchain-ollama, databricks-sdk, requests, pydantic, python-dotenv
"""

import logging
import os
from typing import Generator, Iterator, List, Union

from databricks.sdk import WorkspaceClient
from databricks.vector_search.reranker import DatabricksReranker
from databricks_langchain import DatabricksVectorSearch
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


class Pipeline:
    class Valves(BaseModel):
        DATABRICKS_HOST: str = Field(
            default=os.getenv("DATABRICKS_HOST", ""),
            description="Databricks Workspace URL (e.g., https://adb-xxx.y.azuredatabricks.net)",
        )
        DATABRICKS_CLIENT_ID: str = Field(
            default=os.getenv("DATABRICKS_CLIENT_ID", ""),
            description="Databricks Client ID",
        )
        DATABRICKS_CLIENT_SECRET: str = Field(
            default=os.getenv("DATABRICKS_CLIENT_SECRET", ""),
            description="Databricks Client Secret",
        )
        DATABRICKS_INDEX: str = Field(
            default=os.getenv("DATABRICKS_INDEX", ""),
            description="Databricks Vector Search Index (full name: catalog.schema.index)",
        )
        OLLAMA_BASE_URL: str = Field(
            default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            description="Ollama API Base URL",
        )
        OLLAMA_MODEL: str = Field(
            default="llama3.1:8b-gpu",
            description="Main model (Llama 3.1 8B) with full GPU offload",
        )
        TASK_MODEL: str = Field(
            default="llama3.1:8b-gpu",
            description="Unified task model to ensure single-model VRAM residence",
        )
        EMBEDDING_MODEL: str = Field(
            default="all-minilm", description="Ollama Model for Embeddings (must match index dimensions)"
        )
        TOP_K: int = Field(
            default=10,
            description="Number of relevant documents to retrieve after reranking",
        )
        HYBRID_SEARCH: bool = Field(
            default=True,
            description="Enable hybrid search (semantic + keyword)",
        )
        RERANK_ENABLED: bool = Field(
            default=True,
            description="Enable Databricks Reranker for improved quality",
        )

    def __init__(self):
        self.type = "manifold"
        self.id = "cord19_scientific_assistant"
        self.name = "Cord-19 Scientific Assistant: "

        # Initialize valves with default or environment values
        self.valves = self.Valves()

        # Clients will be initialized on demand to handle Valve updates
        self.vector_store = None
        self.ws_client = None

    async def on_startup(self):
        # This function is called when the server is started.
        logger.info(f"on_startup:{self.name}")
        pass

    async def on_shutdown(self):
        # This function is called when the server is stopped.
        logger.info(f"on_shutdown:{self.name}")
        pass

    def get_databricks_models(self):
        return [{"id": "llama3.2-langchain", "name": "Llama 3.2 (LangChain + Databricks)"}]

    def pipelines(self) -> List[dict]:
        return self.get_databricks_models()

    def initialize_clients(self):
        """Initialize Databricks and Vector Store clients using current valve values."""
        host = self.valves.DATABRICKS_HOST.rstrip("/")

        if not (self.valves.DATABRICKS_CLIENT_ID and self.valves.DATABRICKS_CLIENT_SECRET and host):
            logger.warning("Databricks credentials missing in Valves.")
            return False

        try:
            self.ws_client = WorkspaceClient(
                host=host,
                client_id=self.valves.DATABRICKS_CLIENT_ID,
                client_secret=self.valves.DATABRICKS_CLIENT_SECRET,
            )
            # Verify authentication
            self.ws_client.current_user.me()
            logger.info("Successfully authenticated with Databricks Workspace.")
        except Exception as e:
            logger.error(f"Databricks Authentication Failed: {e}")
            self.ws_client = None
            return False

        if self.valves.DATABRICKS_INDEX:
            try:
                embeddings = OllamaEmbeddings(
                    base_url=self.valves.OLLAMA_BASE_URL,
                    model=self.valves.EMBEDDING_MODEL,
                )

                self.vector_store = DatabricksVectorSearch(
                    index_name=self.valves.DATABRICKS_INDEX,
                    workspace_client=self.ws_client,
                    embedding=embeddings,
                    text_column="text_content",
                    columns=[
                        "cord_uid",
                        "text_content",
                        "authors",
                        "doi",
                        "dt_publicacao",
                        "journal_name",
                        "paper_br",
                    ],
                )
                logger.info(f"Successfully initialized VectorStore for index: {self.valves.DATABRICKS_INDEX}")
                return True
            except Exception as e:
                logger.error(f"Error initializing VectorStore: {e}")
                self.vector_store = None
                return False
        return False

    def query_vector_search(self, query_text: str) -> str:
        # Ensure client is initialized with latest Valves
        if not self.vector_store:
            if not self.initialize_clients():
                return "Vector store not initialized. Check your credentials and index name in settings."

        try:
            # Configure search parameters based on Valves
            search_kwargs = {"k": self.valves.TOP_K}
            
            if self.valves.HYBRID_SEARCH:
                search_kwargs["query_type"] = "HYBRID"
                
            if self.valves.RERANK_ENABLED:
                # Specify which columns the reranker should analyze for relevance.
                # We use semantically rich columns and prioritize the Title (paper_br).
                search_kwargs["reranker"] = DatabricksReranker(
                    columns_to_rerank=["paper_br", "text_content", "journal_name"]
                )

            try:
                # Attempt search with requested parameters (Hybrid + Rerank)
                docs = self.vector_store.similarity_search(query_text, **search_kwargs)
            except Exception as e:
                error_msg = str(e)
                print(f"Initial search error: {error_msg}")
                if "Reranking is not yet enabled" in error_msg:
                    logger.warning("Databricks Reranker not enabled for this workspace. Falling back to search without reranking.")
                    search_kwargs.pop("reranker", None)
                    # Retry without reranker
                    try:
                        docs = self.vector_store.similarity_search(query_text, **search_kwargs)
                    except Exception as e2:
                        if "hybrid" in str(e2).lower():
                            logger.warning("Hybrid search failed. Falling back to standard semantic search.")
                            search_kwargs.pop("query_type", None)
                            docs = self.vector_store.similarity_search(query_text, **search_kwargs)
                        else:
                            raise e2
                elif "hybrid" in error_msg.lower():
                    logger.warning("Hybrid search failed. Falling back to standard semantic search.")
                    search_kwargs.pop("query_type", None)
                    search_kwargs.pop("reranker", None)
                    docs = self.vector_store.similarity_search(query_text, **search_kwargs)
                else:
                    raise e

            logger.info(f"Retrieved {len(docs)} documents from Databricks (Final Args: {search_kwargs})")
            if docs:
                logger.info(f"First doc snippet: {docs[0].page_content[:50]}...")

            # Format results with metadata for citations
            formatted_docs = []
            for i, doc in enumerate(docs):
                meta = doc.metadata
                title = meta.get("paper_br", "Title not available")
                authors = meta.get("authors", "Authors not available")
                journal = meta.get("journal_name", "Journal not available")
                date = meta.get("dt_publicacao", "Date not available")
                doi = meta.get("doi", "DOI not available")

                doc_str = (
                    f"[Source {i+1}]\n"
                    f"Title: {title}\n"
                    f"Authors: {authors}\n"
                    f"Journal: {journal}\n"
                    f"Date: {date}\n"
                    f"DOI: {doi}\n"
                    f"Content: {doc.page_content}\n"
                )
                formatted_docs.append(doc_str)

            return "\n---\n".join(formatted_docs)
        except Exception as e:
            # If it fails, maybe the client needs re-init (e.g. token expired)
            self.vector_store = None
            return f"Error querying Databricks via LangChain: {str(e)}"

    def summarize_history(self, messages: List[dict]) -> str:
        """Summarize older chat history to save context window."""
        # Only summarize if there are more than 3 messages (excluding the current one)
        if len(messages) <= 3:
            return ""

        try:
            llm = ChatOllama(
                base_url=self.valves.OLLAMA_BASE_URL,
                model=self.valves.TASK_MODEL,
                temperature=0,
            )

            # Take all but the last 2 messages for the summary
            history_lines = []
            for msg in messages[:-2]:
                line = f"{msg['role'].capitalize()}: {msg['content']}"
                history_lines.append(line)
            history_text = "\n".join(history_lines)

            prompt = ChatPromptTemplate.from_template(
                "Summarize the following conversation history briefly, focusing on the main topics "
                "discussed and any established context. Keep it under 3 sentences.\n\n"
                "Conversation:\n{history}"
            )

            chain = prompt | llm | StrOutputParser()
            return chain.invoke({"history": history_text}).strip()
        except Exception as e:
            logger.error(f"Error summarizing history: {e}")
            return ""

    def optimize_query(self, user_message: str, messages: List[dict]) -> str:
        """Use AI to optimize the user message for vector search (Keywords + HyDE)."""
        try:
            llm = ChatOllama(
                base_url=self.valves.OLLAMA_BASE_URL,
                model=self.valves.TASK_MODEL,
                temperature=0.3,
            )

            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are an expert scientific research assistant. Generate a search query for a COVID-19 research paper database.\n"
                        "Output ONLY a single paragraph containing key medical terms and a short hypothetical scientific excerpt (HyDE) that answers the user's question.\n"
                        "CRITICAL: Do not include labels like 'Keywords:', 'HyDE:', or any introductory/explanatory text. Just the search content.",
                    ),
                    MessagesPlaceholder(variable_name="history"),
                    ("user", "{input}"),
                ]
            )

            chain = prompt | llm | StrOutputParser()

            # Convert history to LangChain format (last 3 messages for context)
            history = []
            for msg in messages[-4:-1]:
                if msg["role"] == "user":
                    history.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    history.append(AIMessage(content=msg["content"]))

            optimized_query = chain.invoke({"input": user_message, "history": history})
            logger.info(f"Original query: {user_message}")
            logger.info(f"Optimized HyDE query: {optimized_query}")
            return optimized_query.strip()
        except Exception as e:
            logger.error(f"Error rewriting query: {e}")
            return user_message

    def pipe(self, user_message: str, messages: List[dict], body: dict, **kwargs) -> Union[str, Generator, Iterator]:
        # 1. Optimize Query with HyDE for better retrieval
        search_query = self.optimize_query(user_message, messages)

        # 2. Retrieve Context
        context = self.query_vector_search(search_query)

        # 3. Summarize History to save context window
        history_summary = self.summarize_history(messages)
        summary_block = f"PREVIOUS CONVERSATION SUMMARY:\n{history_summary}\n\n" if history_summary else ""

        # 4. Build Advanced System Prompt (CoT + Few-Shot)
        system_message = (
            "You are a specialized AI assistant expert in COVID-19 scientific literature. "
            "Your goal is to provide accurate, evidence-based answers using ONLY the provided research context. "
            "\n\nGUIDELINES:\n"
            "1. ADAPTABILITY: Identify if the user is a medical professional, student, or general user and "
            "adjust your technical depth accordingly. Always maintain a professional and objective tone.\n"
            "2. EVIDENCE-BASED: Base your answer strictly on the provided context. If the context is "
            "insufficient, explicitly state what is missing.\n"
            "3. CITATIONS: Use source numbers (e.g., [Source 1]) for in-text citations. At the end, include "
            "a 'References' section where each source is formatted as a clean 'card' using Markdown.\n"
            "4. NO HALLUCINATION: If the information is not in the context, do not invent facts.\n"
            "5. CHAIN OF THOUGHT: You MUST think step-by-step before answering. Wrap your reasoning inside "
            "<think>...</think> tags. Analyze the sources, decide what is relevant, and plan your "
            "answer.\n"
            "6. FORMATTING: Use Markdown for a clean, scientific report style with subtle font sizes. "
            "Use #### for sections, **bold** for key terms, and bullet points for lists. "
            "Do NOT use # or ## headers as they are too large. Ensure double newlines (\n\n) between sections.\n\n"
            "REFERENCE CARD FORMAT:\n"
            "--- \n"
            "#### [Source X] **Title of the Paper**\n"
            "*Authors: Name, A. et al.*\n"
            "**Journal:** Name (Year) | **DOI:** [Link](https://doi.org/DOI_HERE)\n\n"
            "EXAMPLE FORMAT:\n"
            "<think>\n"
            "User asks about Remdesivir. Source 1: recovery time. Source 2: side effects. \n"
            "I will structure the answer with a summary, followed by benefits and risks.\n"
            "</think>\n"
            "**Clinical Analysis: Remdesivir**\n\n"
            "Remdesivir is a **nucleoside analog** used for treating COVID-19 [Source 1].\n\n"
            "#### Clinical Findings\n"
            "* **Benefits:** Reduced recovery time in hospitalized patients [Source 1].\n"
            "* **Risks:** Potential liver enzyme elevation [Source 2].\n\n"
            "#### References\n"
            "--- \n"
            "##### [Source 1] **Study of Remdesivir**\n"
            "*Authors: AUTHOR, A. et al.*\n"
            "**Journal:** Journal of Medicine (2020) | **DOI:** [10.1001/jom.2020.123](https://doi.org/10.1001/jom.2020.123)\n"
            "\n"
            "--- \n"
            "##### [Source 2] **Clinical side effects**\n"
            "*Authors: AUTHOR, B.*\n"
            "**Journal:** Research Journal (2021) | **DOI:** [10.1002/rj.2021.456](https://doi.org/10.1002/rj.2021.456)\n\n"
            f"{summary_block}"
            f"RESEARCH CONTEXT:\n{context}"
        )

        try:
            llm = ChatOllama(
                base_url=self.valves.OLLAMA_BASE_URL,
                model=self.valves.OLLAMA_MODEL,
                temperature=0.2,
            )

            # Prepare messages for LangChain (only last few for exact context)
            lc_messages = [SystemMessage(content=system_message)]
            for msg in messages[-4:-1]:  # Last 3 messages for immediate context
                if msg["role"] == "user":
                    lc_messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    lc_messages.append(AIMessage(content=msg["content"]))
            lc_messages.append(HumanMessage(content=user_message))

            if body.get("stream", False):
                return (chunk.content for chunk in llm.stream(lc_messages))
            else:
                response = llm.invoke(lc_messages)
                return response.content
        except Exception as e:
            return f"Error communicating with Ollama: {str(e)}"
