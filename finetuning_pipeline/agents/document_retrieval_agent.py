"""
Document Retrieval Agent
Finds relevant documents from the knowledge base for the identified knowledge gaps
"""

import logging
import os
from typing import Dict, List, Any
from pathlib import Path
import PyPDF2
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)


class DocumentRetrievalAgent:
    """Agent responsible for finding relevant documents for the identified knowledge gaps"""

    def __init__(self):
        self.knowledge_base_dir = "/Users/saiakhil/Documents/Thesis/self_learning_llms/knowledge_base/documents"
        self.embedding_model = None
        self._initialize_embedding_model()

    def _initialize_embedding_model(self):
        """Initialize the sentence transformer model for document similarity"""
        try:
            model_config = settings.ML_MODELS.get('SENTENCE_TRANSFORMER', {})
            model_name = model_config.get('model_name', 'all-MiniLM-L6-v2')
            self.embedding_model = SentenceTransformer(model_name)
            logger.info(f"✅ Sentence transformer loaded: {model_name}")
        except Exception as e:
            logger.error(f"❌ Failed to load embedding model: {str(e)}")
            self.embedding_model = None

    async def find_relevant_documents(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Find relevant documents from knowledge base for the identified knowledge gap

        Args:
            state: Current pipeline state with knowledge gap analysis

        Returns:
            Dict containing document retrieval results
        """
        try:
            logger.info("📁 Starting document retrieval...")

            # Get the missing topic from knowledge gap analysis
            gap_analysis = state.get('knowledge_gap_analysis', {})
            missing_topic = gap_analysis.get('top_domain', 'general knowledge')

            logger.info(f"🎯 Searching for documents related to: '{missing_topic}'")

            # Step 1: Scan available documents
            all_documents = await self._scan_documents()

            if not all_documents:
                return {
                    "status": "error",
                    "error": "No documents found in knowledge base",
                    "missing_topic": missing_topic,
                    "total_documents_found": 0,
                    "selected_document": None
                }

            logger.info(f"📚 Found {len(all_documents)} documents in knowledge base")

            # Step 2: Analyze document relevance using semantic similarity
            if self.embedding_model:
                selected_doc, alternative_docs = await self._analyze_relevance_with_embeddings(
                    all_documents, missing_topic
                )
            else:
                # Fallback to simple keyword matching
                selected_doc, alternative_docs = self._analyze_relevance_simple(
                    all_documents, missing_topic
                )

            if not selected_doc:
                return {
                    "status": "error",
                    "error": "No relevant documents found for the missing topic",
                    "missing_topic": missing_topic,
                    "total_documents_found": len(all_documents),
                    "selected_document": None
                }

            result = {
                "status": "success",
                "missing_topic": missing_topic,
                "total_documents_found": len(all_documents),
                "selected_document": selected_doc,
                "alternative_documents": alternative_docs[:3],  # Top 3 alternatives
                "selection_method": "semantic_similarity" if self.embedding_model else "keyword_matching",
                "document_details": {
                    "file_name": selected_doc.get('file_name'),
                    "file_path": selected_doc.get('file_path'),
                    "file_type": selected_doc.get('file_type'),
                    "content_length": len(selected_doc.get('full_content', '')),
                    "relevance_score": selected_doc.get('relevance_score', 0.0)
                }
            }

            logger.info(f"✅ Document retrieval completed: Selected '{selected_doc.get('file_name')}'")

            return result

        except Exception as e:
            logger.error(f"❌ Document retrieval failed: {str(e)}")
            return {
                "status": "error",
                "error": str(e),
                "missing_topic": gap_analysis.get('top_domain', 'unknown'),
                "total_documents_found": 0,
                "selected_document": None
            }

    async def _scan_documents(self) -> List[Dict[str, Any]]:
        """
        Scan the knowledge base directory for available documents

        Returns:
            List of document metadata
        """
        try:
            documents = []

            if not os.path.exists(self.knowledge_base_dir):
                logger.warning(f"⚠️ Knowledge base directory not found: {self.knowledge_base_dir}")
                return documents

            # Scan for PDF files
            for file_path in Path(self.knowledge_base_dir).rglob("*.pdf"):
                try:
                    # Extract text from PDF
                    full_content = self._extract_pdf_text(str(file_path))

                    if full_content and len(full_content.strip()) > 50:
                        doc_metadata = {
                            "file_name": file_path.name,
                            "file_path": str(file_path),
                            "file_type": "pdf",
                            "full_content": full_content,
                            "content_preview": full_content[:500]
                        }
                        documents.append(doc_metadata)
                        logger.info(f"📄 Scanned: {file_path.name} ({len(full_content)} characters)")
                except Exception as e:
                    logger.warning(f"⚠️ Failed to process {file_path.name}: {str(e)}")

            return documents

        except Exception as e:
            logger.error(f"❌ Failed to scan documents: {str(e)}")
            return []

    def _extract_pdf_text(self, pdf_path: str) -> str:
        """Extract text content from a PDF file"""
        try:
            text_content = []
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text:
                        text_content.append(text)
            return "\n".join(text_content)
        except Exception as e:
            logger.warning(f"⚠️ PDF extraction failed for {pdf_path}: {str(e)}")
            return ""

    async def _analyze_relevance_with_embeddings(self, documents: List[Dict], missing_topic: str) -> tuple:
        """
        Analyze document relevance using semantic similarity with sentence embeddings

        Args:
            documents: List of document metadata
            missing_topic: The topic to match

        Returns:
            Tuple of (selected_document, alternative_documents)
        """
        try:
            logger.info("🔍 Analyzing document relevance with semantic embeddings...")

            # Generate embedding for the missing topic
            topic_embedding = self.embedding_model.encode([missing_topic])

            # Calculate relevance scores for each document
            for doc in documents:
                # Use document title and content preview for matching
                doc_text = f"{doc['file_name']} {doc['content_preview']}"
                doc_embedding = self.embedding_model.encode([doc_text])

                # Calculate cosine similarity
                similarity = cosine_similarity(topic_embedding, doc_embedding)[0][0]
                doc['relevance_score'] = float(similarity)

            # Sort by relevance score
            documents_sorted = sorted(documents, key=lambda x: x['relevance_score'], reverse=True)

            selected_doc = documents_sorted[0] if documents_sorted else None
            alternative_docs = documents_sorted[1:] if len(documents_sorted) > 1 else []

            if selected_doc:
                logger.info(f"📊 Top match: {selected_doc['file_name']} (score: {selected_doc['relevance_score']:.3f})")

            return selected_doc, alternative_docs

        except Exception as e:
            logger.error(f"❌ Failed to analyze documents for relevance: {str(e)}")
            # Fallback to simple matching
            return self._analyze_relevance_simple(documents, missing_topic)

    def _analyze_relevance_simple(self, documents: List[Dict], missing_topic: str) -> tuple:
        """
        Simple keyword-based relevance matching (fallback method)

        Args:
            documents: List of document metadata
            missing_topic: The topic to match

        Returns:
            Tuple of (selected_document, alternative_documents)
        """
        logger.info("🔍 Using simple keyword matching...")

        topic_keywords = missing_topic.lower().split()

        for doc in documents:
            # Simple keyword matching
            doc_text = f"{doc['file_name']} {doc['content_preview']}".lower()
            matches = sum(1 for keyword in topic_keywords if keyword in doc_text)
            doc['relevance_score'] = matches / max(len(topic_keywords), 1)

        # Sort by relevance score
        documents_sorted = sorted(documents, key=lambda x: x['relevance_score'], reverse=True)

        selected_doc = documents_sorted[0] if documents_sorted else None
        alternative_docs = documents_sorted[1:] if len(documents_sorted) > 1 else []

        return selected_doc, alternative_docs
