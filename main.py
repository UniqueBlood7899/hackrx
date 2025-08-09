# main.py
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import List, Dict, Any
import uvicorn
import requests
import io
from pypdf import PdfReader
import docx
import email
from email.mime.text import MIMEText
import openai
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import re
import logging
from pathlib import Path
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
from datetime import datetime
import google.generativeai as genai
from config import config
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="LLM-Powered Query-Retrieval System",
    description="General-purpose intelligent document processing and query answering system",
    version="2.0.0"
)

class QueryRequest(BaseModel):
    documents: str
    questions: List[str]

class QueryResponse(BaseModel):
    answers: List[str]

class DocumentProcessor:
    """Handles document parsing and text extraction"""
    
    def __init__(self):
        self.supported_formats = {'.pdf', '.docx', '.txt'}
    
    def extract_text_from_pdf(self, content: bytes) -> str:
        """Extract text from PDF content using pypdf"""
        try:
            reader = PdfReader(io.BytesIO(content))
            text = ""
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    # Add page markers for better context
                    text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
            
            # Clean up the text while preserving structure
            text = re.sub(r'\n{3,}', '\n\n', text)  # Reduce excessive newlines
            text = re.sub(r'[ \t]+', ' ', text)     # Normalize spaces/tabs
            text = text.strip()
            
            return text
        except Exception as e:
            logger.error(f"Error extracting PDF text: {e}")
            return ""
    
    def extract_text_from_docx(self, content: bytes) -> str:
        """Extract text from DOCX content"""
        try:
            doc = docx.Document(io.BytesIO(content))
            text = ""
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text += paragraph.text + "\n"
            return text
        except Exception as e:
            logger.error(f"Error extracting DOCX text: {e}")
            return ""
    
    def download_and_extract(self, url: str) -> str:
        """Download document from URL and extract text"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, timeout=60, headers=headers)
            response.raise_for_status()
            
            content = response.content
            logger.info(f"Downloaded {len(content)} bytes from URL")
            
            # Determine file type from URL or content
            if '.pdf' in url.lower() or content.startswith(b'%PDF'):
                text = self.extract_text_from_pdf(content)
            elif '.docx' in url.lower() or content.startswith(b'PK'):
                text = self.extract_text_from_docx(content)
            elif '.txt' in url.lower():
                text = content.decode('utf-8')
            else:
                # Try PDF first, then DOCX
                text = self.extract_text_from_pdf(content)
                if not text:
                    text = self.extract_text_from_docx(content)
            
            if not text or len(text.strip()) < 100:
                logger.error("Extracted text is too short or empty")
                raise ValueError("Failed to extract meaningful text from document")
            
            logger.info(f"Successfully extracted {len(text)} characters")
            return text
                
        except Exception as e:
            logger.error(f"Error downloading/extracting document: {e}")
            raise HTTPException(status_code=400, detail=f"Failed to process document: {str(e)}")

class AdvancedTextChunker:
    """Advanced text chunking for optimal retrieval across different document types"""
    
    def __init__(self, chunk_size: int = 800, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_intelligently(self, text: str) -> List[str]:
        """Intelligent chunking that adapts to document structure"""
        
        # Try different chunking strategies and pick the best
        chunks_by_structure = self._chunk_by_document_structure(text)
        chunks_by_paragraphs = self._chunk_by_paragraphs(text)
        chunks_by_sentences = self._chunk_by_sentences(text)
        
        # Choose the best chunking strategy based on chunk quality
        all_strategies = [
            ("structure", chunks_by_structure),
            ("paragraphs", chunks_by_paragraphs),
            ("sentences", chunks_by_sentences)
        ]
        
        best_chunks = self._select_best_chunks(all_strategies)
        
        # Add sliding window chunks for better coverage
        sliding_chunks = self._create_sliding_windows(text)
        
        # Combine and deduplicate
        final_chunks = self._combine_and_deduplicate(best_chunks, sliding_chunks)
        
        logger.info(f"Created {len(final_chunks)} intelligent chunks")
        return final_chunks
    
    def _chunk_by_document_structure(self, text: str) -> List[str]:
        """Chunk by document structure (sections, subsections, etc.)"""
        # Universal patterns for different document types
        section_patterns = [
            r'\n(?:Chapter|CHAPTER)\s+\d+[^\n]*\n',           # Chapters
            r'\n(?:Section|SECTION)\s+\d+[^\n]*\n',           # Sections
            r'\n\d+\.\s+[A-Z][^\n]*\n',                       # Numbered sections
            r'\n[A-Z][A-Z\s]{3,}[A-Z]\n',                     # ALL CAPS headers
            r'\n(?:Part|PART)\s+[IVX]+[^\n]*\n',              # Parts (Roman numerals)
            r'\n--- Page \d+ ---\n',                          # Page breaks
            r'\n(?:Definition|Theorem|Lemma|Corollary)[^\n]*\n' # Mathematical terms
        ]
        
        chunks = []
        current_pos = 0
        split_points = []
        
        for pattern in section_patterns:
            for match in re.finditer(pattern, text):
                split_points.append(match.start())
        
        # Sort split points
        split_points = sorted(set(split_points))
        
        if not split_points:
            return [text]  # No structure found, return whole text
        
        # Create chunks from split points
        for i, split_point in enumerate(split_points):
            if i == 0 and split_point > 0:
                chunk = text[:split_point].strip()
                if len(chunk) > 100:
                    chunks.append(chunk)
            
            if i < len(split_points) - 1:
                chunk = text[split_point:split_points[i+1]].strip()
            else:
                chunk = text[split_point:].strip()
            
            if len(chunk) > 100:
                if len(chunk) > self.chunk_size:
                    # Split large chunks further
                    sub_chunks = self._split_large_chunk(chunk)
                    chunks.extend(sub_chunks)
                else:
                    chunks.append(chunk)
        
        return chunks
    
    def _chunk_by_paragraphs(self, text: str) -> List[str]:
        """Chunk by paragraphs with intelligent grouping"""
        paragraphs = re.split(r'\n\s*\n', text)
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            if len(current_chunk + paragraph) <= self.chunk_size:
                current_chunk += paragraph + "\n\n"
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                if len(paragraph) > self.chunk_size:
                    # Split very long paragraphs
                    sub_chunks = self._split_large_chunk(paragraph)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = paragraph + "\n\n"
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _chunk_by_sentences(self, text: str) -> List[str]:
        """Chunk by sentences for fine-grained retrieval"""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            if len(current_chunk + sentence) <= self.chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _create_sliding_windows(self, text: str) -> List[str]:
        """Create sliding window chunks for better coverage"""
        words = text.split()
        window_size = self.chunk_size // 5  # Average word length ~5 chars
        step_size = window_size - (self.overlap // 5)
        
        chunks = []
        for i in range(0, len(words) - window_size + 1, step_size):
            chunk_words = words[i:i + window_size]
            chunk = ' '.join(chunk_words)
            if len(chunk) >= 200:  # Minimum chunk size
                chunks.append(chunk)
        
        return chunks
    
    def _split_large_chunk(self, chunk: str) -> List[str]:
        """Split chunks that are too large"""
        if len(chunk) <= self.chunk_size:
            return [chunk]
        
        # Try splitting by sentences first
        sentences = re.split(r'(?<=[.!?])\s+', chunk)
        if len(sentences) > 1:
            sub_chunks = []
            current = ""
            
            for sentence in sentences:
                if len(current + sentence) <= self.chunk_size:
                    current += sentence + " "
                else:
                    if current:
                        sub_chunks.append(current.strip())
                    current = sentence + " "
            
            if current:
                sub_chunks.append(current.strip())
            
            return sub_chunks
        
        # If no sentences, split by character count with word boundaries
        words = chunk.split()
        sub_chunks = []
        current = ""
        
        for word in words:
            if len(current + word) <= self.chunk_size:
                current += word + " "
            else:
                if current:
                    sub_chunks.append(current.strip())
                current = word + " "
        
        if current:
            sub_chunks.append(current.strip())
        
        return sub_chunks
    
    def _select_best_chunks(self, strategies: List[tuple]) -> List[str]:
        """Select the best chunking strategy based on quality metrics"""
        best_score = 0
        best_chunks = []
        
        for name, chunks in strategies:
            score = self._evaluate_chunks(chunks)
            logger.info(f"Chunking strategy '{name}': {len(chunks)} chunks, score: {score:.3f}")
            
            if score > best_score:
                best_score = score
                best_chunks = chunks
        
        return best_chunks
    
    def _evaluate_chunks(self, chunks: List[str]) -> float:
        """Evaluate chunk quality based on various metrics"""
        if not chunks:
            return 0.0
        
        # Metrics for chunk quality
        avg_length = sum(len(chunk) for chunk in chunks) / len(chunks)
        length_variance = sum((len(chunk) - avg_length) ** 2 for chunk in chunks) / len(chunks)
        length_score = 1.0 / (1.0 + length_variance / 1000.0)  # Prefer consistent lengths
        
        # Prefer chunks with complete sentences
        complete_sentences = sum(1 for chunk in chunks if chunk.strip().endswith('.'))
        sentence_score = complete_sentences / len(chunks)
        
        # Prefer reasonable number of chunks (not too many, not too few)
        count_score = min(len(chunks) / 50.0, 1.0)  # Ideal around 50 chunks
        
        return (length_score + sentence_score + count_score) / 3.0
    
    def _combine_and_deduplicate(self, primary_chunks: List[str], secondary_chunks: List[str]) -> List[str]:
        """Combine chunks and remove duplicates"""
        all_chunks = primary_chunks.copy()
        
        # Add secondary chunks that don't overlap significantly
        for sec_chunk in secondary_chunks:
            is_duplicate = False
            for prim_chunk in primary_chunks:
                if self._chunks_overlap_significantly(sec_chunk, prim_chunk):
                    is_duplicate = True
                    break
            
            if not is_duplicate and len(sec_chunk) >= 200:
                all_chunks.append(sec_chunk)
        
        # Remove very short chunks
        final_chunks = [chunk for chunk in all_chunks if len(chunk.strip()) >= 150]
        
        return final_chunks
    
    def _chunks_overlap_significantly(self, chunk1: str, chunk2: str, threshold: float = 0.7) -> bool:
        """Check if two chunks overlap significantly"""
        words1 = set(chunk1.lower().split())
        words2 = set(chunk2.lower().split())
        
        if not words1 or not words2:
            return False
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        jaccard_similarity = len(intersection) / len(union)
        return jaccard_similarity > threshold

class UniversalRetriever:
    """Universal retrieval system that works well across different document types"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            self.model = SentenceTransformer(model_name)
            self.use_embeddings = True
            logger.info(f"Loaded sentence transformer: {model_name}")
        except Exception as e:
            logger.warning(f"Failed to load sentence transformer: {e}. Using TF-IDF fallback.")
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(
                max_features=10000,
                stop_words='english',
                ngram_range=(1, 3),
                lowercase=True,
                max_df=0.95,
                min_df=2
            )
            self.use_embeddings = False
            
        self.index = None
        self.chunks = []
        self.embeddings = None
        self.tfidf_matrix = None
    
    def build_index(self, chunks: List[str]):
        """Build comprehensive search index"""
        self.chunks = chunks
        
        if self.use_embeddings:
            self._build_embedding_index(chunks)
        
        # Always build TF-IDF as backup/complement
        self._build_tfidf_index(chunks)
    
    def _build_embedding_index(self, chunks: List[str]):
        """Build FAISS index for semantic search"""
        logger.info(f"Creating embeddings for {len(chunks)} chunks")
        self.embeddings = self.model.encode(chunks, show_progress_bar=False, batch_size=32)
        
        # Create FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings)
        
        logger.info(f"Built FAISS index with dimension {dimension}")
    
    def _build_tfidf_index(self, chunks: List[str]):
        """Build TF-IDF index for keyword search"""
        logger.info(f"Building TF-IDF index for {len(chunks)} chunks")
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 3),
            lowercase=True,
            max_df=0.95,
            min_df=2
        )
        
        self.tfidf_matrix = self.vectorizer.fit_transform(chunks)
        logger.info("Built TF-IDF index")
    
    def search(self, query: str, k: int = 8) -> List[Dict[str, Any]]:
        """Universal search that combines multiple strategies"""
        
        results = []
        
        # Semantic search if available
        if self.use_embeddings and self.index is not None:
            semantic_results = self._semantic_search(query, k)
            results.extend(semantic_results)
        
        # TF-IDF search
        if self.tfidf_matrix is not None:
            tfidf_results = self._tfidf_search(query, k)
            results.extend(tfidf_results)
        
        # BM25-style search for exact matches
        bm25_results = self._bm25_search(query, k)
        results.extend(bm25_results)
        
        # Combine and rank all results
        final_results = self._rank_and_deduplicate(results, query, k)
        
        return final_results
    
    def _semantic_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """Semantic search using embeddings"""
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        scores, indices = self.index.search(query_embedding, min(k * 2, len(self.chunks)))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and score > 0.1:  # Minimum relevance threshold
                results.append({
                    'text': self.chunks[idx],
                    'score': float(score),
                    'index': int(idx),
                    'method': 'semantic'
                })
        
        return results
    
    def _tfidf_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """TF-IDF based search"""
        from sklearn.metrics.pairwise import cosine_similarity
        
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        top_indices = similarities.argsort()[-k*2:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.01:  # Minimum similarity threshold
                results.append({
                    'text': self.chunks[idx],
                    'score': float(similarities[idx]),
                    'index': int(idx),
                    'method': 'tfidf'
                })
        
        return results
    
    def _bm25_search(self, query: str, k: int) -> List[Dict[str, Any]]:
        """BM25-style search for exact term matching"""
        query_terms = set(re.findall(r'\b\w+\b', query.lower()))
        
        scored_chunks = []
        for i, chunk in enumerate(self.chunks):
            chunk_lower = chunk.lower()
            chunk_terms = re.findall(r'\b\w+\b', chunk_lower)
            
            # Calculate BM25-like score
            score = 0
            for term in query_terms:
                if term in chunk_lower:
                    # Term frequency
                    tf = chunk_terms.count(term)
                    # Simple BM25 approximation
                    score += (tf * 2.2) / (tf + 1.2)
            
            if score > 0:
                scored_chunks.append({
                    'text': chunk,
                    'score': float(score),
                    'index': i,
                    'method': 'bm25'
                })
        
        # Sort and return top results
        scored_chunks.sort(key=lambda x: x['score'], reverse=True)
        return scored_chunks[:k]
    
    def _rank_and_deduplicate(self, all_results: List[Dict], query: str, k: int) -> List[Dict]:
        """Combine results from different methods and rank them"""
        
        # Group by chunk index
        chunk_scores = {}
        
        for result in all_results:
            idx = result['index']
            method = result['method']
            score = result['score']
            
            if idx not in chunk_scores:
                chunk_scores[idx] = {
                    'text': result['text'],
                    'index': idx,
                    'semantic_score': 0.0,
                    'tfidf_score': 0.0,
                    'bm25_score': 0.0,
                    'methods': []
                }
            
            chunk_scores[idx][f'{method}_score'] = max(chunk_scores[idx][f'{method}_score'], score)
            if method not in chunk_scores[idx]['methods']:
                chunk_scores[idx]['methods'].append(method)
        
        # Calculate combined scores
        final_results = []
        for idx, data in chunk_scores.items():
            # Weighted combination of different methods
            combined_score = (
                data['semantic_score'] * 0.5 +
                data['tfidf_score'] * 0.3 +
                data['bm25_score'] * 0.2
            )
            
            # Boost score if multiple methods found it relevant
            if len(data['methods']) > 1:
                combined_score *= 1.2
            
            final_results.append({
                'text': data['text'],
                'score': combined_score,
                'index': idx,
                'method': '+'.join(data['methods']),
                'semantic_score': data['semantic_score'],
                'tfidf_score': data['tfidf_score'],
                'bm25_score': data['bm25_score']
            })
        
        # Sort by combined score
        final_results.sort(key=lambda x: x['score'], reverse=True)
        
        return final_results[:k]

class GeneralLLMProcessor:
    """General-purpose LLM processor that works across different domains"""
    
    def __init__(self, provider: str = None, api_key: str = None):
        self.provider = provider or config.LLM_PROVIDER
        
        if self.provider == "google":
            self.api_key = api_key or config.GOOGLE_API_KEY
            if self.api_key:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(config.LLM_MODEL)
            else:
                self.model = None
        elif self.provider == "openai":
            self.api_key = api_key or config.OPENAI_API_KEY
            if self.api_key:
                openai.api_key = self.api_key
            self.model = config.LLM_MODEL
    
    def generate_answer(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Generate answer using general-purpose prompting"""
        
        if not context_chunks:
            return "Information not available in the provided document"
        
        # Prepare context
        context = self._prepare_context(context_chunks)
        
        # Create general-purpose prompt
        prompt = self._create_general_prompt(question, context)
        
        try:
            if self.provider == "google" and self.model:
                return self._generate_with_gemini(prompt)
            elif self.provider == "openai" and self.api_key:
                return self._generate_with_openai(prompt)
            else:
                return self._general_rule_based_answer(question, context_chunks)
                
        except Exception as e:
            logger.error(f"Error generating LLM answer: {e}")
            return self._general_rule_based_answer(question, context_chunks)
    
    def _prepare_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Prepare context from chunks"""
        sorted_chunks = sorted(chunks, key=lambda x: x.get('score', 0), reverse=True)
        
        context_parts = []
        total_length = 0
        max_context_length = 2000
        
        for i, chunk in enumerate(sorted_chunks[:6]):
            chunk_text = chunk['text'].strip()
            if total_length + len(chunk_text) > max_context_length:
                break
            
            score = chunk.get('score', 0)
            method = chunk.get('method', 'unknown')
            
            context_parts.append(f"[Excerpt {i+1}] (Relevance: {score:.3f}, Method: {method})\n{chunk_text}")
            total_length += len(chunk_text)
        
        return "\n\n".join(context_parts)
    
    def _create_general_prompt(self, question: str, context: str) -> str:
        """Create a general-purpose prompt that works across domains"""
        
        prompt = f"""You are an expert document analyst. Answer the question based ONLY on the information provided in the document excerpts below.

DOCUMENT EXCERPTS:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer based STRICTLY on the information in the excerpts above
2. Be precise and factual - include specific details, numbers, dates, and references when available
3. If the question asks about definitions, relationships, or explanations, provide comprehensive answers
4. If the question asks about quantities, measurements, or specifications, include exact values
5. Quote relevant portions of the text when helpful
6. If the information is not available in the excerpts, clearly state: "The information needed to answer this question is not available in the provided document excerpts"
7. Structure your answer clearly and logically

ANSWER:"""
        
        return prompt
    
    def _generate_with_gemini(self, prompt: str) -> str:
        """Generate response using Google Gemini"""
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=500,
                    top_p=0.8,
                    top_k=40
                )
            )
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            raise e
    
    def _generate_with_openai(self, prompt: str) -> str:
        """Generate response using OpenAI"""
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided document context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.1
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise e
    
    def _general_rule_based_answer(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """General rule-based answering when APIs are not available"""
        
        if not context_chunks:
            return "Information not available in the provided document"
        
        question_lower = question.lower()
        
        # Combine top context chunks
        top_chunks = sorted(context_chunks, key=lambda x: x.get('score', 0), reverse=True)[:3]
        combined_text = " ".join([chunk['text'] for chunk in top_chunks])
        
        # General patterns for different question types
        if any(word in question_lower for word in ['what', 'define', 'definition']):
            # Look for definitions or explanations
            best_chunk = top_chunks[0]['text']
            return f"Based on the document: {best_chunk[:400]}..."
        
        elif any(word in question_lower for word in ['how', 'explain', 'describe']):
            # Look for processes or explanations
            best_chunk = top_chunks[0]['text']
            return f"According to the document: {best_chunk[:400]}..."
        
        elif any(word in question_lower for word in ['why', 'reason', 'because']):
            # Look for causation or reasoning
            best_chunk = top_chunks[0]['text']
            return f"The document explains: {best_chunk[:400]}..."
        
        else:
            # Default response
            best_chunk = max(context_chunks, key=lambda x: x.get('score', 0))
            return f"Based on the document: {best_chunk['text'][:400]}..."

class QueryRetrievalSystem:
    """General-purpose query-retrieval system"""
    
    def __init__(self):
        self.document_processor = DocumentProcessor()
        self.text_chunker = AdvancedTextChunker(
            chunk_size=800,
            overlap=200
        )
        self.retriever = UniversalRetriever(model_name=config.EMBEDDING_MODEL)
        self.llm_processor = GeneralLLMProcessor(provider=config.LLM_PROVIDER)
        self.executor = ThreadPoolExecutor(max_workers=config.MAX_WORKERS)
    
    async def process_query(self, request: QueryRequest) -> QueryResponse:
        """Process query request with general-purpose pipeline"""
        
        try:
            # Step 1: Download and extract document text
            logger.info(f"Processing document from URL: {request.documents}")
            document_text = await asyncio.get_event_loop().run_in_executor(
                self.executor, 
                self.document_processor.download_and_extract, 
                request.documents
            )
            
            if not document_text or len(document_text.strip()) < 50:
                raise HTTPException(status_code=400, detail="Document appears to be empty or too short")
            
            logger.info(f"Extracted {len(document_text)} characters from document")
            
            # Step 2: Intelligent chunking
            chunks = self.text_chunker.chunk_intelligently(document_text)
            logger.info(f"Created {len(chunks)} intelligent chunks")
            
            if len(chunks) == 0:
                raise HTTPException(status_code=400, detail="Failed to create document chunks")
            
            # Step 3: Build comprehensive search index
            await asyncio.get_event_loop().run_in_executor(
                self.executor,
                self.retriever.build_index,
                chunks
            )
            
            # Step 4: Process each question
            answers = []
            for i, question in enumerate(request.questions):
                logger.info(f"Processing question {i+1}/{len(request.questions)}: {question}")
                
                # Universal retrieval
                relevant_chunks = await asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    self.retriever.search,
                    question,
                    8
                )
                
                logger.info(f"Found {len(relevant_chunks)} relevant chunks for question {i+1}")
                
                # Generate answer
                answer = await asyncio.get_event_loop().run_in_executor(
                    self.executor,
                    self.llm_processor.generate_answer,
                    question,
                    relevant_chunks
                )
                
                answers.append(answer)
                logger.info(f"Generated answer for question {i+1}")
            
            return QueryResponse(answers=answers)
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

# Initialize the system
query_system = QueryRetrievalSystem()

@app.post("/hackrx/run", response_model=QueryResponse)
async def run_submission(request: QueryRequest):
    """Process documents and answer questions using general-purpose LLM-powered retrieval"""
    return await query_system.process_query(request)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "document_processor": "ready",
            "retriever": "ready", 
            "llm_processor": "ready" if query_system.llm_processor.api_key else "limited"
        }
    }

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "General-Purpose LLM-Powered Query-Retrieval System",
        "version": "2.0.0",
        "endpoints": {
            "submit_query": "/hackrx/run",
            "health_check": "/health"
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
