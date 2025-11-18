"""
Topic modeling service using BERTopic + SentenceTransformer.

Exposes functions to extract topics from a list of sentences or a PDF file.
"""

from typing import List, Dict, Any, Optional, Union
import re
import logging
import torch
import threading

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

# PDF processing
import io
import pdfplumber

logger = logging.getLogger(__name__)


_embedding_model: Optional[SentenceTransformer] = None
_embedding_lock = threading.Lock()


def _get_device() -> str:
    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _get_embedding_model(model_name: str = "all-MiniLM-L6-v2", trace: Optional[List[str]] = None) -> SentenceTransformer:
    global _embedding_model
    with _embedding_lock:
        if _embedding_model is None:
            device = _get_device()
            msg = f"Loading SentenceTransformer '{model_name}' on {device}"
            logger.info(msg)
            if trace is not None:
                trace.append(msg)
            _embedding_model = SentenceTransformer(model_name, device=device)
    return _embedding_model


def _simple_keyword_grouping(sentences: List[str], original_sentences: List[str], trace: List[str]) -> Dict[str, Any]:
    """Simple keyword-based topic grouping for very small datasets."""
    from collections import Counter
    import re
    
    # Extract keywords from all sentences
    all_words = []
    for sentence in sentences:
        # Simple word extraction (remove punctuation, lowercase)
        words = re.findall(r'\b[a-zA-Z]{3,}\b', sentence.lower())
        all_words.extend(words)
    
    # Get most common words as keywords
    word_counts = Counter(all_words)
    common_words = [word for word, count in word_counts.most_common(10)]
    
    # Create a single topic with all sentences
    topic_list = [{
        "topic_id": 0,
        "label": "Main Topic",
        "keywords": common_words[:10] if common_words else ["content", "text", "document"],
        "size": len(sentences),
    }]
    
    meta = {
        "total_input": len(original_sentences),
        "total_used": len(sentences),
        "outlier_count": 0,
        "topic_count": 1,
        "trace": trace + ["Simple keyword grouping completed"],
        "simple_grouping_used": True,
    }
    
    return {"topics": topic_list, "assignments": [], "meta": meta}


def _split_sentences(text: str) -> List[str]:
    """A lightweight sentence splitter suitable for English prose.
    Splits on punctuation followed by whitespace and capital letter, while
    keeping abbreviations intact as best as possible without heavy deps.
    """
    if not text:
        return []
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Split heuristically on sentence boundaries
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    # Clean and filter
    sentences = [p.strip() for p in parts if p and len(p.strip()) > 0]
    return sentences


def topics_from_sentences(
    sentences: List[str],
    *,
    min_topic_size: int = 10,
    nr_topics: Optional[Union[int, str]] = "auto",
    top_n_words: int = 10,
    calculate_probabilities: bool = True,
    max_sentences: int = 3000,
) -> Dict[str, Any]:
    """Run BERTopic over a list of sentences and return topic info.

    Returns a dict with keys: topics, assignments, meta.
    """
    trace: List[str] = []
    # Basic validation and cleanup
    cleaned = [s.strip() for s in sentences if isinstance(s, str) and s.strip()]
    if not cleaned:
        return {"topics": [], "assignments": [], "meta": {"message": "No valid sentences", "trace": trace}}

    # Debug logging
    logger.info(f"Input sentences: {len(sentences)}")
    logger.info(f"Cleaned sentences: {len(cleaned)}")
    for i, sentence in enumerate(cleaned[:5]):  # Log first 5 sentences
        logger.info(f"Sentence {i+1}: {sentence[:100]}...")
    
    trace.append(f"Preprocessed {len(sentences)} input sentences → {len(cleaned)} valid sentences")

    if len(cleaned) > max_sentences:
        logger.info(f"Capping sentences from {len(cleaned)} to {max_sentences}")
        trace.append(f"Capped sentences from {len(cleaned)} to {max_sentences}")
        cleaned = cleaned[:max_sentences]

    # Prepare models
    trace.append("Preparing embedding model")
    embedding_model = _get_embedding_model(trace=trace)

    # Configure BERTopic with dimensionality reduction for small datasets
    trace.append("Configuring BERTopic")
    from umap import UMAP
    from hdbscan import HDBSCAN
    
    # Validate dataset size for topic modeling
    if len(cleaned) < 3:
        trace.append(f"Dataset too small ({len(cleaned)} sentences). Need at least 3 sentences.")
        return {"topics": [], "assignments": [], "meta": {"message": "Dataset too small for topic modeling", "trace": trace}}
    
    # For very small datasets, use simple keyword-based grouping
    if len(cleaned) <= 8:
        trace.append("Using simple keyword-based grouping for small dataset")
        return _simple_keyword_grouping(cleaned, sentences, trace)
    
    # Calculate optimal parameters based on dataset size
    n_neighbors = min(15, max(2, len(cleaned) // 3))
    # Ensure n_components is much smaller than dataset size to avoid the eigsh error
    n_components = min(5, max(2, len(cleaned) // 2))
    min_cluster_size = max(2, min(min_topic_size, len(cleaned) // 3))
    
    # Additional safety check for UMAP parameters
    if n_components >= len(cleaned):
        n_components = max(2, len(cleaned) // 2)
    if n_neighbors >= len(cleaned):
        n_neighbors = max(2, len(cleaned) // 2)
    
    trace.append(f"Dataset size: {len(cleaned)}, n_neighbors: {n_neighbors}, n_components: {n_components}, min_cluster_size: {min_cluster_size}")
    
    # Use smaller UMAP dimensions for small datasets
    umap_model = UMAP(
        n_neighbors=n_neighbors, 
        n_components=n_components,
        min_dist=0.0,
        metric='cosine',
        random_state=42,
        low_memory=True  # Use less memory for small datasets
    )
    
    # Configure HDBSCAN for small datasets with more lenient parameters
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=max(1, min_cluster_size // 2),  # More lenient
        metric='euclidean',
        cluster_selection_method='eom',
        prediction_data=True,
        allow_single_cluster=True  # Allow single cluster if needed
    )
    
    # For datasets with potential issues, disable auto topic reduction
    # The "auto" parameter can cause "list index out of range" errors in BERTopic
    if nr_topics == "auto" and len(cleaned) < 50:
        nr_topics_param = None  # Disable auto reduction for smaller datasets
        trace.append(f"Disabled auto topic reduction to prevent BERTopic errors (dataset size: {len(cleaned)})")
    else:
        nr_topics_param = nr_topics
    
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        min_topic_size=min_cluster_size,
        nr_topics=nr_topics_param,
        top_n_words=top_n_words,
        calculate_probabilities=calculate_probabilities,
        verbose=False,
    )

    # Fit and transform with error handling
    trace.append("Fitting and transforming with BERTopic")
    try:
        topics, probs = topic_model.fit_transform(cleaned)
        trace.append("Finished fit_transform")
        logger.info(f"BERTopic fit_transform successful: {len(set(topics))} unique topics found")
    except Exception as e:
        import traceback
        error_msg = f"BERTopic fit_transform failed: {str(e)}"
        trace.append(error_msg)
        logger.error(f"{error_msg}\nTraceback: {traceback.format_exc()}")
        
        # Fallback: create a single topic with all documents
        trace.append("Falling back to single topic grouping")
        topic_list = [{
            "topic_id": 0,
            "label": "General Topic",
            "keywords": ["general", "content", "text", "document", "topic"],
            "size": len(cleaned),
        }]
        
        meta = {
            "total_input": len(sentences),
            "total_used": len(cleaned),
            "outlier_count": 0,
            "topic_count": 1,
            "trace": trace,
            "fallback_used": True,
        }
        
        return {"topics": topic_list, "assignments": [], "meta": meta}

    # Build topic summaries
    topic_list: List[Dict[str, Any]] = []
    
    try:
        topic_info = topic_model.get_topic_info()  # DataFrame-like
        trace.append(f"Retrieved topic info with {len(topic_info)} rows")
        logger.info(f"Topic info shape: {topic_info.shape if hasattr(topic_info, 'shape') else 'Unknown'}")
        
        if len(topic_info) == 0:
            trace.append("No topics found in topic_info")
        else:
            # Count outliers
            outlier_count = 0
            for idx in range(len(topic_info)):
                try:
                    row = topic_info.iloc[idx]
                    topic_id = int(row["Topic"])  # -1 is outliers
                    logger.debug(f"Processing topic {topic_id} at index {idx}")
                    if topic_id == -1:
                        outlier_count = int(row.get("Count", 0))
                        continue
                        
                    # Get keywords using the most reliable method
                    keywords = []
                    try:
                        # Try to get keywords directly from the model
                        words_scores = topic_model.get_topic(topic_id)
                        if words_scores and len(words_scores) > 0:
                            keywords = [word for word, score in words_scores[:10]]
                    except Exception as e:
                        logger.debug(f"Could not get keywords for topic {topic_id}: {e}")
                        keywords = []
                    
                    # Fallback: try to get from representation column if available
                    if not keywords:
                        try:
                            rep = row.get("Representation", None)
                            if rep and isinstance(rep, list):
                                keywords = [str(w) for w in rep[:10]]
                            elif rep and isinstance(rep, str):
                                keywords = [w.strip() for w in rep.split(',')[:10] if w.strip()]
                        except Exception:
                            pass
                    
                    # Final fallback: generic keywords
                    if not keywords:
                        keywords = [f"term_{i}" for i in range(5)]
                    
                    topic_list.append({
                        "topic_id": topic_id,
                        "label": str(row.get("Name", f"Topic {topic_id}")),
                        "keywords": keywords,
                        "size": int(row.get("Count", 0)),
                    })
                except Exception as e:
                    logger.error(f"Error processing topic {idx}: {e}")
                    trace.append(f"Warning: Error processing topic {idx}: {e}")
                    continue
                    
    except Exception as e:
        logger.error(f"Error getting topic info: {e}")
        trace.append(f"Warning: Error getting topic info: {e}")
        
        # If we can't get proper topics, try to create a basic grouping
        if len(topics) > 0:
            unique_topics = list(set(topics))
            for topic_id in unique_topics:
                if topic_id != -1:  # Skip outliers
                    count = topics.count(topic_id)
                    topic_list.append({
                        "topic_id": topic_id,
                        "label": f"Topic {topic_id}",
                        "keywords": ["content", "text", "document"],
                        "size": count,
                    })
    
    # If no topics found (all outliers), create a fallback topic using simple keyword extraction
    if len(topic_list) == 0 and len(cleaned) > 0:
        trace.append("All sentences classified as outliers. Creating fallback topic from keywords.")
        logger.warning(f"All {len(cleaned)} sentences were classified as outliers by HDBSCAN")
        
        # Use simple keyword extraction as fallback
        from collections import Counter
        import re
        
        all_words = []
        for sentence in cleaned:
            words = re.findall(r'\b[a-zA-Z]{3,}\b', sentence.lower())
            all_words.extend(words)
        
        word_counts = Counter(all_words)
        common_words = [word for word, count in word_counts.most_common(10)]
        
        topic_list = [{
            "topic_id": 0,
            "label": "General Content",
            "keywords": common_words if common_words else ["content", "text", "document"],
            "size": len(cleaned),
        }]
        
        outlier_count = len(cleaned)  # All were outliers

    # As requested, return only topics; skip per-sentence assignments for stability
    assignments: List[Dict[str, Any]] = []

    # Calculate outlier count
    if 'outlier_count' not in locals():
        outlier_count = int(sum(1 for t in topics if t == -1))
    
    meta = {
        "total_input": len(sentences),
        "total_used": len(cleaned),
        "outlier_count": outlier_count,
        "topic_count": len(topic_list),
        "trace": trace,
    }

    return {"topics": topic_list, "assignments": assignments, "meta": meta}


def topics_from_pdf(
    file_bytes: bytes,
    *,
    max_pages: Optional[int] = None,
    min_topic_size: int = 10,
    nr_topics: Optional[Union[int, str]] = "auto",
    top_n_words: int = 10,
    calculate_probabilities: bool = True,
    max_sentences: int = 3000,
) -> Dict[str, Any]:
    """Extract text from a PDF (bytes), split to sentences, and run topic modeling."""
    trace: List[str] = ["Opening PDF"]
    # Extract text
    sentences: List[str] = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        pages = pdf.pages[:max_pages] if max_pages else pdf.pages
        for page in pages:
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if not text:
                continue
            page_sentences = _split_sentences(text)
            sentences.extend(page_sentences)

    result = topics_from_sentences(
        sentences,
        min_topic_size=min_topic_size,
        nr_topics=nr_topics,
        top_n_words=top_n_words,
        calculate_probabilities=calculate_probabilities,
        max_sentences=max_sentences,
    )
    # Merge PDF-specific trace
    result.setdefault("meta", {}).setdefault("trace", [])
    result["meta"]["trace"] = trace + result["meta"]["trace"]
    return result
