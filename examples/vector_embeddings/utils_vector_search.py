import json
import faiss
import numpy as np
from typing import List, Dict, Any, Tuple
from src.utils_descr_embedding import get_embedding
import matplotlib.pyplot as plt

def similarity_search(query: str, json_vector_path: str, top_k: int = 5) -> List[str]:
    """
    Perform similarity search using FAISS.
    
    Args:
        query: The search query string
        json_vector_path: Path to the JSON file containing id:vector pairs
        top_k: Number of top results to return
        
    Returns:
        List of IDs that best match the query
    """
    # Get embedding for the query
    query_embedding = get_embedding(query)
    query_embedding_np = np.array(query_embedding).astype('float32').reshape(1, -1)
    
    # Load vectors from JSON
    with open(json_vector_path, 'r') as f:
        vector_store = json.load(f)
    
    # Extract IDs and vectors
    ids = list(vector_store.keys())
    vectors = np.array([vector_store[id] for id in ids]).astype('float32')
    
    # Create FAISS index
    dimension = len(query_embedding)
    index = faiss.IndexFlatL2(dimension)  # L2 distance (Euclidean)
    
    # Add vectors to the index
    index.add(vectors)
    
    # Search
    distances, indices = index.search(query_embedding_np, top_k)
    
    # Get the corresponding IDs
    result_ids = [ids[idx] for idx in indices[0]]
    
    return result_ids

def similarity_search_with_scores(query: str, json_vector_path: str, top_k: int = 5) -> List[Tuple[str, float]]:
    """
    Perform similarity search using FAISS and return IDs with similarity scores.
    
    Args:
        query: The search query string
        json_vector_path: Path to the JSON file containing id:vector pairs
        top_k: Number of top results to return
        
    Returns:
        List of tuples (ID, score) that best match the query
    """
    # Get embedding for the query
    query_embedding = get_embedding(query)
    query_embedding_np = np.array(query_embedding).astype('float32').reshape(1, -1)
    
    # Load vectors from JSON
    with open(json_vector_path, 'r') as f:
        vector_store = json.load(f)
    
    # Extract IDs and vectors
    ids = list(vector_store.keys())
    vectors = np.array([vector_store[id] for id in ids]).astype('float32')
    
    # Create FAISS index
    dimension = len(query_embedding)
    index = faiss.IndexFlatL2(dimension)  # L2 distance (Euclidean)
    
    # Add vectors to the index
    index.add(vectors)
    
    # Search
    distances, indices = index.search(query_embedding_np, top_k)
    
    # Convert distances to similarity scores (smaller distance = higher similarity)
    # Using a simple conversion: similarity = 1 / (1 + distance)
    similarities = [1 / (1 + dist) for dist in distances[0]]
    
    # Get the corresponding IDs with scores
    results = [(ids[idx], sim) for idx, sim in zip(indices[0], similarities)]
    
    return results

def similarity_search_elbow(query: str, json_vector_path: str) -> List[str]:
    """
    Perform similarity search using FAISS and use the elbow method to determine threshold.
    
    Args:
        query: The search query string
        json_vector_path: Path to the JSON file containing id:vector pairs
        
    Returns:
        List of IDs that match the query above the elbow threshold
    """
    # Get all results with scores
    results = explore_similarity_distribution(query, json_vector_path)
    
    # Extract scores
    scores = [score for _, score in results]
    
    # Find the elbow point (where the rate of change in scores is highest)
    # This is a simple implementation - more sophisticated methods exist
    if len(scores) <= 2:
        return [id for id, _ in results]
    
    diffs = [scores[i] - scores[i+1] for i in range(len(scores)-1)]
    elbow_idx = np.argmax(diffs)
    threshold = scores[elbow_idx]
    
    # Filter by threshold
    filtered_results = [(id, score) for id, score in results if score >= threshold]
    
    return [id for id, _ in filtered_results]

def enhanced_elbow_method(query: str, json_vector_path: str, smoothing: int = 0) -> List[str]:
    """
    Enhanced elbow method with optional smoothing and visualization.
    
    Args:
        query: The search query string
        json_vector_path: Path to the JSON file containing id:vector pairs
        smoothing: Apply moving average smoothing with this window size
        
    Returns:
        List of IDs that match the query above the elbow threshold
    """
    # Get all results with scores
    results = explore_similarity_distribution(query, json_vector_path)
    
    # Extract scores
    scores = [score for _, score in results]
    
    # Apply smoothing if requested
    if smoothing > 0 and len(scores) > smoothing:
        smoothed_scores = []
        for i in range(len(scores) - smoothing + 1):
            smoothed_scores.append(sum(scores[i:i+smoothing]) / smoothing)
        scores = smoothed_scores
    
    # Calculate differences between consecutive scores
    diffs = [scores[i] - scores[i+1] for i in range(len(scores)-1)]
    
    # Find the elbow point
    elbow_idx = np.argmax(diffs)
    threshold = scores[elbow_idx]
    
    # Optional: Visualization code
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.plot(scores, 'b-', label='Similarity Scores')
    plt.axvline(x=elbow_idx, color='r', linestyle='--', label=f'Elbow at {elbow_idx}')
    plt.axhline(y=threshold, color='g', linestyle='--', label=f'Threshold: {threshold:.4f}')
    plt.xlabel('Rank')
    plt.ylabel('Similarity Score')
    plt.title('Elbow Method for Similarity Threshold')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Filter by threshold
    filtered_results = [(id, score) for id, score in results[:len(scores)] if score >= threshold]
    
    return [id for id, _ in filtered_results]

def explore_similarity_distribution(query: str, json_vector_path: str) -> List[Tuple[str, float]]:
    """
    Return all vectors with their similarity scores to help determine a good threshold.
    
    Args:
        query: The search query string
        json_vector_path: Path to the JSON file containing id:vector pairs
        
    Returns:
        List of tuples (ID, score) for all vectors, sorted by similarity
    """
    # Get embedding for the query
    query_embedding = get_embedding(query)
    query_embedding_np = np.array(query_embedding).astype('float32').reshape(1, -1)
    
    # Load vectors from JSON
    with open(json_vector_path, 'r') as f:
        vector_store = json.load(f)
    
    # Extract IDs and vectors
    ids = list(vector_store.keys())
    vectors = np.array([vector_store[id] for id in ids]).astype('float32')
    
    # Create FAISS index
    dimension = len(query_embedding)
    index = faiss.IndexFlatL2(dimension)  # L2 distance (Euclidean)
    
    # Add vectors to the index
    index.add(vectors)
    
    # Search for all vectors
    total_vectors = len(ids)
    distances, indices = index.search(query_embedding_np, total_vectors)
    
    # Convert distances to similarity scores
    similarities = [1 / (1 + dist) for dist in distances[0]]
    
    # Get all IDs with scores
    results = [(ids[idx], sim) for idx, sim in zip(indices[0], similarities)]
    
    return results
