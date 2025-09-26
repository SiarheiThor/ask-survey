import json
import faiss
import numpy as np
from pathlib import Path
from typing import List, Tuple

# Assuming a get_embedding function is available
# In a real scenario, this would be imported from a shared module
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


client = OpenAI()

def get_embedding(text: str, model="text-embedding-3-small") -> List[float]:
    """Get embedding vector for a text string using an OpenAI model."""
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

def search_similar_segments(
    query: str,
    vector_store_path: Path,
    top_k: int = 5
) -> List[dict]:
    """
    Performs similarity search on a vector store of segmentation analyses.

    Args:
        query: The user's search query.
        vector_store_path: Path to the vector store JSON file.
        top_k: The number of top results to return.

    Returns:
        A list of dictionaries, where each dictionary contains the 'key' and 'summary_key' of a top matching segment.
    """
    if not vector_store_path.exists():
        raise FileNotFoundError(f"Vector store not found at {vector_store_path}")

    print(f"Searching for segments related to: '{query}'")

    # 1. Load the vector store
    with open(vector_store_path, 'r') as f:
        vector_store = json.load(f)
    
    if not vector_store:
        print("Vector store is empty.")
        return []

    # 2. Embed the query
    try:
        query_vector = np.array([get_embedding(query)]).astype('float32')
    except Exception as e:
        print(f"Error generating embedding for query: {e}")
        return []

    # 3. Prepare the FAISS index
    keys = [item['key'] for item in vector_store]
    summary_keys = {item['key']: item['summary_key'] for item in vector_store}
    vectors = np.array([item['vector'] for item in vector_store]).astype('float32')
    
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    # 4. Perform the search
    distances, indices = index.search(query_vector, top_k)

    # 5. Return the top matching keys and their summaries
    results = []
    for i in indices[0]:
        if i != -1: # faiss returns -1 for no result
            top_key = keys[i]
            results.append({
                "key": top_key,
                "summary_key": summary_keys[top_key]
            })
            
    print(f"Found {len(results)} relevant segments.")
    return results

if __name__ == '__main__':
    project_root = Path(__file__).parent.parent.parent
    processed_data_path = project_root / "data" / "processed"
    vector_store_file = processed_data_path / "Mental_Health_Tech_vector_store.json"

    # Example Usage
    if not vector_store_file.exists():
        print(f"Vector store file not found. Please run generate_vector_store.py first.")
    else:
        user_query = "What is the relationship between gender and work interference?"
        top_segments = search_similar_segments(user_query, vector_store_file, top_k=3)
        
        print(f"\nTop 3 segments for query: '{user_query}'")
        for segment in top_segments:
            print(f"  - Key: {segment['key']}, Summary: {segment['summary_key']}")

        user_query_2 = "How does company size affect benefits?"
        top_segments_2 = search_similar_segments(user_query_2, vector_store_file, top_k=3)

        print(f"\nTop 3 segments for query: '{user_query_2}'")
        for segment in top_segments_2:
            print(f"  - Key: {segment['key']}, Summary: {segment['summary_key']}")
