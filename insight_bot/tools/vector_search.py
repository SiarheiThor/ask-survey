import json
from pathlib import Path
from typing import List

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pydantic_ai import RunContext

from insight_bot.core.agent import InsightAgentDeps, insight_agent

load_dotenv()


client = OpenAI()


def get_embedding(text: str, model="text-embedding-3-small") -> List[float]:
    """Get embedding vector for a text string using an OpenAI model."""
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding


@insight_agent.tool
def search_similar_segments(
    ctx: RunContext[InsightAgentDeps], query: str, top_k: int = 5
) -> List[dict]:
    """
    Performs similarity search on a vector store of segmentation analyses.

    Args:
        ctx: The run context.
        query: The user's search query.
        top_k: The number of top results to return.

    Returns:
        A list of dictionaries, where each dictionary contains the 'key' and 'summary_key' of a top matching segment.
    """
    if not ctx.deps.active_survey:
        return "Error: No active survey has been selected. Please use the `survey_finder` and `set_active_survey` tools first."

    vector_store_path = (
        ctx.deps.processed_data_path
        / f"{ctx.deps.active_survey.replace(' ', '_')}_vector_store.json"
    )

    if not vector_store_path.exists():
        raise FileNotFoundError(f"Vector store not found at {vector_store_path}")

    print(f"Searching for segments related to: '{query}'")

    # 1. Load the vector store
    with open(vector_store_path, "r") as f:
        vector_store = json.load(f)

    if not vector_store:
        print("Vector store is empty.")
        return []

    # 2. Load the segmentation analysis file
    analysis_path = (
        ctx.deps.processed_data_path
        / f"{ctx.deps.active_survey.replace(' ', '_')}_segmentation_analysis.json"
    )
    if not analysis_path.exists():
        raise FileNotFoundError(f"Segmentation analysis not found at {analysis_path}")
    with open(analysis_path, "r") as f:
        analysis_data = json.load(f)
    
    analyses = analysis_data.get("analyses", {})

    # 3. Embed the query
    try:
        query_vector = np.array([get_embedding(query)]).astype("float32")
    except Exception as e:
        print(f"Error generating embedding for query: {e}")
        return []

    # 4. Prepare the FAISS index
    keys = [item["key"] for item in vector_store]
    vectors = np.array([item["vector"] for item in vector_store]).astype("float32")

    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    # 5. Perform the search
    distances, indices = index.search(query_vector, top_k)

    # 6. Return the full analysis for the top matching segments
    results = []
    for i in indices[0]:
        if i != -1:  # faiss returns -1 for no result
            top_key = keys[i]
            if top_key in analyses:
                results.append(analyses[top_key])

    print(f"Found {len(results)} relevant segments.")
    return results
