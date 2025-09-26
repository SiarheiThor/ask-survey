import json
from pathlib import Path
from openai import OpenAI
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()


client = OpenAI()

def get_embedding(text: str, model="text-embedding-3-small") -> List[float]:
    """Get embedding vector for a text string using an OpenAI model."""
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

def generate_vector_store(analysis_path: Path, output_path: Path):
    """
    Generates a vector store from a segmentation analysis file.

    Args:
        analysis_path: Path to the segmentation analysis JSON file.
        output_path: Path to save the vector store JSON file.
    """
    print(f"Loading segmentation analysis from {analysis_path}...")
    with open(analysis_path, 'r') as f:
        analysis_data = json.load(f)

    vector_store = []
    analyses = analysis_data.get("analyses", {})
    
    print(f"Found {len(analyses)} analyses to process.")

    for key, value in analyses.items():
        summary_key_text = value.get("summary_key")
        if not summary_key_text:
            print(f"Skipping analysis '{key}' due to missing 'summary_key'.")
            continue

        print(f"Generating embedding for: {key}")
        try:
            vector = get_embedding(summary_key_text)
            vector_store.append({
                "key": key,
                "summary_key": summary_key_text,
                "vector": vector
            })
        except Exception as e:
            print(f"Error generating embedding for '{key}': {e}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(vector_store, f, indent=4)

    print(f"Vector store with {len(vector_store)} entries saved to {output_path}")

if __name__ == '__main__':
    project_root = Path(__file__).parent.parent.parent
    processed_data_path = project_root / "data" / "processed"
    
    # Input file from the user's example
    analysis_file = processed_data_path / "Mental_Health_Tech_segmentation_analysis.json"
    
    # Output file
    vector_store_file = processed_data_path / "Mental_Health_Tech_vector_store.json"

    if not analysis_file.exists():
        print(f"Error: Analysis file not found at {analysis_file}")
    else:
        generate_vector_store(analysis_file, vector_store_file)
