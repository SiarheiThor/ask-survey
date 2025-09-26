from openai import OpenAI
import json
import os
from typing import Dict, List, Any

client = OpenAI()

def get_embedding(text: str) -> List[float]:
    """
    Get embedding vector for a text string using OpenAI's text-embedding-3-small model.
    
    Args:
        text: The text to generate an embedding for
        
    Returns:
        List of floats representing the embedding vector
    """
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    
    return response.data[0].embedding

def process_location_embeddings(input_file: str, output_file: str) -> None:
    """
    Process all locations from the input file, generate embeddings for their descriptions,
    and save the embeddings to the output file.
    
    Args:
        input_file: Path to the input JSON file with location descriptions
        output_file: Path to save the output JSON file with embeddings
    """
    # Load existing embeddings if the output file exists
    existing_embeddings = {}
    try:
        if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
            with open(output_file, 'r', encoding='utf-8') as f:
                existing_embeddings = json.load(f)
            print(f"Loaded {len(existing_embeddings)} existing embeddings from {output_file}")
    except (json.JSONDecodeError, FileNotFoundError):
        print(f"No valid existing embeddings found in {output_file}, starting fresh")
    
    # Load locations from the input file
    try:
        locations = []
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:  # Skip empty lines
                    locations.append(json.loads(line))
        print(f"Loaded {len(locations)} locations from {input_file}")
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"Error loading locations from {input_file}: {str(e)}")
        return
    
    # Process each location
    for i, location in enumerate(locations):
        place_id = location.get('place_id')
        
        # Skip if this location already has an embedding
        if place_id in existing_embeddings:
            print(f"Skipping location {i+1}/{len(locations)}: {location.get('name', 'unknown')} (already processed)")
            continue
        
        description = location.get('detailed_description', '')
        if not description:
            print(f"Skipping location {i+1}/{len(locations)}: {location.get('name', 'unknown')} (no description)")
            continue
        
        print(f"Processing location {i+1}/{len(locations)}: {location.get('name', 'unknown')}")
        
        try:
            # Get embedding for the description
            embedding = get_embedding(description)
            
            # Add to embeddings dictionary
            existing_embeddings[place_id] = embedding
            
            # Save intermediate results after each location
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(existing_embeddings, f, ensure_ascii=False)
            
            print(f"Saved embedding for {place_id} to {output_file}")
            
        except Exception as e:
            print(f"Error processing location {location.get('name', 'unknown')}: {str(e)}")
    
    print(f"All locations processed. Final embeddings saved to {output_file}")

if __name__ == "__main__":
    import pandas as pd
    data = pd.read_csv("/Users/thor/Documents/github/walking_tours_gen/json_storage/eda_output/zurich_api_data.csv")
    data = data[['identifier', 'description_text']]
    # rename column to place_id
    data = data.rename(columns={'identifier': 'place_id', 'description_text': 'detailed_description'})
    data.to_json("../json_storage/locations_zurich_api_descriptions.json", orient="records", lines=True)

    input_file = "../json_storage/locations_zurich_api_descriptions.json"
    output_file = "../json_storage/descr_vectors_zurich_api.json"
    
    process_location_embeddings(input_file, output_file)