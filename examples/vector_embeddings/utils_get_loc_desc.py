import json
import asyncio
import os
from typing import Dict, Any, List
from agents.agent_get_location_info import LocationInfoAgent

async def process_location(agent: LocationInfoAgent, location_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Process a single location using the LocationInfoAgent.
    
    Args:
        agent: The LocationInfoAgent instance
        location_data: Dictionary containing location information
        
    Returns:
        Dictionary with location descriptions and metadata
    """
    try:
        location_info = {
            'name': location_data['name'],
            'vicinity': location_data['vicinity']
        }
        
        # Process the location using the agent
        result = await agent.process_location(location_info)
        
        # Add the place_id to the result for identification
        result['place_id'] = location_data['ggl_place_id']
        
        return result
    
    except Exception as e:
        print(f"Error processing location {location_data.get('name', 'unknown')}: {str(e)}")
        return {
            'place_id': location_data.get('ggl_place_id', 'unknown'),
            'concise_description': f"Error: {str(e)}",
            'detailed_description': "",
            'sources': [],
            'token_usage': {
                'prompt_tokens': 0,
                'completion_tokens': 0,
            },
            'success': False
        }

async def process_all_locations(input_file: str, output_file: str, model: str = "openai:gpt-4o-mini", max_results: int = 6) -> None:
    """
    Process all locations from the input file and save results to the output file.
    
    Args:
        input_file: Path to the input JSON file with location data
        output_file: Path to save the output JSON file with descriptions
        model: Model to use for the LocationInfoAgent
        max_results: Maximum number of search results to use
    """
    # Initialize the agent
    agent = LocationInfoAgent(model=model, max_results=max_results)
    
    # Load locations from the input file
    with open(input_file, 'r', encoding='utf-8') as f:
        locations = json.load(f)
    
    print(f"Loaded {len(locations)} locations from {input_file}")
    
    # Process each location
    results = []
    for i, location in enumerate(locations):
        print(f"Processing location {i+1}/{len(locations)}: {location['name']}")
        result = await process_location(agent, location)
        results.append(result)
        
        # Save intermediate results after each location
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"Saved intermediate results to {output_file}")
    
    print(f"All locations processed. Final results saved to {output_file}")

async def main():
    """
    Main function to run the location processing.
    """
    input_file = "../json_storage/locations_zurich_parsed.json"
    output_file = "../json_storage/locations_zurich_descriptions.json"
    
    # Check if output file exists and has content
    try:
        with open(output_file, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
            
        if existing_data:
            print(f"Found existing data in {output_file} with {len(existing_data)} locations")
            choice = input("Do you want to continue processing from where you left off? (y/n): ")
            
            if choice.lower() == 'y':
                # Load input data
                with open(input_file, 'r', encoding='utf-8') as f:
                    all_locations = json.load(f)
                
                # Find which locations have already been processed
                processed_ids = {item['place_id'] for item in existing_data}
                
                # Filter out locations that need to be processed
                locations_to_process = [loc for loc in all_locations if loc['ggl_place_id'] not in processed_ids]
                
                if not locations_to_process:
                    print("All locations have already been processed.")
                    return
                
                print(f"Will process {len(locations_to_process)} remaining locations")
                
                # Initialize the agent
                agent = LocationInfoAgent()
                
                # Process remaining locations
                for i, location in enumerate(locations_to_process):
                    print(f"Processing location {i+1}/{len(locations_to_process)}: {location['name']}")
                    result = await process_location(agent, location)
                    existing_data.append(result)
                    
                    # Save intermediate results
                    with open(output_file, 'w', encoding='utf-8') as f:
                        json.dump(existing_data, f, indent=2, ensure_ascii=False)
                    
                    print(f"Saved intermediate results to {output_file}")
                
                print(f"All locations processed. Final results saved to {output_file}")
                return
    except (FileNotFoundError, json.JSONDecodeError):
        # File doesn't exist or is empty/invalid JSON
        pass
    
    # Process all locations from scratch
    await process_all_locations(input_file, output_file)

if __name__ == "__main__":
    asyncio.run(main())
