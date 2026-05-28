import pandas as pd
from pathlib import Path

def clean_gender_data(csv_path: Path) -> None:
    """Clean and group gender values in the Mental Health Tech survey data."""
    
    # Define gender mapping
    gender_mapping = {
        # Male variants
        'Male': 'Male',
        'male': 'Male',
        'M': 'Male',
        'm': 'Male',
        'Make': 'Male',
        'Male ': 'Male',
        'Cis Male': 'Male',
        'Man': 'Male',
        'cis male': 'Male',
        'Mail': 'Male',
        'Malr': 'Male',
        'Cis Man': 'Male',
        'Guy (-ish) ^_^': 'Male',
        'Male-ish': 'Male',
        'maile': 'Male',
        'Mal': 'Male',
        'Male (CIS)': 'Male',
        'ostensibly male, unsure what that really means': 'Male',
        'msle': 'Male',
        
        # Female variants
        'Female': 'Female',
        'female': 'Female',
        'F': 'Female',
        'f': 'Female',
        'Woman': 'Female',
        'Female (trans)': 'Female',
        'Female ': 'Female',
        'Trans woman': 'Female',
        'Female (cis)': 'Female',
        'cis-female/femme': 'Female',
        'femail': 'Female',
        'Cis Female': 'Female',
        'Femake': 'Female',
        'woman': 'Female',
        'Trans-female': 'Female',
        
        # Non-binary/other
        'queer': 'Non-binary/Other',
        'non-binary': 'Non-binary/Other',
        'queer/she/they': 'Non-binary/Other',
        'Neuter': 'Non-binary/Other',
        'male leaning androgynous': 'Non-binary/Other',
        'A little about you': 'Non-binary/Other',
        'p': 'Non-binary/Other',
        'Enby': 'Non-binary/Other',
        'Agender': 'Non-binary/Other',
        'Androgyne': 'Non-binary/Other',
        'Genderqueer': 'Non-binary/Other',
        'fluid': 'Non-binary/Other',
        'Nah': 'Non-binary/Other',
        'All': 'Non-binary/Other'
    }
    
    # Load and clean data
    df = pd.read_csv(csv_path)
    df['Gender'] = df['Gender'].map(gender_mapping).fillna('Non-binary/Other')
    
    # Save cleaned data
    cleaned_path = csv_path.parent / f"cleaned_{csv_path.name}"
    df.to_csv(cleaned_path, index=False)
    print(f"Cleaned data saved to {cleaned_path}")

if __name__ == "__main__":
    data_path = Path("data/Mental_Health_Tech.csv")
    clean_gender_data(data_path)
