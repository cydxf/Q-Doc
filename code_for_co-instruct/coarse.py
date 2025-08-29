import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from datasets import load_dataset,load_from_disk
from PIL import Image
import os
import pandas as pd
import re

# Load dataset
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")

# Load model
model = AutoModelForCausalLM.from_pretrained("q-future/co-instruct", 
                                             trust_remote_code=True, 
                                             torch_dtype=torch.float16,
                                             attn_implementation="eager", 
                                             device_map={"":"cuda:2"})
tokenizer = AutoTokenizer.from_pretrained("q-future/co-instruct")

# Define quality levels and their corresponding scores
quality_levels = {
    'excellent': 5,
    'good': 4,
    'fair': 3,
    'poor': 2,
    'bad': 1
}

# Initialize DataFrame to store results
results_df = pd.DataFrame(columns=['average_acc', 'quality_level', 'quality_score'])

# Function to clean model output and extract quality level
def extract_quality_level(output_text):
    # Remove the repeated prompt part (everything before "ASSISTANT:")
    cleaned_text = re.sub(r'^.*ASSISTANT:', '', output_text, flags=re.DOTALL).strip()
    
    # Extract the first word that matches our quality levels
    cleaned_text = cleaned_text.lower()
    for level in quality_levels:
        if re.search(r'\b' + re.escape(level) + r'\b', cleaned_text):
            return level
    
    # If no exact match, try to find partial matches
    for level in quality_levels:
        if level in cleaned_text:
            return level
    
    return None  # Return None if no match found

# Start evaluation
for example in tqdm(ds, desc="Evaluating", ncols=100):
    image = example['image']
    average_acc = example['average_acc']
    
    # Create prompt for quality assessment
    prompt = """USER: The image: <|image|> 
    Assess the quality of this document image and respond with ONLY one of the following words:
    - excellent (highest quality)
    - good (above average quality)
    - fair (average quality)
    - poor (below average quality)
    - bad (lowest quality)
    
    Only respond with the single most appropriate word from the list above, with no additional text or explanation.
    ASSISTANT:"""
    
    # Generate response
    result = model.chat(prompt, [image], max_new_tokens=1024)
    result = result.cpu()  # Move to CPU if on GPU
    valid_result = [token for token in result[0] if token >= 0]  # Filter invalid token IDs
    output_text = tokenizer.decode(valid_result, skip_special_tokens=True)
    
    # Clean output and extract quality level
    quality_level = extract_quality_level(output_text)
    quality_score = quality_levels.get(quality_level, None) if quality_level else None
    
    # Print current result
    print(f"\nAverage Accuracy (dataset): {average_acc}")
    print(f"Raw Model Output: {output_text.strip()}")
    print(f"Extracted Quality Level: {quality_level}")
    print(f"Quality Score: {quality_score}")
    
    # Add to results DataFrame
    results_df = pd.concat([
        results_df,
        pd.DataFrame([{
            'average_acc': average_acc,
            'quality_level': quality_level,
            'quality_score': quality_score
        }])
    ], ignore_index=True)

# Save results to CSV and Excel
results_dir = "./results"
results_dir = "./results"
os.makedirs(results_dir, exist_ok=True)

csv_path = os.path.join(results_dir, "quality_assessment_results1.csv")
excel_path = os.path.join(results_dir, "quality_assessment_results1.xlsx")

results_df.to_csv(csv_path, index=False)
results_df.to_excel(excel_path, index=False)

print(f"\nResults saved to:\n{csv_path}\n{excel_path}")