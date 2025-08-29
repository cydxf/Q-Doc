import torch
from PIL import Image
from modelscope import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from datasets import load_dataset,load_from_disk
import os
import pandas as pd
import re

device = "cuda:3"

# Load dataset
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")


model = AutoModelForCausalLM.from_pretrained(
    "/data/models/glm-4v-9b",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).to(device).eval()

tokenizer = AutoTokenizer.from_pretrained("/data/models/glm-4v-9b", trust_remote_code=True)

# Quality level mapping
quality_levels = {
    'excellent': 5,
    'good': 4,
    'fair': 3,
    'poor': 2,
    'bad': 1
}

# Prepare to store results
results = []

# Start evaluation
for example in tqdm(ds, desc="Evaluating", ncols=100):
    image = example['image'].convert('RGB')
    average_acc = example['average_acc']
    
    query = """Assess the quality of this document image and respond with ONLY one of the following words:
    - excellent (highest quality)
    - good (above average quality)
    - fair (average quality)
    - poor (below average quality)
    - bad (lowest quality)
    
    Only respond with the single most appropriate word from the list above, with no additional text or explanation."""

    inputs = tokenizer.apply_chat_template([{"role": "user", "image": image, "content": query}],
                                        add_generation_prompt=True, tokenize=True, return_tensors="pt",
                                        return_dict=True)
    inputs = inputs.to(device)

    gen_kwargs = {"max_length": 2500, "do_sample": True, "top_k": 1}
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        generated_text = tokenizer.decode(outputs[0])
        generated_text = generated_text.replace("<|endoftext|>","").strip()
    
    # Extract the last word before <|endoftext|>
    last_word = re.split(r'[^a-zA-Z]', generated_text.lower())[-1]
    
    # Map to quality score
    quality_score = quality_levels.get(last_word, None)
    
    # Store results
    results.append({
        'average_acc': average_acc,
        'model_quality': last_word,
        'quality_score': quality_score
    })
    
    # Print current result
    print(f"Average Accuracy: {average_acc}")
    print(f"Model Quality Assessment: {last_word}")
    print(f"Quality Score: {quality_score}\n")

# Convert results to DataFrame
df = pd.DataFrame(results)

# Save to CSV and Excel
results_dir = "./results"
os.makedirs(results_dir, exist_ok=True)

csv_path = os.path.join(results_dir, "quality_assessment.csv")
excel_path = os.path.join(results_dir, "quality_assessment.xlsx")

df.to_csv(csv_path, index=False)
df.to_excel(excel_path, index=False)

print(f"Results saved to {csv_path} and {excel_path}")