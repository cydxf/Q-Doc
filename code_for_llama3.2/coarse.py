import requests
import torch
from PIL import Image
from transformers import MllamaForConditionalGeneration, AutoProcessor
from tqdm import tqdm
from datasets import load_dataset, load_from_disk
import os
import pandas as pd
import shutil
import re

# Load dataset
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")

# Load model
model_id = "/data/models/Llama-3.2-11B-Vision-Instruct"

model = MllamaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="cuda:1",
)
processor = AutoProcessor.from_pretrained(model_id)

# Create results directory
results_dir = "./quality_assessment_results"
os.makedirs(results_dir, exist_ok=True)

# Define quality levels and their corresponding scores
quality_levels = {
    'excellent': 5,
    'good': 4,
    'fair': 3,
    'poor': 2,
    'bad': 1
}

# Initialize DataFrame to store results
results_df = pd.DataFrame(columns=['average_acc', 'model_quality', 'model_score'])

# Function to extract model's quality assessment from the response
def extract_quality_assessment(generated_text):
    # 查找最后一个<|start_header_id|>assistant<|end_header_id|>和<|eot_id|>之间的内容
    start_marker = "<|start_header_id|>assistant<|end_header_id|>"
    end_marker = "<|eot_id|>"
    
    # 找到关键部分的位置
    start_idx = generated_text.rfind(start_marker)
    if start_idx == -1:
        return 'unknown', -1
    start_idx += len(start_marker)
    
    end_idx = generated_text.rfind(end_marker)
    if end_idx == -1 or end_idx <= start_idx:
        return 'unknown', -1
    
    # 提取关键内容
    response = generated_text[start_idx:end_idx].strip()
    
    # 去除空白和换行
    response = response.strip()
    
    # 提取最后一个单词（忽略标点和空格）
    words = re.findall(r'[a-zA-Z]+', response.lower())
    if not words:
        return 'unknown', -1
    
    last_word = words[-1]
    
    # 检查是否是有效的质量等级
    for level in quality_levels:
        if level == last_word:  # 严格匹配
            return level, quality_levels[level]
    
    return 'unknown', -1

# Evaluation loop
for example in tqdm(ds, desc="Assessing Image Quality", ncols=100):
    image = example['image']
    average_acc = example.get('average_acc', 'N/A')  # Get the ground truth quality score
    
    # Prepare the quality assessment prompt
    prompt = """Assess the quality of this document image and respond with ONLY one of the following words:
    - excellent (highest quality)
    - good (above average quality)
    - fair (average quality)
    - poor (below average quality)
    - bad (lowest quality)
    Only respond with the single most appropriate word from the list above, with no additional text or explanation.
    The image quality is:"""
    
    messages = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt}
        ]}
    ]
    
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        image,
        input_text,
        add_special_tokens=False,
        return_tensors="pt"
    ).to(model.device)

    # Generate response
    output = model.generate(**inputs, max_new_tokens=50)
    generated_text = processor.decode(output[0])
    print(generated_text)
    # Extract quality assessment
    model_quality, model_score = extract_quality_assessment(generated_text)
    
    # Print current result
    print(f"\nGround Truth (average_acc): {average_acc}")
    print(f"Model Assessment: {model_quality} (Score: {model_score})")
    
    # Add to results DataFrame
    results_df.loc[len(results_df)] = {
        'average_acc': average_acc,
        'model_quality': model_quality,
        'model_score': model_score
    }

# Save results to CSV and Excel
csv_path = os.path.join(results_dir, "quality_assessment_results.csv")
excel_path = os.path.join(results_dir, "quality_assessment_results.xlsx")

results_df.to_csv(csv_path, index=False)
results_df.to_excel(excel_path, index=False)

print(f"\nResults saved to:\n{csv_path}\n{excel_path}")