import base64
from openai import OpenAI
import torch
from tqdm import tqdm
from datasets import load_dataset, load_from_disk
from PIL import Image
import os
import tempfile
import re
import random
from collections import defaultdict
import requests
from PIL import Image
import tempfile
import shutil
import torch
import pickle
from tqdm import tqdm
from datasets import load_dataset, load_from_disk
from PIL import Image
import os
import pandas as pd
import re

# Initialize OpenAI client
client = OpenAI(api_key="") # 此处填入API KEY
ds = load_dataset() # 填入数据集名称

# 创建临时文件夹
temp_dir = tempfile.mkdtemp()

# 检查点文件路径
CHECKPOINT_FILE = "quality_assessment_checkpoint.pkl"

# Define quality levels and their corresponding scores
quality_levels = {
    'excellent': 5,
    'good': 4,
    'fair': 3,
    'poor': 2,
    'bad': 1
}


# 加载或初始化检查点
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'rb') as f:
            checkpoint = pickle.load(f)
            print(f"Loaded checkpoint. Resuming from {len(checkpoint['processed_indices'])} processed samples.")
            return checkpoint
    return None


# 保存检查点
def save_checkpoint(data):
    with open(CHECKPOINT_FILE, 'wb') as f:
        pickle.dump(data, f)


# 初始化数据结构
def init_data_structures(dataset):
    results_df = pd.DataFrame(columns=['average_acc', 'quality_level', 'quality_score'])
    processed_indices = set()
    return results_df, processed_indices


# 尝试加载检查点
checkpoint = load_checkpoint()
if checkpoint:
    results_df = checkpoint['results_df']
    processed_indices = set(checkpoint['processed_indices'])
else:
    # Load dataset
    ds = load_from_disk("D:\Downloads\smartdoc_qa_dataset")
    results_df, processed_indices = init_data_structures(ds)
    print("No checkpoint found. Starting from scratch.")


# Function to encode the image
def encode_image(image):
    # Save PIL Image to temporary file
    temp_img_path = os.path.join(temp_dir, "temp_image.jpg")
    image.save(temp_img_path)

    with open(temp_img_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")

    # Clean up the temporary file immediately
    try:
        os.remove(temp_img_path)
    except:
        pass

    return encoded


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


# 处理数据集
for idx, example in enumerate(tqdm(ds, desc="Evaluating Document Quality", ncols=100)):
    # 跳过已处理的样本
    if idx in processed_indices:
        continue

    try:
        image = example['image']
        average_acc = example['average_acc']

        # Create prompt for quality assessment
        prompt = """Assess the quality of this document image and respond with ONLY one of the following words:
        - excellent (highest quality)
        - good (above average quality)
        - fair (average quality)
        - poor (below average quality)
        - bad (lowest quality)

        Only respond with the single most appropriate word from the list above, with no additional text or explanation.
        """
        # Getting the Base64 string
        base64_image = encode_image(image)

        response = client.chat.completions.create(
            model="gpt-4o-2024-11-20",  # Updated model name
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=300,
        )

        output_text = response.choices[0].message.content
        # Clean output and extract quality level
        quality_level = extract_quality_level(output_text)
        quality_score = quality_levels.get(quality_level, None) if quality_level else None

        # Print current result
        print(f"\nSample Index: {idx}")
        print(f"Average Accuracy (dataset): {average_acc}")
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

        # 添加到已处理集合
        processed_indices.add(idx)

        # 每处理5个样本保存一次检查点
        if len(processed_indices) % 5 == 0:
            checkpoint_data = {
                'results_df': results_df,
                'processed_indices': list(processed_indices)
            }
            save_checkpoint(checkpoint_data)
            print(f"\nCheckpoint saved at index {idx}")

    except Exception as e:
        print(f"\nError processing index {idx}: {str(e)}")
        # 保存检查点以便可以从错误点恢复
        checkpoint_data = {
            'results_df': results_df,
            'processed_indices': list(processed_indices)
        }
        save_checkpoint(checkpoint_data)
        print(f"Checkpoint saved after error at index {idx}")
        # 可以选择继续处理下一个样本或退出
        continue

# Save results to CSV and Excel
results_dir = "./results"
os.makedirs(results_dir, exist_ok=True)

csv_path = os.path.join(results_dir, "quality_assessment_results.csv")
excel_path = os.path.join(results_dir, "quality_assessment_results.xlsx")

results_df.to_csv(csv_path, index=False)
results_df.to_excel(excel_path, index=False)

print(f"\nResults saved to:\n{csv_path}\n{excel_path}")

# 删除临时文件夹及其内容
shutil.rmtree(temp_dir)

# 删除检查点文件（如果存在）
if os.path.exists(CHECKPOINT_FILE):
    os.remove(CHECKPOINT_FILE)
    print("Checkpoint file removed after successful completion.")