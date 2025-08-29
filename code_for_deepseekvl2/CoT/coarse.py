import torch
from transformers import AutoModelForCausalLM
from PIL import Image
from deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
from tqdm import tqdm
from datasets import load_dataset, load_from_disk
import os
import pandas as pd
import re
from itertools import islice
# Load dataset
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")

# Create results directory
results_dir = "./quality_assessment_results"
os.makedirs(results_dir, exist_ok=True)

# Define quality levels
quality_levels = {
    'excellent': 5,
    'good': 4,
    'fair': 3,
    'poor': 2,
    'bad': 1
}

# Initialize DataFrame
results_df = pd.DataFrame(columns=['average_acc', 'model_quality', 'model_score'])

def extract_quality_assessment(generated_text):
    # 首先尝试从assistant回复中提取内容
    start_marker = "<|start_header_id|>assistant<|end_header_id|>"
    end_marker = "<|eot_id|>"
    
    start_idx = generated_text.rfind(start_marker)
    if start_idx == -1:
        # 如果没有找到标记，尝试直接提取最后一个单词
        response = generated_text
    else:
        start_idx += len(start_marker)
        end_idx = generated_text.rfind(end_marker)
        if end_idx == -1 or end_idx <= start_idx:
            response = generated_text[start_idx:]
        else:
            response = generated_text[start_idx:end_idx]
    
    # 清理文本，提取最后一个有效单词
    response = response.strip()
    
    # 使用正则表达式找到所有连续的字母单词（忽略标点、空格等）
    words = re.findall(r'\b[a-zA-Z]+\b', response.lower())
    if not words:
        return 'unknown', -1
    
    # 取最后一个单词
    last_word = words[-1]
    
    # 检查是否是有效的质量等级
    for level in quality_levels:
        if level == last_word:
            return level, quality_levels[level]
    
    return 'unknown', -1

def split_model(model_name):
    device_map = {}
    model_splits = {
        'deepseek-ai/deepseek-vl2-small': [13, 14],
        '/data/models/deepseek-vl2': [10, 10, 10],
    }
    num_layers_per_gpu = model_splits[model_name]
    num_layers = sum(num_layers_per_gpu)
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f'language.model.layers.{layer_cnt}'] = i
            layer_cnt += 1
    device_map['vision'] = 0
    device_map['projector'] = 0
    device_map['image_newline'] = 0
    device_map['view_seperator'] = 0
    device_map['language.model.embed_tokens'] = 0
    device_map['language.model.norm'] = 0
    device_map['language.lm_head'] = 0
    device_map[f'language.model.layers.{num_layers - 1}'] = 0
    return device_map

# Load model
model_path = '/data/models/deepseek-vl2'
vl_chat_processor = DeepseekVLV2Processor.from_pretrained(model_path)
tokenizer = vl_chat_processor.tokenizer

device_map = split_model(model_path)
vl_gpt = AutoModelForCausalLM.from_pretrained(
    model_path, 
    trust_remote_code=True,
    torch_dtype=torch.bfloat16, 
    device_map=device_map
).eval()

def prepare_images_for_model(conversation):
    images = []
    for message in conversation:
        if "images" in message:
            if isinstance(message["images"], (list, tuple)):
                images.extend(message["images"])
            else:
                images.append(message["images"])
    return images

# Evaluation loop
for example in tqdm(ds, desc="Assessing Image Quality", ncols=100):
    image = example['image']
    average_acc = example.get('average_acc', 'N/A')

    conversation = [
        {
            "role": "<|User|>",
            "content": """<image>\n<|ref|>Assess the quality of this document image and respond with ONLY one of the following words:
    - excellent
    - good
    - fair
    - poor
    - bad
    Analyze the impact it may have on OCR recognition, thinking about the following questions: Is the image clear (is the edge of the text sharp)? Is the light uniform? Do shadows or reflections obscure the text? Based on the above analysis, the final image quality evaluation results are given. Only respond with the single most appropriate word from the list above, with no additional text or explanation.
    The image quality is:<|/ref|>.""",
            "images": image,
        },
        {"role": "<|Assistant|>", "content": ""},
    ]

    try:
        # Prepare images
        pil_images = prepare_images_for_model(conversation)
        
        prepare_inputs = vl_chat_processor(
            conversations=conversation,
            images=pil_images,
            force_batchify=True,
            system_prompt=""
        ).to(vl_gpt.device)

        inputs_embeds = vl_gpt.prepare_inputs_embeds(**prepare_inputs)

        outputs = vl_gpt.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare_inputs.attention_mask,
            pad_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=512,
            do_sample=False,
            use_cache=True
        )

        answer = tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=False)
        answer = answer.replace("<｜end▁of▁sentence｜>","")
        # 提取质量评估结果
        model_quality, model_score = extract_quality_assessment(answer)
        
        print(f"\nModel Output: {answer}")
        print(f"Ground Truth (average_acc): {average_acc}")
        print(f"Model Assessment: {model_quality} (Score: {model_score})")
        
        results_df.loc[len(results_df)] = {
            'average_acc': average_acc,
            'model_quality': model_quality,
            'model_score': model_score
        }
    except Exception as e:
        print(f"Error processing example: {e}")
        continue

# Save results
csv_path = os.path.join(results_dir, "quality_assessment_results.csv")
excel_path = os.path.join(results_dir, "quality_assessment_results.xlsx")

results_df.to_csv(csv_path, index=False)
results_df.to_excel(excel_path, index=False)

print(f"\nResults saved to:\n{csv_path}\n{excel_path}")