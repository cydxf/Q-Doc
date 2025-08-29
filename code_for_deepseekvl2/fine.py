import torch
from transformers import AutoModelForCausalLM
from deepseek_vl2.models import DeepseekVLV2Processor, DeepseekVLV2ForCausalLM
from tqdm import tqdm
from datasets import load_dataset, load_from_disk
from PIL import Image
import os
import tempfile
import re
import random
from collections import defaultdict
import json
import hashlib

# 单元测试函数
def run_unit_tests():
    """运行单元测试验证核心功能"""
    # 测试检查点保存和加载
    test_data = {
        'current_index': 50,
        'single_light_stats': {'3': {'total': 10, 'correct': 8}},
        'single_defocus_stats': {'Ob1': {'total': 5, 'correct': 4}},
        'multi_light_stats': {'2': {'total': 3, 'correct': 2}},
        'multi_defocus_stats': {'Ob820': {'total': 2, 'correct': 1}}
    }
    
    # 测试检查点保存/加载
    with tempfile.NamedTemporaryFile(delete=False) as tmpfile:
        checkpoint_path = tmpfile.name
    
    # 保存检查点
    with open(checkpoint_path, 'w') as f:
        json.dump(test_data, f)
    
    # 加载检查点
    with open(checkpoint_path, 'r') as f:
        loaded_data = json.load(f)
    
    # 验证数据
    assert loaded_data['current_index'] == 50
    assert loaded_data['single_light_stats']['3']['correct'] == 8
    os.unlink(checkpoint_path)
    
    # 测试准确率计算
    stats = {'3': {'total': 10, 'correct': 8}}
    accuracy = calculate_accuracy(stats)
    assert abs(accuracy - 0.8) < 0.001, "准确率计算错误"
    
    # 测试平衡准确率计算
    categories = {
        'light': {'total': 30, 'correct': 20},
        'defocus': {'total': 20, 'correct': 15}
    }
    balanced_acc = calculate_balanced_accuracy(categories)
    expected = (20/30 + 15/20) / 2
    assert abs(balanced_acc - expected) < 0.001, "平衡准确率计算错误"
    
    print("所有单元测试通过!")

# 提取模型答案
def extract_model_answer(answer_text):
    """从模型回答中提取答案，支持选项字母和关键词"""
    # 首先尝试匹配选项字母 (A, B, C)
    match = re.search(r'\b([ABC])\b', answer_text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    # 然后尝试匹配关键词
    keywords = {
        'good': 'A',
        'middle': 'B',
        'poor': 'C',
        'bad': 'C',  # 同义词处理
        'low': 'C',
        'high': 'A',
        'excellent': 'A',
        'fair': 'B',
        'average': 'B',
        'mediocre': 'B',
        'terrible': 'C',
        'awful': 'C'
    }
    
    # 查找关键词
    for keyword, option in keywords.items():
        if re.search(r'\b' + re.escape(keyword) + r'\b', answer_text, re.IGNORECASE):
            return option
    
    return None  # 无法提取有效答案

# 计算准确率
def calculate_accuracy(stats):
    """计算给定统计数据的准确率"""
    total = 0
    correct = 0
    for subtype, data in stats.items():
        total += data['total']
        correct += data['correct']
    return correct / total if total > 0 else 0.0

# 计算平衡准确率
def calculate_balanced_accuracy(categories):
    """计算平衡准确率（按类别平均）"""
    total_acc = 0.0
    valid_categories = 0
    
    for cat_name, cat_data in categories.items():
        if cat_data['total'] > 0:
            acc = cat_data['correct'] / cat_data['total']
            total_acc += acc
            valid_categories += 1
    
    return total_acc / valid_categories if valid_categories > 0 else 0.0

# 加载数据集
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")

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

# 加载模型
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

# 创建处理PIL图像的函数
def prepare_images_for_model(conversation):
    images = []
    for message in conversation:
        if "images" in message:
            if isinstance(message["images"], (list, tuple)):
                images.extend(message["images"])
            else:
                images.append(message["images"])
    return images

# 初始化统计数据结构
# 单失真统计
single_light_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
single_defocus_stats = defaultdict(lambda: {'total': 0, 'correct': 0})

# 多失真统计
multi_light_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
multi_defocus_stats = defaultdict(lambda: {'total': 0, 'correct': 0})

# 按类别统计
category_stats = {
    'single_light': {'total': 0, 'correct': 0},
    'single_defocus': {'total': 0, 'correct': 0},
    'multi_light': {'total': 0, 'correct': 0},
    'multi_defocus': {'total': 0, 'correct': 0}
}

# 定义映射关系
# 单失真亮度映射
light_mapping_single = {
    '1': 'good',
    '2': 'good',
    '3': 'poor',
    '4': 'middle',
    '5': 'middle'
}

# 单失真失焦映射
defocus_mapping_single = {
    'Ob1': 'good',
    'Ob930': 'good',
    'Ob910': 'good',
    'Ob2': 'middle',
    'Ob3': 'middle',
    'Ob830': 'middle',
    'Ob840': 'middle',
    'Ob4': 'poor',
    'Ob820': 'poor',
    'Ob940': 'poor'
}

# 多失真亮度映射
light_mapping_multi = {
    '2': 'good',
    '3': 'middle',
    '4': 'poor'
}

# 多失真失焦映射
defocus_mapping_multi = {
    None: 'good',  # 无失焦
    'Ob1': 'middle',
    'Ob820': 'middle',
    'Ob930': 'middle',
    'Ob2': 'poor',
    'Ob940': 'poor'
}

# 检查点配置
checkpoint_dir = "./checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(checkpoint_dir, "distortion_eval_checkpoint.json")

# 尝试加载检查点
start_index = 0
if os.path.exists(checkpoint_path):
    try:
        with open(checkpoint_path, 'r') as f:
            checkpoint = json.load(f)
        start_index = checkpoint['current_index']
        single_light_stats = defaultdict(lambda: {'total': 0, 'correct': 0}, checkpoint['single_light_stats'])
        single_defocus_stats = defaultdict(lambda: {'total': 0, 'correct': 0}, checkpoint['single_defocus_stats'])
        multi_light_stats = defaultdict(lambda: {'total': 0, 'correct': 0}, checkpoint['multi_light_stats'])
        multi_defocus_stats = defaultdict(lambda: {'total': 0, 'correct': 0}, checkpoint['multi_defocus_stats'])
        category_stats = checkpoint['category_stats']
        
        print(f"从检查点恢复: index={start_index}")
    except Exception as e:
        print(f"加载检查点失败: {e}")
        start_index = 0

# 运行单元测试
run_unit_tests()

# 主评估循环
total_samples = len(ds)
for idx in tqdm(range(start_index, total_samples), desc="Evaluating", ncols=100):
    example = ds[idx]
    image = example['image'].convert('RGB')
    distortion_type = example['distortion_type']  # S或M
    lighting = example['lighting']
    blur_type = example['blur_type']
    
    # 跳过运动模糊和Ob910/Ob930的样本
    if blur_type and (blur_type.startswith('Mb') or blur_type in ['Ob910', 'Ob930']):
        continue
    
    # 单失真处理
    if distortion_type == 'S':
        # 亮度失真
        if lighting in ['3', '4', '5']:
            # 生成问题
            question = "Please evaluate the degree of insufficient lighting in this document image. Choose one of the following options:"
            options = ["A: good (sufficient lighting)", "B: middle (moderate lighting)", "C: poor (insufficient lighting)"]
            options_str = "\n".join(options)
            query = f"{question}\n{options_str}\nAnswer with the letter only (A, B, or C)."
            
            # 正确答案
            correct_grade = light_mapping_single[lighting]
            correct_option = {'good': 'A', 'middle': 'B', 'poor': 'C'}[correct_grade]
            
            # 构建对话
            conversation = [
                {
                    "role": "<|User|>",
                    "content": f"<image>\n<|ref|>{query}<|/ref|>.",
                    "images": image,
                },
                {"role": "<|Assistant|>", "content": ""},
            ]
            
            # 处理图像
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
                max_new_tokens=30,
                do_sample=False,
                use_cache=True
            )

            answer = tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=True)
            
            # 提取模型答案
            model_answer = extract_model_answer(answer)
            
            # 更新统计
            is_correct = model_answer == correct_option if model_answer else False
            single_light_stats[lighting]['total'] += 1
            if is_correct:
                single_light_stats[lighting]['correct'] += 1
            category_stats['single_light']['total'] += 1
            if is_correct:
                category_stats['single_light']['correct'] += 1
            
            # 输出结果
            print(f"\n[Sample {idx}] Single Light Distortion")
            print(f"Lighting: {lighting}")
            print(f"Question: {question}")
            print(f"Options:\n{options_str}")
            print(f"Correct Answer: {correct_option} ({correct_grade})")
            print(f"Model Answer: {answer.strip()}")
            print(f"Extracted Answer: {model_answer}")
            print(f"Is Correct: {is_correct}")
        
        # 失焦失真
        elif blur_type and blur_type.startswith('Ob'):
            # 生成问题
            question = "Please evaluate the degree of defocus blur in this document image. Choose one of the following options:"
            options = ["A: good (sharp focus)", "B: middle (slight blur)", "C: poor (significant blur)"]
            options_str = "\n".join(options)
            query = f"{question}\n{options_str}\nAnswer with the letter only (A, B, or C)."
            
            # 正确答案
            correct_grade = defocus_mapping_single.get(blur_type, 'good')
            correct_option = {'good': 'A', 'middle': 'B', 'poor': 'C'}[correct_grade]
            
            # 构建对话
            conversation = [
                {
                    "role": "<|User|>",
                    "content": f"<image>\n<|ref|>{query}<|/ref|>.",
                    "images": image,
                },
                {"role": "<|Assistant|>", "content": ""},
            ]
            
            # 处理图像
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
                max_new_tokens=30,
                do_sample=False,
                use_cache=True
            )

            answer = tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=True)
            
            # 提取模型答案
            model_answer = extract_model_answer(answer)
            
            # 更新统计
            is_correct = model_answer == correct_option if model_answer else False
            single_defocus_stats[blur_type]['total'] += 1
            if is_correct:
                single_defocus_stats[blur_type]['correct'] += 1
            category_stats['single_defocus']['total'] += 1
            if is_correct:
                category_stats['single_defocus']['correct'] += 1
            
            # 输出结果
            print(f"\n[Sample {idx}] Single Defocus Distortion")
            print(f"Blur Type: {blur_type}")
            print(f"Question: {question}")
            print(f"Options:\n{options_str}")
            print(f"Correct Answer: {correct_option} ({correct_grade})")
            print(f"Model Answer: {answer.strip()}")
            print(f"Extracted Answer: {model_answer}")
            print(f"Is Correct: {is_correct}")
    
    # 多失真处理
    elif distortion_type == 'M' and not (blur_type and blur_type.startswith('Mb')):
        # 亮度失真
        if lighting in ['2', '3', '4']:
            # 生成问题
            question = "Please evaluate the degree of insufficient lighting in this document image. Choose one of the following options:"
            options = ["A: good (sufficient lighting)", "B: middle (moderate lighting)", "C: poor (insufficient lighting)"]
            options_str = "\n".join(options)
            query = f"{question}\n{options_str}\nAnswer with the letter only (A, B, or C)."
            
            # 正确答案
            correct_grade = light_mapping_multi[lighting]
            correct_option = {'good': 'A', 'middle': 'B', 'poor': 'C'}[correct_grade]
            
            # 构建对话
            conversation = [
                {
                    "role": "<|User|>",
                    "content": f"<image>\n<|ref|>{query}<|/ref|>.",
                    "images": image,
                },
                {"role": "<|Assistant|>", "content": ""},
            ]
            
            # 处理图像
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
                max_new_tokens=30,
                do_sample=False,
                use_cache=True
            )

            answer = tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=True)
            
            # 提取模型答案
            model_answer = extract_model_answer(answer)
            
            # 更新统计
            is_correct = model_answer == correct_option if model_answer else False
            multi_light_stats[lighting]['total'] += 1
            if is_correct:
                multi_light_stats[lighting]['correct'] += 1
            category_stats['multi_light']['total'] += 1
            if is_correct:
                category_stats['multi_light']['correct'] += 1
            
            # 输出结果
            print(f"\n[Sample {idx}] Multi Light Distortion")
            print(f"Lighting: {lighting}")
            print(f"Question: {question}")
            print(f"Options:\n{options_str}")
            print(f"Correct Answer: {correct_option} ({correct_grade})")
            print(f"Model Answer: {answer.strip()}")
            print(f"Extracted Answer: {model_answer}")
            print(f"Is Correct: {is_correct}")
        
        # 失焦失真
        # 处理无失焦情况 (blur_type为空)
        if blur_type is None or blur_type.startswith('Ob'):
            # 生成问题
            question = "Please evaluate the degree of defocus blur in this document image. Choose one of the following options:"
            options = ["A: good (sharp focus)", "B: middle (slight blur)", "C: poor (significant blur)"]
            options_str = "\n".join(options)
            query = f"{question}\n{options_str}\nAnswer with the letter only (A, B, or C)."
            
            # 正确答案
            correct_grade = defocus_mapping_multi.get(blur_type, 'good')
            correct_option = {'good': 'A', 'middle': 'B', 'poor': 'C'}[correct_grade]
            
            # 构建对话
            conversation = [
                {
                    "role": "<|User|>",
                    "content": f"<image>\n<|ref|>{query}<|/ref|>.",
                    "images": image,
                },
                {"role": "<|Assistant|>", "content": ""},
            ]
            
            # 处理图像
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
                max_new_tokens=30,
                do_sample=False,
                use_cache=True
            )

            answer = tokenizer.decode(outputs[0].cpu().tolist(), skip_special_tokens=True)
            
            # 提取模型答案
            model_answer = extract_model_answer(answer)
            
            # 更新统计
            is_correct = model_answer == correct_option if model_answer else False
            key = blur_type if blur_type else "None"
            multi_defocus_stats[key]['total'] += 1
            if is_correct:
                multi_defocus_stats[key]['correct'] += 1
            category_stats['multi_defocus']['total'] += 1
            if is_correct:
                category_stats['multi_defocus']['correct'] += 1
            
            # 输出结果
            print(f"\n[Sample {idx}] Multi Defocus Distortion")
            print(f"Blur Type: {blur_type if blur_type else 'None'}")
            print(f"Question: {question}")
            print(f"Options:\n{options_str}")
            print(f"Correct Answer: {correct_option} ({correct_grade})")
            print(f"Model Answer: {answer.strip()}")
            print(f"Extracted Answer: {model_answer}")
            print(f"Is Correct: {is_correct}")
    
    # 保存检查点 (每10个样本保存一次)
    if idx % 10 == 0 or idx == total_samples - 1:
        checkpoint = {
            'current_index': idx + 1,
            'single_light_stats': dict(single_light_stats),
            'single_defocus_stats': dict(single_defocus_stats),
            'multi_light_stats': dict(multi_light_stats),
            'multi_defocus_stats': dict(multi_defocus_stats),
            'category_stats': category_stats
        }
        
        with open(checkpoint_path, 'w') as f:
            json.dump(checkpoint, f)
        
        print(f"检查点保存于 index={idx+1}")

# 最终结果统计和保存
def print_and_save_stats(stats, title, file):
    print(f"\n{title}")
    file.write(f"\n{title}\n")
    
    for subtype, data in stats.items():
        if data['total'] > 0:
            acc = data['correct'] / data['total']
            print(f"{subtype}: {acc:.4f} ({data['correct']}/{data['total']})")
            file.write(f"{subtype}: {acc:.4f} ({data['correct']}/{data['total']})\n")
    
    if stats:
        overall_acc = calculate_accuracy(stats)
        print(f"Overall Accuracy: {overall_acc:.4f}")
        file.write(f"Overall Accuracy: {overall_acc:.4f}\n")
    else:
        print("No data available")
        file.write("No data available\n")

# 保存结果
results_dir = "./results"
os.makedirs(results_dir, exist_ok=True)

with open(os.path.join(results_dir, "distortion_evaluation_results.txt"), "w") as f:
    # 单失真结果
    print_and_save_stats(dict(single_light_stats), "Single Light Distortion Results:", f)
    print_and_save_stats(dict(single_defocus_stats), "Single Defocus Distortion Results:", f)
    
    # 多失真结果
    print_and_save_stats(dict(multi_light_stats), "Multi Light Distortion Results:", f)
    print_and_save_stats(dict(multi_defocus_stats), "Multi Defocus Distortion Results:", f)
    
    # 类别统计
    print("\nCategory Statistics:")
    f.write("\nCategory Statistics:\n")
    
    for cat_name, cat_data in category_stats.items():
        if cat_data['total'] > 0:
            acc = cat_data['correct'] / cat_data['total']
            print(f"{cat_name}: {acc:.4f} ({cat_data['correct']}/{cat_data['total']})")
            f.write(f"{cat_name}: {acc:.4f} ({cat_data['correct']}/{cat_data['total']})\n")
    
    # 计算平衡准确率
    balanced_acc = calculate_balanced_accuracy(category_stats)
    print(f"\nBalanced Accuracy: {balanced_acc:.4f}")
    f.write(f"\nBalanced Accuracy: {balanced_acc:.4f}\n")
    
    # 计算总准确率
    total_correct = sum(cat['correct'] for cat in category_stats.values())
    total_questions = sum(cat['total'] for cat in category_stats.values())
    if total_questions > 0:
        overall_acc = total_correct / total_questions
        print(f"Total Accuracy: {overall_acc:.4f}")
        f.write(f"Total Accuracy: {overall_acc:.4f}\n")

print("评估完成! 结果已保存。")