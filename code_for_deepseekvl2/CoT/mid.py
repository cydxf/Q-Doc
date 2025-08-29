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
from itertools import islice

# Load dataset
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

# 修改1: 创建处理PIL图像的函数
def prepare_images_for_model(conversation):
    images = []
    for message in conversation:
        if "images" in message:
            if isinstance(message["images"], (list, tuple)):
                images.extend(message["images"])
            else:
                images.append(message["images"])
    return images

# 修改3：初始化新的统计数据结构
# 单失真统计
single_distortion_stats = {
    'light': {'total': 0, 'correct': 0, 'subtypes': defaultdict(lambda: {'total': 0, 'correct': 0})},
    'motion_blur': {'total': 0, 'correct': 0, 'subtypes': defaultdict(lambda: {'total': 0, 'correct': 0})},
    'defocus': {'total': 0, 'correct': 0, 'subtypes': defaultdict(lambda: {'total': 0, 'correct': 0})},
    'none': {'total': 0, 'correct': 0}
}

# 多失真统计
multi_distortion_stats = {
    'light': {'total': 0, 'correct': 0, 'subtypes': defaultdict(lambda: {'total': 0, 'correct': 0})},
    'motion_blur': {'total': 0, 'correct': 0, 'subtypes': defaultdict(lambda: {'total': 0, 'correct': 0})},
    'defocus': {'total': 0, 'correct': 0, 'subtypes': defaultdict(lambda: {'total': 0, 'correct': 0})},
    'none': {'total': 0, 'correct': 0}
}

total_single_correct = 0
total_single_questions = 0
total_multi_correct = 0
total_multi_questions = 0

# 修改4：定义失真类型映射
def get_distortion_types(row):
    distortions = set()
    subtypes = set()
    
    # 检查亮度失真
    if row['lighting'] in ['3', '4', '5']:
        distortions.add('light')
        subtypes.add(f"light_{row['lighting']}")
    
    # 检查运动模糊
    if row['blur_type'] and row['blur_type'].startswith('Mb'):
        distortions.add('motion_blur')
        subtypes.add(f"motion_blur_{row['blur_type']}")
    
    # 检查失焦
    if row['blur_type'] and row['blur_type'].startswith('Ob'):
        distortions.add('defocus')
        subtypes.add(f"defocus_{row['blur_type']}")
    
    # 无失真情况
    if not distortions:
        distortions.add('none')
    
    return distortions, subtypes

# 修改5：生成问题和选项
def generate_question_and_options(distortion_type, distortions, subtypes):
    options = ['A', 'B', 'C', 'D']
    distortion_list = ['light', 'motion_blur', 'defocus']
    random.shuffle(distortion_list)
    
    # 构建选项映射
    option_map = {
        distortion_list[0]: 'A',
        distortion_list[1]: 'B',
        distortion_list[2]: 'C',
        'none': 'D'
    }
    
    # 单失真问题
    if distortion_type == 'S':
        question = "请判断这张文档图片的失真类型，并逐步分析它可能对OCR识别的影响，思考以下问题：图像是否清晰（文字边缘是否锐利）？光照是否均匀？阴影或反光是否会掩盖文字？基于以上分析，给出最终的失真类型判断结果。:"
        options_text = [
            f"{option_map[distortion_list[0]]}: {distortion_list[0]}",
            f"{option_map[distortion_list[1]]}: {distortion_list[1]}",
            f"{option_map[distortion_list[2]]}: {distortion_list[2]}",
            f"{option_map['none']}: 无失真"
        ]
        
        # 确定正确答案
        if 'none' in distortions:
            correct_answer = option_map['none']
        else:
            correct_answer = option_map[list(distortions)[0]]
        
        return question, options_text, correct_answer, False
    
    # 多失真问题
    else:
        question = "请判断这张文档图片的失真类型(可能有多选)，并逐步分析它可能对OCR识别的影响，思考以下问题：图像是否清晰（文字边缘是否锐利）？光照是否均匀？阴影或反光是否会掩盖文字？基于以上分析，给出最终的失真类型判断结果。:"
        options_text = [
            f"{option_map[distortion_list[0]]}: {distortion_list[0]}",
            f"{option_map[distortion_list[1]]}: {distortion_list[1]}",
            f"{option_map[distortion_list[2]]}: {distortion_list[2]}",
            f"{option_map['none']}: 无失真"
        ]
        
        # 确定正确答案
        if 'none' in distortions:
            correct_answer = option_map['none']
        else:
            correct_answer = ','.join(sorted([option_map[d] for d in distortions]))
        
        return question, options_text, correct_answer, True

# 修改2: 主评估循环
for example in tqdm(ds, desc="Evaluating", ncols=100):
    image = example['image'].convert('RGB')
    distortion_type = example['distortion_type']  # S或M
    
    # 获取失真信息
    distortions, subtypes = get_distortion_types(example)
    
    # 生成问题和选项
    question, options_text, correct_answer, is_multi_choice = generate_question_and_options(
        distortion_type, distortions, subtypes)
    
    # 构建查询
    options_str = '\n'.join(options_text)
    query = f"{question}\n{options_str}\n请直接回答选项字母(多选题用逗号分隔，如'A,C')。"

 
    conversation = [
        {
            "role": "<|User|>",
            "content": f"<image>\n<|ref|>{query}<|/ref|>.",
            "images": image,
        },
        {"role": "<|Assistant|>", "content": ""},
    ]

    # 修改3: 直接使用PIL图像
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
    
    # 修改4: 改进答案提取逻辑
    # 尝试从assistant回复中提取内容
    start_marker = "<|start_header_id|>assistant<|end_header_id|>"
    end_marker = "<|eot_id|>"
    
    start_idx = answer.rfind(start_marker)
    if start_idx == -1:
        generated_text = answer
    else:
        start_idx += len(start_marker)
        end_idx = answer.rfind(end_marker)
        if end_idx == -1 or end_idx <= start_idx:
            generated_text = answer[start_idx:]
        else:
            generated_text = answer[start_idx:end_idx]
    
    generated_text = generated_text.strip().replace("<｜end▁of▁sentence｜>","")
        
    # 处理多选题答案
    if is_multi_choice:
        # 标准化模型输出
        model_answer = ','.join(sorted([x.strip() for x in generated_text.split(',')]))
        correct_answer_std = correct_answer if correct_answer == 'D' else ','.join(sorted(correct_answer.split(',')))
        is_correct = model_answer == correct_answer_std
    else:
        model_answer = generated_text[0] if generated_text else ''
        is_correct = model_answer == correct_answer
    
    # 更新统计信息
    if distortion_type == 'S':
        total_single_questions += 1
        if is_correct:
            total_single_correct += 1
        
        # 更新单失真统计
        if 'none' in distortions:
            single_distortion_stats['none']['total'] += 1
            if is_correct:
                single_distortion_stats['none']['correct'] += 1
        else:
            for dist in distortions:
                single_distortion_stats[dist]['total'] += 1
                if is_correct:
                    single_distortion_stats[dist]['correct'] += 1
                
                # 更新子类型统计
                for subtype in subtypes:
                    main_type, sub = subtype.split('_', 1)
                    if main_type == dist:
                        single_distortion_stats[dist]['subtypes'][sub]['total'] += 1
                        if is_correct:
                            single_distortion_stats[dist]['subtypes'][sub]['correct'] += 1
    else:
        total_multi_questions += 1
        if is_correct:
            total_multi_correct += 1
        
        # 更新多失真统计
        if 'none' in distortions:
            multi_distortion_stats['none']['total'] += 1
            if is_correct:
                multi_distortion_stats['none']['correct'] += 1
        else:
            for dist in distortions:
                multi_distortion_stats[dist]['total'] += 1
                if is_correct:
                    multi_distortion_stats[dist]['correct'] += 1
                
                # 更新子类型统计
                for subtype in subtypes:
                    main_type, sub = subtype.split('_', 1)
                    if main_type == dist:
                        multi_distortion_stats[dist]['subtypes'][sub]['total'] += 1
                        if is_correct:
                            multi_distortion_stats[dist]['subtypes'][sub]['correct'] += 1
    
    # 计算当前准确率
    single_acc = total_single_correct / total_single_questions if total_single_questions > 0 else 0
    multi_acc = total_multi_correct / total_multi_questions if total_multi_questions > 0 else 0
    
    # 计算平衡准确率
    def calculate_balanced_accuracy(stats):
        total_types = 0
        balanced_acc = 0
        for dist_type, data in stats.items():
            if dist_type == 'none':
                continue
            if data['total'] > 0:
                total_types += 1
                balanced_acc += data['correct'] / data['total']
        return balanced_acc / total_types if total_types > 0 else 0
    
    single_balanced_acc = calculate_balanced_accuracy(single_distortion_stats)
    multi_balanced_acc = calculate_balanced_accuracy(multi_distortion_stats)
    
    # 输出当前结果
    print(f"\nQuestion: {question}")
    print(f"Options:\n{options_str}")
    print(f"Model Answer: {generated_text}")
    print(f"Correct Answer: {correct_answer}")
    print(f"Is Correct: {is_correct}")
    print(f"Single Distortion Accuracy: {single_acc:.4f} (Balanced: {single_balanced_acc:.4f})")
    print(f"Multi Distortion Accuracy: {multi_acc:.4f} (Balanced: {multi_balanced_acc:.4f})")

# 修改7：最终结果统计和保存
def print_and_save_stats(stats, title, file):
    print(f"\n{title}")
    file.write(f"\n{title}\n")
    
    total_correct = 0
    total_questions = 0
    
    for dist_type, data in stats.items():
        if dist_type == 'none':
            if data['total'] > 0:
                acc = data['correct'] / data['total']
                print(f"No Distortion: {acc:.4f} ({data['correct']}/{data['total']})")
                file.write(f"No Distortion: {acc:.4f} ({data['correct']}/{data['total']})\n")
            continue
        
        if data['total'] > 0:
            acc = data['correct'] / data['total']
            total_correct += data['correct']
            total_questions += data['total']
            print(f"{dist_type}: {acc:.4f} ({data['correct']}/{data['total']})")
            file.write(f"{dist_type}: {acc:.4f} ({data['correct']}/{data['total']})\n")
            
            # 打印子类型统计
            for subtype, subdata in data['subtypes'].items():
                if subdata['total'] > 0:
                    sub_acc = subdata['correct'] / subdata['total']
                    print(f"  {subtype}: {sub_acc:.4f} ({subdata['correct']}/{subdata['total']})")
                    file.write(f"  {subtype}: {sub_acc:.4f} ({subdata['correct']}/{subdata['total']})\n")
    
    if total_questions > 0:
        overall_acc = total_correct / total_questions
        print(f"Overall Accuracy: {overall_acc:.4f}")
        file.write(f"Overall Accuracy: {overall_acc:.4f}\n")

# 保存结果
results_dir = "./results"
os.makedirs(results_dir, exist_ok=True)

with open(os.path.join(results_dir, "cot_smartdoc_qa_results.txt"), "w") as f:
    # 单失真结果
    print_and_save_stats(single_distortion_stats, "Single Distortion Results:", f)
    
    # 多失真结果
    print_and_save_stats(multi_distortion_stats, "Multi Distortion Results:", f)
    
    # 总体结果
    total_questions = total_single_questions + total_multi_questions
    total_correct = total_single_correct + total_multi_correct
    if total_questions > 0:
        overall_acc = total_correct / total_questions
        print(f"\nTotal Accuracy (All Questions): {overall_acc:.4f}")
        f.write(f"\nTotal Accuracy (All Questions): {overall_acc:.4f}\n")
    
    # 计算加权平衡准确率
    single_weight = total_single_questions / (total_single_questions + total_multi_questions) if (total_single_questions + total_multi_questions) > 0 else 0
    multi_weight = total_multi_questions / (total_single_questions + total_multi_questions) if (total_single_questions + total_multi_questions) > 0 else 0
    weighted_balanced_acc = single_balanced_acc * single_weight + multi_balanced_acc * multi_weight
    print(f"\nWeighted Balanced Accuracy: {weighted_balanced_acc:.4f}")
    f.write(f"\nWeighted Balanced Accuracy: {weighted_balanced_acc:.4f}\n")