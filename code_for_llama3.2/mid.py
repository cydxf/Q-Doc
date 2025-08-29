import torch
from PIL import Image
from modelscope import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from datasets import load_from_disk  # 修改1: 使用load_from_disk替代load_dataset
import os
import re
from collections import defaultdict
import requests
import torch
from PIL import Image
from transformers import MllamaForConditionalGeneration, AutoProcessor
from tqdm import tqdm
from datasets import load_dataset
import os

device = "cuda"

# 修改2: 加载本地数据集
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")

model_id = "/data/models/Llama-3.2-11B-Vision-Instruct"

model = MllamaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(model_id)
# 初始化统计数据结构
# 单失真统计
single_distortion_stats = {
    'brightness': defaultdict(lambda: {'correct': 0, 'total': 0}),
    'motion_blur': defaultdict(lambda: {'correct': 0, 'total': 0}),
    'defocus': defaultdict(lambda: {'correct': 0, 'total': 0}),
    'no_distortion': {'correct': 0, 'total': 0}
}

# 多失真统计
multi_distortion_stats = {
    'brightness_motion': defaultdict(lambda: {'correct': 0, 'total': 0}),
    'brightness_defocus': defaultdict(lambda: {'correct': 0, 'total': 0})
}

# 总体统计
overall_stats = {
    'single': {'correct': 0, 'total': 0},
    'multi': {'correct': 0, 'total': 0},
    'all': {'correct': 0, 'total': 0}
}

# 修改3: 失真类型映射
DISTORTION_MAPPING = {
    'A': "亮度不足",
    'B': "运动模糊",
    'C': "失焦",
    'D': "无失真"
}

def get_correct_answers(row):
    """根据数据行确定正确答案"""
    distortions = []
    
    # 检查亮度失真
    if row['lighting'] in ['3', '4', '5']:
        distortions.append('A')  # 亮度不足
        brightness_level = f"brightness_{row['lighting']}"
    else:
        brightness_level = "normal"
    
    # 检查模糊类型
    blur_type = row['blur_type']
    if blur_type:
        if blur_type.startswith('Mb'):
            distortions.append('B')  # 运动模糊
            blur_level = f"motion_{blur_type}"
        elif blur_type.startswith('Ob'):
            distortions.append('C')  # 失焦
            blur_level = f"defocus_{blur_type}"
    else:
        blur_level = "no_blur"
    
    # 如果没有失真
    if not distortions:
        distortions = ['D']
    
    # 根据失真类型确定是单失真还是多失真
    is_single = row['distortion_type'] == 'S'
    
    # 组织返回结果
    result = {
        'answers': distortions,
        'brightness_level': brightness_level,
        'blur_level': blur_level,
        'is_single': is_single
    }
    
    return result

def parse_model_output(output, is_single):
    """解析模型输出"""
    output = output.strip().upper()
    
    if is_single:
        # 单选题：取第一个大写字母
        match = re.search(r'^[A-D]', output)
        return [match.group(0)] if match else []
    else:
        # 多选题：查找所有大写字母
        matches = re.findall(r'[A-D]', output)
        return sorted(set(matches))  # 去重并排序

# 开始测试
for example in tqdm(ds, desc="Evaluating", ncols=100):
    image = example['image'].convert('RGB')
    
    # 修改4: 获取正确答案和失真信息
    correct_info = get_correct_answers(example)
    correct_answers = correct_info['answers']
    is_single = correct_info['is_single']
    
    # 构建查询提示
    if is_single:
        query = ("请判断该文档图片的失真类型。该图片来自{}手机拍摄的文档{}。\n"
                 "请从以下选项中选择一个正确答案，并直接输出选项字母（例如：A）。不要输出其他任何内容\n"
                 "A: 亮度不足\nB: 运动模糊\nC: 失焦\nD: 无失真").format(
                     example['phone_platform'], example['doc_num'])
    else:
        query = ("请判断该文档图片的失真类型（多选）。该图片来自{}手机拍摄的文档{}。\n"
             "请从以下选项中选择所有符合的答案（可能有一种、两种或三种失真），并用逗号分隔的字母表示（例如：A 或 A,B）。不要输出其他任何内容\n"
             "注意：如果无失真请直接选择D。\n"
             "A: 亮度不足\nB: 运动模糊\nC: 失焦\nD: 无失真").format(
                     example['phone_platform'], example['doc_num'])
    
    # 模型推理
    messages = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": query}
        ]}
    ]
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        image,
        input_text,
        add_special_tokens=False,
        return_tensors="pt"
    ).to(model.device)

    output = model.generate(**inputs, max_new_tokens=4096)
    generated_text = processor.decode(output[0])
    # Extract the last part before <|eot_id|>
    parts = generated_text.split('<|start_header_id|>assistant<|end_header_id|>')
    if len(parts) > 1:
        last_part = parts[-1].strip()
    else:
        last_part = generated_text.strip()
    
    # Remove any punctuation and convert to lowercase
    generated_text = last_part.replace("<|eot_id|>","").replace(".","").upper()

    # 解析模型输出
    model_answers = parse_model_output(generated_text, is_single)
    
    # 检查是否正确
    is_correct = sorted(model_answers) == sorted(correct_answers)
    
    # 更新统计信息
    overall_stats['all']['total'] += 1
    if is_correct:
        overall_stats['all']['correct'] += 1
    
    if is_single:
        overall_stats['single']['total'] += 1
        if is_correct:
            overall_stats['single']['correct'] += 1
        
        # 更新单失真细分统计
        if 'A' in correct_answers:  # 亮度不足
            level = correct_info['brightness_level']
            single_distortion_stats['brightness'][level]['total'] += 1
            if is_correct:
                single_distortion_stats['brightness'][level]['correct'] += 1
        
        elif 'B' in correct_answers:  # 运动模糊
            level = correct_info['blur_level']
            single_distortion_stats['motion_blur'][level]['total'] += 1
            if is_correct:
                single_distortion_stats['motion_blur'][level]['correct'] += 1
        
        elif 'C' in correct_answers:  # 失焦
            level = correct_info['blur_level']
            single_distortion_stats['defocus'][level]['total'] += 1
            if is_correct:
                single_distortion_stats['defocus'][level]['correct'] += 1
        
        elif 'D' in correct_answers:  # 无失真
            single_distortion_stats['no_distortion']['total'] += 1
            if is_correct:
                single_distortion_stats['no_distortion']['correct'] += 1
    else:
        overall_stats['multi']['total'] += 1
        if is_correct:
            overall_stats['multi']['correct'] += 1
        
        # 更新多失真细分统计
        if 'A' in correct_answers and 'B' in correct_answers:  # 亮度不足+运动模糊
            level = f"{correct_info['brightness_level']}_{correct_info['blur_level']}"
            multi_distortion_stats['brightness_motion'][level]['total'] += 1
            if is_correct:
                multi_distortion_stats['brightness_motion'][level]['correct'] += 1
        
        elif 'A' in correct_answers and 'C' in correct_answers:  # 亮度不足+失焦
            level = f"{correct_info['brightness_level']}_{correct_info['blur_level']}"
            multi_distortion_stats['brightness_defocus'][level]['total'] += 1
            if is_correct:
                multi_distortion_stats['brightness_defocus'][level]['correct'] += 1
    
    # 实时输出
    print(f"\n手机平台: {example['phone_platform']}, 文档: {example['doc_num']}")
    print(f"亮度: {example['lighting']}, 模糊类型: {example['blur_type']}")
    print(f"问题类型: {'单失真' if is_single else '多失真'}")
    print(f"模型回答: {generated_text}")
    print(f"解析答案: {', '.join(model_answers)}")
    print(f"正确答案: {', '.join(correct_answers)}")
    print(f"是否正确: {'是' if is_correct else '否'}")
    
    # 计算当前准确率
    total_acc = overall_stats['all']['correct'] / overall_stats['all']['total'] if overall_stats['all']['total'] > 0 else 0
    single_acc = overall_stats['single']['correct'] / overall_stats['single']['total'] if overall_stats['single']['total'] > 0 else 0
    multi_acc = overall_stats['multi']['correct'] / overall_stats['multi']['total'] if overall_stats['multi']['total'] > 0 else 0
    
    print(f"当前总准确率: {total_acc:.4f}")
    print(f"单失真准确率: {single_acc:.4f}, 多失真准确率: {multi_acc:.4f}")

# 计算加权平衡准确率
# 修改5: 计算加权平衡准确率
def calculate_balanced_accuracy(stats_dict):
    total_weight = 0
    weighted_sum = 0
    
    for category, subcats in stats_dict.items():
        if isinstance(subcats, dict):  # 细分类型
            for level, data in subcats.items():
                if data['total'] > 0:
                    weight = 1 / data['total']
                    accuracy = data['correct'] / data['total']
                    total_weight += weight
                    weighted_sum += weight * accuracy
        else:  # 无细分类型（如无失真）
            if subcats['total'] > 0:
                weight = 1 / subcats['total']
                accuracy = subcats['correct'] / subcats['total']
                total_weight += weight
                weighted_sum += weight * accuracy
    
    return weighted_sum / total_weight if total_weight > 0 else 0

# 计算单失真平衡准确率
single_balanced_acc = calculate_balanced_accuracy(single_distortion_stats)

# 计算多失真平衡准确率
multi_balanced_acc = calculate_balanced_accuracy(multi_distortion_stats)

# 计算总体平衡准确率
overall_balanced_acc = (single_balanced_acc + multi_balanced_acc) / 2

# 汇总结果
print("\n最终结果:")
print(f"总样本数: {overall_stats['all']['total']}")
print(f"总准确率: {overall_stats['all']['correct'] / overall_stats['all']['total']:.4f}")
print(f"平衡后总准确率: {overall_balanced_acc:.4f}")

print("\n单失真结果:")
print(f"样本数: {overall_stats['single']['total']}, 准确率: {overall_stats['single']['correct'] / overall_stats['single']['total']:.4f}")
print(f"平衡准确率: {single_balanced_acc:.4f}")

print("\n多失真结果:")
print(f"样本数: {overall_stats['multi']['total']}, 准确率: {overall_stats['multi']['correct'] / overall_stats['multi']['total']:.4f}")
print(f"平衡准确率: {multi_balanced_acc:.4f}")

# 保存结果
results_dir = "./results/smartdoc_qa"
os.makedirs(results_dir, exist_ok=True)

with open(os.path.join(results_dir, "summary_results.txt"), "w") as f:
    f.write(f"总样本数: {overall_stats['all']['total']}\n")
    f.write(f"总准确率: {overall_stats['all']['correct'] / overall_stats['all']['total']:.4f}\n")
    f.write(f"平衡后总准确率: {overall_balanced_acc:.4f}\n\n")
    
    f.write("单失真结果:\n")
    f.write(f"样本数: {overall_stats['single']['total']}, 准确率: {overall_stats['single']['correct'] / overall_stats['single']['total']:.4f}\n")
    f.write(f"平衡准确率: {single_balanced_acc:.4f}\n")
    
    # 单失真细分统计
    f.write("\n单失真细分统计:\n")
    for dist_type, subcats in single_distortion_stats.items():
        f.write(f"\n{dist_type}:\n")
        if isinstance(subcats, dict):
            for level, data in subcats.items():
                if data['total'] > 0:
                    acc = data['correct'] / data['total']
                    f.write(f"  {level}: {data['correct']}/{data['total']} = {acc:.4f}\n")
        else:
            if subcats['total'] > 0:
                acc = subcats['correct'] / subcats['total']
                f.write(f"  {dist_type}: {subcats['correct']}/{subcats['total']} = {acc:.4f}\n")
    
    f.write("\n多失真结果:\n")
    f.write(f"样本数: {overall_stats['multi']['total']}, 准确率: {overall_stats['multi']['correct'] / overall_stats['multi']['total']:.4f}\n")
    f.write(f"平衡准确率: {multi_balanced_acc:.4f}\n")
    
    # 多失真细分统计
    f.write("\n多失真细分统计:\n")
    for dist_type, subcats in multi_distortion_stats.items():
        f.write(f"\n{dist_type}:\n")
        for level, data in subcats.items():
            if data['total'] > 0:
                acc = data['correct'] / data['total']
                f.write(f"  {level}: {data['correct']}/{data['total']} = {acc:.4f}\n")

print("测试完成，结果已保存至 ./results/smartdoc_qa/summary_results.txt")