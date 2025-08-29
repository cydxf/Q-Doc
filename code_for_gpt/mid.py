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
import json
import pickle

from tqdm import tqdm
from datasets import load_dataset, load_from_disk
from PIL import Image
import os
import pandas as pd
import re

# Initialize OpenAI client
client = OpenAI(api_key="") # 填入API KEY

# 创建临时文件夹
temp_dir = tempfile.mkdtemp()

# 检查点文件路径
CHECKPOINT_FILE = "checkpoint.pkl"


# 加载或初始化检查点
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'rb') as f:
            return pickle.load(f)
    return None


# 保存检查点
def save_checkpoint(data):
    with open(CHECKPOINT_FILE, 'wb') as f:
        pickle.dump(data, f)


# 初始化数据结构
def init_data_structures():
    # Single distortion accuracy tracking
    single_distortion_accuracy = {
        'lighting': {'3': 0, '4': 0, '5': 0, 'total': 0},
        'motion_blur': {'Mb1': 0, 'Mb2': 0, 'total': 0},
        'defocus': {'Ob1': 0, 'Ob2': 0, 'Ob3': 0, 'Ob4': 0, 'Ob820': 0, 'Ob830': 0,
                    'Ob840': 0, 'Ob940': 0, 'Ob910': 0, 'Ob930': 0, 'total': 0},
        'no_distortion': 0,
        'total': 0
    }

    # Multi-distortion accuracy tracking
    multi_distortion_accuracy = {
        'lighting': {'3': 0, '4': 0, '5': 0, 'total': 0},
        'motion_blur': {'Mb1': 0, 'Mb2': 0, 'total': 0},
        'defocus': {'Ob1': 0, 'Ob2': 0, 'Ob3': 0, 'Ob4': 0, 'Ob820': 0, 'Ob830': 0,
                    'Ob840': 0, 'Ob940': 0, 'Ob910': 0, 'Ob930': 0, 'total': 0},
        'no_distortion': 0,
        'total': 0
    }

    # Counts for balanced accuracy calculation
    single_distortion_counts = {k: {sk: 0 for sk in sv.keys()} if isinstance(sv, dict) else 0
                                for k, sv in single_distortion_accuracy.items()}
    multi_distortion_counts = {k: {sk: 0 for sk in sv.keys()} if isinstance(sv, dict) else 0
                               for k, sv in multi_distortion_accuracy.items()}

    return single_distortion_accuracy, multi_distortion_accuracy, single_distortion_counts, multi_distortion_counts


# 尝试加载检查点
checkpoint = load_checkpoint()
if checkpoint:
    single_distortion_accuracy = checkpoint['single_distortion_accuracy']
    multi_distortion_accuracy = checkpoint['multi_distortion_accuracy']
    single_distortion_counts = checkpoint['single_distortion_counts']
    multi_distortion_counts = checkpoint['multi_distortion_counts']
    processed_indices = set(checkpoint['processed_indices'])
    print(f"Loaded checkpoint. Resuming from {len(processed_indices)} processed samples.")
else:
    single_distortion_accuracy, multi_distortion_accuracy, single_distortion_counts, multi_distortion_counts = init_data_structures()
    processed_indices = set()
    print("No checkpoint found. Starting from scratch.")

# Load dataset
ds = load_from_disk("D:\Downloads\smartdoc_qa_dataset")


# MODIFIED: Function to determine distortion types
def get_distortion_types(row):
    distortions = []
    if row['lighting'] in ['3', '4', '5']:
        distortions.append(('lighting', row['lighting']))
    if row['blur_type']:
        if row['blur_type'].startswith('Mb'):
            distortions.append(('motion_blur', row['blur_type']))
        elif row['blur_type'].startswith('Ob'):
            distortions.append(('defocus', row['blur_type']))
    return distortions


# MODIFIED: Function to generate options and correct answer
def generate_question(row):
    distortions = get_distortion_types(row)
    is_multi = row['distortion_type'] == 'M'

    # Base options - we'll shuffle these for single distortion questions
    options = {
        'A': 'Insufficient brightness',
        'B': 'Motion blur',
        'C': 'Defocus',
        'D': 'No-distortion'
    }

    if is_multi:
        # For multi-distortion, we need to select all applicable options
        correct_answers = []
        distortion_map = {
            'lighting': 'A',
            'motion_blur': 'B',
            'defocus': 'C'
        }

        for dist_type, dist_subtype in distortions:
            correct_answers.append(distortion_map[dist_type])

        if not correct_answers:
            correct_answers = ['D']

        correct_choice = ','.join(sorted(correct_answers))
        question_type = "multi"
    else:
        # For single distortion, we need to select one correct option
        if distortions:
            dist_type, dist_subtype = distortions[0]
            distortion_map = {
                'lighting': 'A',
                'motion_blur': 'B',
                'defocus': 'C'
            }
            correct_choice = distortion_map[dist_type]
        else:
            correct_choice = 'D'
        question_type = "single"

    question_text = "Answer with the option's letter from the given choices directly.Only reply the uppercase letter of the correct option."
    if is_multi:
        question_text += "（There may be more than one correct answer, please select all that apply）"
    question_text += "\noptions：\n"
    for opt, desc in options.items():
        question_text += f"{opt}: {desc}\n"

    return question_text, correct_choice, question_type, options, distortions


# Function to encode the image
def encode_image(image):
    # Save PIL Image to temporary file
    temp_img_path = os.path.join(temp_dir, "temp_image.jpg")
    image.save(temp_img_path)

    with open(temp_img_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


# MODIFIED: Calculate current accuracies
def calculate_accuracies(accuracy_dict, count_dict):
    accuracies = {}
    balanced_weights = {}
    balanced_sum = 0

    # Calculate raw accuracies
    for category, sub_dict in accuracy_dict.items():
        if isinstance(sub_dict, dict):
            accuracies[category] = {}
            for subcategory, correct in sub_dict.items():
                if count_dict[category][subcategory] > 0:
                    acc = correct / count_dict[category][subcategory]
                    accuracies[category][subcategory] = acc
                    # For balanced accuracy, we weight by inverse frequency
                    if subcategory != 'total':
                        weight = 1 / count_dict[category][subcategory] if count_dict[category][
                                                                              subcategory] > 0 else 0
                        balanced_weights[f"{category}_{subcategory}"] = weight
                        balanced_sum += weight * acc
        else:
            if count_dict[category] > 0:
                acc = sub_dict / count_dict[category]
                accuracies[category] = acc
                if category != 'total':
                    weight = 1 / count_dict[category] if count_dict[category] > 0 else 0
                    balanced_weights[category] = weight
                    balanced_sum += weight * acc

    # Calculate balanced accuracy
    total_weight = sum(balanced_weights.values())
    balanced_accuracy = balanced_sum / total_weight if total_weight > 0 else 0

    return {
        'raw_accuracies': accuracies,
        'balanced_accuracy': balanced_accuracy
    }


# 保存检查点数据
def save_checkpoint_data(index):
    checkpoint_data = {
        'single_distortion_accuracy': single_distortion_accuracy,
        'multi_distortion_accuracy': multi_distortion_accuracy,
        'single_distortion_counts': single_distortion_counts,
        'multi_distortion_counts': multi_distortion_counts,
        'processed_indices': list(processed_indices)
    }
    save_checkpoint(checkpoint_data)
    print(f"\nCheckpoint saved at index {index}")


# 处理数据集
for idx, example in enumerate(tqdm(ds, desc="Evaluating", ncols=100)):
    # 跳过已处理的样本
    if idx in processed_indices:
        continue

    try:
        image = example['image']
        question_text, correct_choice, question_type, options, distortions = generate_question(example)

        prompt = f"{question_text} \nAnswer with the option's letter from the given choices directly.Only reply the uppercase letter of the correct option.If it's a multiple-choice question, separate the options with a comma (e.g. A, B)."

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

        model_answer = response.choices[0].message.content
        if question_type == "multi":
            # For multi-choice, split and sort the answers for comparison
            model_choices = [x.strip() for x in model_answer.split(',')]
            model_choices_sorted = ','.join(sorted(model_choices))
            is_correct = model_choices_sorted == correct_choice
        else:
            # For single choice, direct comparison
            is_correct = model_answer.strip() == correct_choice

        # MODIFIED: Update accuracy counters
        if question_type == "single":
            single_distortion_accuracy['total'] += is_correct
            single_distortion_counts['total'] += 1

            if not distortions:  # No distortion
                single_distortion_counts['no_distortion'] += 1
                single_distortion_accuracy['no_distortion'] += is_correct
            else:
                dist_type, dist_subtype = distortions[0]
                single_distortion_counts[dist_type]['total'] += 1
                single_distortion_counts[dist_type][dist_subtype] += 1
                single_distortion_accuracy[dist_type]['total'] += is_correct
                single_distortion_accuracy[dist_type][dist_subtype] += is_correct
        else:  # multi
            multi_distortion_accuracy['total'] += is_correct
            multi_distortion_counts['total'] += 1

            if not distortions:  # No distortion
                multi_distortion_counts['no_distortion'] += 1
                multi_distortion_accuracy['no_distortion'] += is_correct
            else:
                for dist_type, dist_subtype in distortions:
                    multi_distortion_counts[dist_type]['total'] += 1
                    multi_distortion_counts[dist_type][dist_subtype] += 1
                    multi_distortion_accuracy[dist_type]['total'] += is_correct
                    multi_distortion_accuracy[dist_type][dist_subtype] += is_correct

        # 添加到已处理集合
        processed_indices.add(idx)

        # 每处理10个样本保存一次检查点并打印进度
        if len(processed_indices) % 10 == 0:
            single_acc = calculate_accuracies(single_distortion_accuracy, single_distortion_counts)
            multi_acc = calculate_accuracies(multi_distortion_accuracy, multi_distortion_counts)

            # Output current results
            print(f"\nQuestion Type: {question_type}")
            print(f"Options: {options}")
            print(f"Correct Answer: {correct_choice}")
            print(f"Model Answer: {model_answer}")
            print(f"Is Correct: {is_correct}")

            if question_type == "single":
                print("\nSingle Distortion Current Accuracies:")
                print(f"Overall Accuracy: {single_acc['raw_accuracies']['total']:.4f}")
                print(f"Balanced Accuracy: {single_acc['balanced_accuracy']:.4f}")
                for cat, sub_acc in single_acc['raw_accuracies'].items():
                    if isinstance(sub_acc, dict):
                        print(f"{cat}:")
                        for sub_cat, acc in sub_acc.items():
                            if sub_cat != 'total':
                                print(f"  {sub_cat}: {acc:.4f}")
                        print(f"  Total: {sub_acc.get('total', 0):.4f}")
                    elif cat != 'total':
                        print(f"{cat}: {sub_acc:.4f}")
            else:
                print("\nMulti Distortion Current Accuracies:")
                print(f"Overall Accuracy: {multi_acc['raw_accuracies']['total']:.4f}")
                print(f"Balanced Accuracy: {multi_acc['balanced_accuracy']:.4f}")
                for cat, sub_acc in multi_acc['raw_accuracies'].items():
                    if isinstance(sub_acc, dict):
                        print(f"{cat}:")
                        for sub_cat, acc in sub_acc.items():
                            if sub_cat != 'total':
                                print(f"  {sub_cat}: {acc:.4f}")
                        print(f"  Total: {sub_acc.get('total', 0):.4f}")
                    elif cat != 'total':
                        print(f"{cat}: {sub_acc:.4f}")

            # 保存检查点
            save_checkpoint_data(idx)

    except Exception as e:
        print(f"\nError processing index {idx}: {str(e)}")
        # 保存检查点以便可以从错误点恢复
        save_checkpoint_data(idx)
        # 可以选择继续处理下一个样本或退出
        continue


# Final results calculation and saving
def save_final_results(accuracy_dict, count_dict, filename_prefix):
    results = calculate_accuracies(accuracy_dict, count_dict)

    # Create results directory if it doesn't exist
    results_dir = "./results"
    os.makedirs(results_dir, exist_ok=True)

    with open(os.path.join(results_dir, f"{filename_prefix}_results.txt"), "w") as f:
        f.write(f"Overall Accuracy: {results['raw_accuracies']['total']:.4f}\n")
        f.write(f"Balanced Accuracy: {results['balanced_accuracy']:.4f}\n\n")

        f.write("Accuracy by Distortion Type:\n")
        for cat, sub_acc in results['raw_accuracies'].items():
            if isinstance(sub_acc, dict):
                f.write(f"{cat}:\n")
                for sub_cat, acc in sub_acc.items():
                    if sub_cat != 'total':
                        f.write(f"  {sub_cat}: {acc:.4f}\n")
                f.write(f"  Total: {sub_acc.get('total', 0):.4f}\n\n")
            elif cat != 'total':
                f.write(f"{cat}: {sub_acc:.4f}\n\n")

        f.write("\nSample Counts:\n")
        for cat, sub_count in count_dict.items():
            if isinstance(sub_count, dict):
                f.write(f"{cat}:\n")
                for sub_cat, cnt in sub_count.items():
                    if sub_cat != 'total':
                        f.write(f"  {sub_cat}: {cnt}\n")
                f.write(f"  Total: {sub_count.get('total', 0)}\n\n")
            else:
                f.write(f"{cat}: {sub_count}\n")


# 保存汇总结果到文件
save_final_results(single_distortion_accuracy, single_distortion_counts, "single_distortion")
save_final_results(multi_distortion_accuracy, multi_distortion_counts, "multi_distortion")

# 删除临时文件夹及其内容
shutil.rmtree(temp_dir)

# 删除检查点文件（如果存在）
if os.path.exists(CHECKPOINT_FILE):
    os.remove(CHECKPOINT_FILE)
    print("Checkpoint file removed after successful completion.")