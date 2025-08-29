import torch
from PIL import Image
from transformers import MllamaForConditionalGeneration, AutoProcessor
from tqdm import tqdm
from datasets import load_from_disk
import os
import re
import pickle
import json
import traceback

# 计算加权准确率
def calculate_weighted_accuracy(category_stats):
    weighted_sum = 0.0
    total_weight = 0.0
    
    # 遍历所有子类别（跳过'total'）
    for subtype, data in category_stats.items():
        if subtype == 'total':
            continue
            
        if data['count'] > 0:
            weight = 1 / data['count']
            accuracy = data['correct'] / data['count']
            weighted_sum += weight * accuracy
            total_weight += weight
    
    return weighted_sum / total_weight if total_weight > 0 else 0


# 测试文件写入功能
def test_file_writing():
    test_dir = "./results"
    test_file = os.path.join(test_dir, "file_write_test.txt")
    
    try:
        os.makedirs(test_dir, exist_ok=True)
        with open(test_file, "w") as f:
            f.write("This is a test file to verify write permissions.\n")
            f.write("If you see this message, file writing is working correctly.\n")
        
        print(f"✅ File writing test successful. Test file created at: {test_file}")
        os.remove(test_file)  # 清理测试文件
        print(f"✅ Test file removed successfully.")
        return True
    except Exception as e:
        print(f"❌ File writing test failed! Error: {str(e)}")
        print("Please check directory permissions and try again.")
        return False

# 测试结果计算逻辑
def test_result_calculation():
    print("\n===== Testing Result Calculation Logic =====")
    
    # 创建测试统计数据结构
    test_stats = {
        'lighting': {
            'total': {'correct': 8, 'count': 10},
            '3': {'correct': 3, 'count': 4},
            '4': {'correct': 2, 'count': 3},
            '5': {'correct': 3, 'count': 3}
        },
        'defocus': {
            'total': {'correct': 7, 'count': 10},
            'Ob1': {'correct': 2, 'count': 2},
            'Ob2': {'correct': 1, 'count': 3},
            'Ob3': {'correct': 4, 'count': 5}
        }
    }
    
    # 测试加权准确率计算
    def test_calculate_weighted_accuracy():
        # 照明加权准确率
        lighting_weights = [
            1/4,  # level3
            1/3,  # level4
            1/3   # level5
        ]
        lighting_accuracies = [
            3/4,  # level3
            2/3,  # level4
            3/3   # level5
        ]
        expected_weighted_lighting = sum(w * a for w, a in zip(lighting_weights, lighting_accuracies)) / sum(lighting_weights)
        
        # 散焦加权准确率
        defocus_weights = [
            1/2,  # Ob1
            1/3,  # Ob2
            1/5   # Ob3
        ]
        defocus_accuracies = [
            2/2,  # Ob1
            1/3,  # Ob2
            4/5   # Ob3
        ]
        expected_weighted_defocus = sum(w * a for w, a in zip(defocus_weights, defocus_accuracies)) / sum(defocus_weights)
        
        # 计算函数结果
        calculated_lighting = calculate_weighted_accuracy(test_stats['lighting'])
        calculated_defocus = calculate_weighted_accuracy(test_stats['defocus'])
        
        # 验证结果
        print(f"Lighting Weighted Accuracy: Expected={expected_weighted_lighting:.4f}, Calculated={calculated_lighting:.4f}")
        print(f"Defocus Weighted Accuracy: Expected={expected_weighted_defocus:.4f}, Calculated={calculated_defocus:.4f}")
        
        # 简单准确率验证
        lighting_simple = test_stats['lighting']['total']['correct'] / test_stats['lighting']['total']['count']
        defocus_simple = test_stats['defocus']['total']['correct'] / test_stats['defocus']['total']['count']
        
        print(f"Lighting Simple Accuracy: {lighting_simple:.4f}")
        print(f"Defocus Simple Accuracy: {defocus_simple:.4f}")
        
        # 检查加权准确率和简单准确率是否有显著差异
        assert abs(calculated_lighting - lighting_simple) > 0.01, "Lighting weighted should differ from simple accuracy"
        assert abs(calculated_defocus - defocus_simple) > 0.01, "Defocus weighted should differ from simple accuracy"
        
        return True
    
    try:
        test_calculate_weighted_accuracy()
        print("✅ Result calculation test passed successfully.")
        return True
    except Exception as e:
        print(f"❌ Result calculation test failed: {str(e)}")
        traceback.print_exc()
        return False

# 运行测试
if not test_file_writing():
    exit(1)

if not test_result_calculation():
    print("Proceeding with evaluation despite calculation test failure, but results may be inaccurate.")
    # 可以选择退出或继续
    # exit(1)

# 定义检查点文件路径
CHECKPOINT_FILE = "./results/checkpoint.pkl"
RESULTS_FILE = "./results/distortion_level_results.txt"

# 尝试加载检查点
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        print(f"Loading checkpoint from {CHECKPOINT_FILE}")
        try:
            with open(CHECKPOINT_FILE, "rb") as f:
                checkpoint = pickle.load(f)
                print("✅ Checkpoint loaded successfully.")
                return checkpoint
        except Exception as e:
            print(f"❌ Error loading checkpoint: {e}")
            print("Starting from scratch.")
    return None

# 保存检查点
def save_checkpoint(current_index, stats):
    checkpoint = {
        'current_index': current_index,
        'stats': stats
    }
    try:
        with open(CHECKPOINT_FILE, "wb") as f:
            pickle.dump(checkpoint, f)
        print(f"✅ Checkpoint saved at index {current_index}")
    except Exception as e:
        print(f"❌ Error saving checkpoint: {e}")

# 删除检查点（完成后）
def remove_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        try:
            os.remove(CHECKPOINT_FILE)
            print("✅ Checkpoint removed.")
        except Exception as e:
            print(f"❌ Error removing checkpoint: {e}")

# 加载数据集
print("Loading dataset...")
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")
print(f"Dataset loaded with {len(ds)} samples")

# 初始化模型和processor
print("Loading model...")
model_id = "/data/models/Llama-3.2-11B-Vision-Instruct"

model = MllamaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="cuda:1",
)
processor = AutoProcessor.from_pretrained(model_id)
print("Model loaded.")

# 定义答案映射
single_lighting_mapping = {
    '1': 'good', '2': 'good',
    '3': 'poor',
    '4': 'middle', '5': 'middle'
}

single_defocus_mapping = {
    'Ob1': 'good', 'Ob930': 'good', 'Ob910': 'good',
    'Ob2': 'middle', 'Ob3': 'middle', 'Ob830': 'middle', 'Ob840': 'middle',
    'Ob4': 'poor', 'Ob820': 'poor', 'Ob940': 'poor'
}

multi_lighting_mapping = {
    '2': 'good',
    '3': 'middle',
    '4': 'poor'
}

multi_defocus_mapping = {
    'None': 'good',
    'Ob1': 'middle', 'Ob820': 'middle', 'Ob930': 'middle',
    'Ob2': 'poor', 'Ob940': 'poor'
}

# 初始化统计数据结构
def initialize_stats():
    return {
        'single': {
            'lighting': {
                'total': {'correct': 0, 'count': 0},
                '1': {'correct': 0, 'count': 0},
                '2': {'correct': 0, 'count': 0},
                '3': {'correct': 0, 'count': 0},
                '4': {'correct': 0, 'count': 0},
                '5': {'correct': 0, 'count': 0}
            },
            'defocus': {
                'total': {'correct': 0, 'count': 0},
                'Ob1': {'correct': 0, 'count': 0},
                'Ob2': {'correct': 0, 'count': 0},
                'Ob3': {'correct': 0, 'count': 0},
                'Ob4': {'correct': 0, 'count': 0},
                'Ob820': {'correct': 0, 'count': 0},
                'Ob830': {'correct': 0, 'count': 0},
                'Ob840': {'correct': 0, 'count': 0},
                'Ob940': {'correct': 0, 'count': 0},
                'Ob910': {'correct': 0, 'count': 0},
                'Ob930': {'correct': 0, 'count': 0}
            },
            'total': {'correct': 0, 'count': 0}
        },
        'multi': {
            'lighting': {
                'total': {'correct': 0, 'count': 0},
                '2': {'correct': 0, 'count': 0},
                '3': {'correct': 0, 'count': 0},
                '4': {'correct': 0, 'count': 0}
            },
            'defocus': {
                'total': {'correct': 0, 'count': 0},
                'None': {'correct': 0, 'count': 0},
                'Ob1': {'correct': 0, 'count': 0},
                'Ob2': {'correct': 0, 'count': 0},
                'Ob820': {'correct': 0, 'count': 0},
                'Ob930': {'correct': 0, 'count': 0},
                'Ob940': {'correct': 0, 'count': 0}
            },
            'total': {'correct': 0, 'count': 0}
        }
    }

# 加载检查点或初始化
checkpoint = load_checkpoint()
if checkpoint:
    start_index = checkpoint['current_index'] + 1
    stats = checkpoint['stats']
    print(f"Resuming from index {start_index}/{len(ds)}")
else:
    start_index = 0
    stats = initialize_stats()
    print("Starting new evaluation.")

def clean_model_output(text):
    # Extract the last part before <|eot_id|>
    parts = text.split('<|start_header_id|>assistant<|end_header_id|>')
    if len(parts) > 1:
        last_part = parts[-1].strip()
    else:
        last_part = text.strip()
    
    # Remove any punctuation and convert to lowercase
    first_word = last_part.replace("<|eot_id|>","").replace(".","").lower()
    
    # Map common variations to our expected terms
    if first_word in ['good', 'adequate']:
        return 'good'
    elif first_word in ['middle', 'medium', 'moderate']:
        return 'middle'
    elif first_word in ['poor', 'bad']:
        return 'poor'
    else:
        return first_word  # return as is if not recognized

def evaluate_single_distortion(example, index):
    lighting = str(example['lighting'])
    blur_type = example['blur_type']
    
    # 跳过运动模糊或无失真情况
    if blur_type and blur_type.startswith('Mb'):
        print(f"Index {index}: Skipping motion blur sample")
        return False
    
    if blur_type is None and lighting not in ['1', '2', '3', '4', '5']:
        print(f"Index {index}: Skipping sample without valid distortion")
        return False
    
    # 确定要评估的失真类型
    if lighting in ['1', '2', '3', '4', '5']:
        # 光照失真
        correct_answer = single_lighting_mapping.get(lighting, '')
        if not correct_answer:
            return False
            
        prompt = ("Please assess the lighting condition of this document image. Choose one of the following levels:\n"
                 "good: The lighting is adequate for reading\n"
                 "middle: The lighting is somewhat poor but still readable\n"
                 "poor: The lighting is very poor and makes reading difficult\n"
                 "Answer with just one word: good, middle, or poor.")
        
        # 更新统计计数
        stats['single']['lighting']['total']['count'] += 1
        stats['single']['lighting'][lighting]['count'] += 1
        stats['single']['total']['count'] += 1
        dist_category = 'lighting'
    elif blur_type and blur_type.startswith('Ob'):
        # 散焦失真
        correct_answer = single_defocus_mapping.get(blur_type, '')
        if not correct_answer:
            return False
            
        prompt = ("Please assess the focus quality of this document image. Choose one of the following levels:\n"
                 "good: The text is clearly readable with good focus\n"
                 "middle: The text is somewhat blurry but still readable\n"
                 "poor: The text is very blurry and difficult to read\n"
                 "Answer with just one word: good, middle, or poor.")
        
        # 更新统计计数
        stats['single']['defocus']['total']['count'] += 1
        stats['single']['defocus'][blur_type]['count'] += 1
        stats['single']['total']['count'] += 1
        dist_category = 'defocus'
    else:
        return False
    
    # 准备和处理图像
    messages = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt}
        ]}
    ]
    
    try:
        input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(
            example['image'],
            input_text,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(model.device)

        output = model.generate(**inputs, max_new_tokens=4096)
        generated_text = processor.decode(output[0])
        
        # 清理和处理模型的答案
        print(f"Generated text{generated_text}")
        model_answer = clean_model_output(generated_text)
        is_correct = model_answer == correct_answer
        
        # 更新统计
        if is_correct:
            stats['single']['total']['correct'] += 1
            if dist_category == 'lighting':
                stats['single']['lighting']['total']['correct'] += 1
                stats['single']['lighting'][lighting]['correct'] += 1
            else:
                stats['single']['defocus']['total']['correct'] += 1
                stats['single']['defocus'][blur_type]['correct'] += 1
        
        # 打印当前状态
        print(f"\nIndex {index}: Single Distortion - {dist_category.capitalize()}")
        print(f"Correct Answer: {correct_answer}")
        print(f"Model Answer: {model_answer}")
        print(f"Is Correct: {is_correct}")
        return True
    
    except Exception as e:
        print(f"❌ Error processing sample {index}: {e}")
        return False

def evaluate_multi_distortion(example, index):
    lighting = str(example['lighting'])
    blur_type = example['blur_type']
    
    # 跳过运动模糊情况
    if blur_type and blur_type.startswith('Mb'):
        print(f"Index {index}: Skipping motion blur sample")
        return False
    
    if blur_type is None and lighting not in ['2', '3', '4']:
        print(f"Index {index}: Skipping sample without valid distortion")
        return False
    
    processed = False
    results = []
    
    # 评估光照（如果存在）
    if lighting in ['2', '3', '4']:
        correct_answer = multi_lighting_mapping.get(lighting, '')
        if correct_answer:
            prompt = ("Please assess the lighting condition of this document image. Choose one of the following levels:\n"
                     "good: The lighting is adequate for reading\n"
                     "middle: The lighting is somewhat poor but still readable\n"
                     "poor: The lighting is very poor and makes reading difficult\n"
                     "Answer with just one word: good, middle, or poor.")
            
            # 更新统计计数
            stats['multi']['lighting']['total']['count'] += 1
            stats['multi']['lighting'][lighting]['count'] += 1
            stats['multi']['total']['count'] += 1
            
            try:
                messages = [
                    {"role": "user", "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt}
                    ]}
                ]
                
                input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
                inputs = processor(
                    example['image'],
                    input_text,
                    add_special_tokens=False,
                    return_tensors="pt"
                ).to(model.device)

                output = model.generate(**inputs, max_new_tokens=4096)
                generated_text = processor.decode(output[0])
                print(f"Generated text:{generated_text}")
                model_answer = clean_model_output(generated_text)
                is_correct = model_answer == correct_answer
                
                if is_correct:
                    stats['multi']['total']['correct'] += 1
                    stats['multi']['lighting']['total']['correct'] += 1
                    stats['multi']['lighting'][lighting]['correct'] += 1
                
                results.append({
                    'type': 'lighting',
                    'correct_answer': correct_answer,
                    'model_answer': model_answer,
                    'is_correct': is_correct
                })
                
                processed = True
            except Exception as e:
                print(f"❌ Error processing lighting for sample {index}: {e}")
    
    # 评估散焦（如果存在）
    current_blur_type = blur_type if blur_type and blur_type.startswith('Ob') else 'None'
    correct_answer = multi_defocus_mapping.get(current_blur_type, '')
    if correct_answer:
        prompt = ("Please assess the focus quality of this document image. Choose one of the following levels:\n"
                 "good: The text is clearly readable with good focus\n"
                 "middle: The text is somewhat blurry but still readable\n"
                 "poor: The text is very blurry and difficult to read\n"
                 "Answer with just one word: good, middle, or poor.")
        
        # 更新统计计数
        stats['multi']['defocus']['total']['count'] += 1
        stats['multi']['defocus'][current_blur_type]['count'] += 1
        stats['multi']['total']['count'] += 1
        
        try:
            messages = [
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]}
            ]
            
            input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(
                example['image'],
                input_text,
                add_special_tokens=False,
                return_tensors="pt"
            ).to(model.device)

            output = model.generate(**inputs, max_new_tokens=4096)
            generated_text = processor.decode(output[0])
            
            model_answer = clean_model_output(generated_text)
            is_correct = model_answer == correct_answer
            
            if is_correct:
                stats['multi']['total']['correct'] += 1
                stats['multi']['defocus']['total']['correct'] += 1
                stats['multi']['defocus'][current_blur_type]['correct'] += 1
            
            results.append({
                'type': 'defocus',
                'correct_answer': correct_answer,
                'model_answer': model_answer,
                'is_correct': is_correct
            })
            
            processed = True
        except Exception as e:
            print(f"❌ Error processing defocus for sample {index}: {e}")
    
    # 打印结果
    for result in results:
        print(f"\nIndex {index}: Multi Distortion - {result['type'].capitalize()}")
        print(f"Correct Answer: {result['correct_answer']}")
        print(f"Model Answer: {result['model_answer']}")
        print(f"Is Correct: {result['is_correct']}")
    
    return processed


# 保存中间结果
def save_intermediate_results():
    try:
        with open("./results/intermediate_stats.json", "w") as f:
            json.dump(stats, f, indent=2)
        print("✅ Intermediate results saved.")
    except Exception as e:
        print(f"❌ Error saving intermediate results: {e}")

# 打印当前统计
def print_current_stats():
    print("\n===== Current Statistics =====")
    
    # 单一失真统计
    if stats['single']['total']['count'] > 0:
        single_acc = stats['single']['total']['correct'] / stats['single']['total']['count']
        print(f"Single Distortion - Total Accuracy: {single_acc:.4f} ({stats['single']['total']['correct']}/{stats['single']['total']['count']})")
        
        if stats['single']['lighting']['total']['count'] > 0:
            lighting_acc = stats['single']['lighting']['total']['correct'] / stats['single']['lighting']['total']['count']
            print(f"  Lighting Accuracy: {lighting_acc:.4f} ({stats['single']['lighting']['total']['correct']}/{stats['single']['lighting']['total']['count']})")
            
        if stats['single']['defocus']['total']['count'] > 0:
            defocus_acc = stats['single']['defocus']['total']['correct'] / stats['single']['defocus']['total']['count']
            print(f"  Defocus Accuracy: {defocus_acc:.4f} ({stats['single']['defocus']['total']['correct']}/{stats['single']['defocus']['total']['count']})")
    
    # 多重失真统计
    if stats['multi']['total']['count'] > 0:
        multi_acc = stats['multi']['total']['correct'] / stats['multi']['total']['count']
        print(f"Multi Distortion - Total Accuracy: {multi_acc:.4f} ({stats['multi']['total']['correct']}/{stats['multi']['total']['count']})")
        
        if stats['multi']['lighting']['total']['count'] > 0:
            lighting_acc = stats['multi']['lighting']['total']['correct'] / stats['multi']['lighting']['total']['count']
            print(f"  Lighting Accuracy: {lighting_acc:.4f} ({stats['multi']['lighting']['total']['correct']}/{stats['multi']['lighting']['total']['count']})")
            
        if stats['multi']['defocus']['total']['count'] > 0:
            defocus_acc = stats['multi']['defocus']['total']['correct'] / stats['multi']['defocus']['total']['count']
            print(f"  Defocus Accuracy: {defocus_acc:.4f} ({stats['multi']['defocus']['total']['correct']}/{stats['multi']['defocus']['total']['count']})")

# 主评估循环
try:
    # 使用range遍历索引
    for idx in tqdm(range(start_index, len(ds)), desc="Evaluating", ncols=100, initial=start_index, total=len(ds)):
        example = ds[idx]
        
        if example['distortion_type'] == 'S':
            processed = evaluate_single_distortion(example, idx)
        else:
            processed = evaluate_multi_distortion(example, idx)
        
        # 每10个样本保存一次检查点
        if idx % 10 == 0:
            save_checkpoint(idx, stats)
        
        # 每50个样本打印一次进度
        if idx % 50 == 0:
            print_current_stats()
            save_intermediate_results()
    
    # 评估完成后删除检查点
    remove_checkpoint()

except KeyboardInterrupt:
    print("\nEvaluation interrupted by user.")
    if 'idx' in locals():
        print(f"Saving checkpoint at index {idx}")
        save_checkpoint(idx, stats)
    exit(0)
except Exception as e:
    print(f"\n❌ Critical error during evaluation: {e}")
    if 'idx' in locals():
        print(f"Saving checkpoint at index {idx}")
        save_checkpoint(idx, stats)
    exit(1)

# 计算最终加权准确率
print("\nCalculating final weighted accuracies...")
single_lighting_weighted = calculate_weighted_accuracy(stats['single']['lighting'])
single_defocus_weighted = calculate_weighted_accuracy(stats['single']['defocus'])
multi_lighting_weighted = calculate_weighted_accuracy(stats['multi']['lighting'])
multi_defocus_weighted = calculate_weighted_accuracy(stats['multi']['defocus'])

# 保存最终结果
try:
    os.makedirs("./results", exist_ok=True)
    
    with open(RESULTS_FILE, "w") as f:
        # 单一失真结果
        f.write("=== Single Distortion Results ===\n")
        if stats['single']['total']['count'] > 0:
            f.write(f"Total Samples: {stats['single']['total']['count']}\n")
            f.write(f"Total Correct: {stats['single']['total']['correct']}\n")
            f.write(f"Simple Accuracy: {stats['single']['total']['correct']/stats['single']['total']['count']:.4f}\n")
            
            if stats['single']['lighting']['total']['count'] > 0:
                f.write("\nLighting Accuracy:\n")
                f.write(f"Overall: {stats['single']['lighting']['total']['correct']/stats['single']['lighting']['total']['count']:.4f}\n")
                f.write(f"Weighted: {single_lighting_weighted:.4f}\n")
                f.write("Details:\n")
                for val in ['1', '2', '3', '4', '5']:
                    if stats['single']['lighting'][val]['count'] > 0:
                        acc = stats['single']['lighting'][val]['correct'] / stats['single']['lighting'][val]['count']
                        f.write(f"  {val}: {acc:.4f} ({stats['single']['lighting'][val]['correct']}/{stats['single']['lighting'][val]['count']})\n")
            
            if stats['single']['defocus']['total']['count'] > 0:
                f.write("\nDefocus Accuracy:\n")
                f.write(f"Overall: {stats['single']['defocus']['total']['correct']/stats['single']['defocus']['total']['count']:.4f}\n")
                f.write(f"Weighted: {single_defocus_weighted:.4f}\n")
                f.write("Details:\n")
                for val in ['Ob1', 'Ob2', 'Ob3', 'Ob4', 'Ob820', 'Ob830', 'Ob840', 'Ob940', 'Ob910', 'Ob930']:
                    if stats['single']['defocus'][val]['count'] > 0:
                        acc = stats['single']['defocus'][val]['correct'] / stats['single']['defocus'][val]['count']
                        f.write(f"  {val}: {acc:.4f} ({stats['single']['defocus'][val]['correct']}/{stats['single']['defocus'][val]['count']})\n")
        
        # 多重失真结果
        f.write("\n=== Multi Distortion Results ===\n")
        if stats['multi']['total']['count'] > 0:
            f.write(f"Total Samples: {stats['multi']['total']['count']}\n")
            f.write(f"Total Correct: {stats['multi']['total']['correct']}\n")
            f.write(f"Simple Accuracy: {stats['multi']['total']['correct']/stats['multi']['total']['count']:.4f}\n")
            
            if stats['multi']['lighting']['total']['count'] > 0:
                f.write("\nLighting Accuracy:\n")
                f.write(f"Overall: {stats['multi']['lighting']['total']['correct']/stats['multi']['lighting']['total']['count']:.4f}\n")
                f.write(f"Weighted: {multi_lighting_weighted:.4f}\n")
                f.write("Details:\n")
                for val in ['2', '3', '4']:
                    if stats['multi']['lighting'][val]['count'] > 0:
                        acc = stats['multi']['lighting'][val]['correct'] / stats['multi']['lighting'][val]['count']
                        f.write(f"  {val}: {acc:.4f} ({stats['multi']['lighting'][val]['correct']}/{stats['multi']['lighting'][val]['count']})\n")
            
            if stats['multi']['defocus']['total']['count'] > 0:
                f.write("\nDefocus Accuracy:\n")
                f.write(f"Overall: {stats['multi']['defocus']['total']['correct']/stats['multi']['defocus']['total']['count']:.4f}\n")
                f.write(f"Weighted: {multi_defocus_weighted:.4f}\n")
                f.write("Details:\n")
                for val in ['None', 'Ob1', 'Ob2', 'Ob820', 'Ob930', 'Ob940']:
                    if stats['multi']['defocus'][val]['count'] > 0:
                        acc = stats['multi']['defocus'][val]['correct'] / stats['multi']['defocus'][val]['count']
                        f.write(f"  {val}: {acc:.4f} ({stats['multi']['defocus'][val]['correct']}/{stats['multi']['defocus'][val]['count']})\n")
    
    print(f"\nEvaluation completed. Results saved to {RESULTS_FILE}")
    print("Final Results:")
    
    if stats['single']['total']['count'] > 0:
        single_acc = stats['single']['total']['correct'] / stats['single']['total']['count']
        print(f"Single Distortion Accuracy: {single_acc:.4f}")
        print(f"Single Lighting Weighted Accuracy: {single_lighting_weighted:.4f}")
        print(f"Single Defocus Weighted Accuracy: {single_defocus_weighted:.4f}")
    
    if stats['multi']['total']['count'] > 0:
        multi_acc = stats['multi']['total']['correct'] / stats['multi']['total']['count']
        print(f"Multi Distortion Accuracy: {multi_acc:.4f}")
        print(f"Multi Lighting Weighted Accuracy: {multi_lighting_weighted:.4f}")
        print(f"Multi Defocus Weighted Accuracy: {multi_defocus_weighted:.4f}")
    
except Exception as e:
    print(f"❌ Error saving final results: {e}")
    # 即使保存最终结果失败，也尝试保存中间结果
    save_intermediate_results()
    print("Intermediate results saved. Please check the error.")