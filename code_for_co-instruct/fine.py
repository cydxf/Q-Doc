import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from datasets import load_from_disk
import os
import pickle
import json
import traceback
# 计算加权准确率 - 修正版本
def calculate_weighted_accuracy(category_stats):
    """
    计算加权准确率
    输入结构示例:
        {
            'total': {'correct': 8, 'count': 10},
            '3': {'correct': 3, 'count': 4},
            '4': {'correct': 2, 'count': 3},
            '5': {'correct': 3, 'count': 3}
        }
    """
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

# 加载数据集 - 不转换为列表
print("Loading dataset...")
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")
print(f"Dataset loaded with {len(ds)} samples")

# 初始化模型和tokenizer
print("Loading model...")
model = AutoModelForCausalLM.from_pretrained("q-future/co-instruct", 
                                             trust_remote_code=True, 
                                             torch_dtype=torch.float16,
                                             attn_implementation="eager", 
                                             device_map={"":"cuda:0"})
tokenizer = AutoTokenizer.from_pretrained("q-future/co-instruct")
print("Model loaded.")

# 答案映射
SINGLE_LIGHTING_ANSWERS = {
    '1': 'good',
    '2': 'good',
    '3': 'poor',
    '4': 'middle',
    '5': 'middle'
}

SINGLE_DEFOCUS_ANSWERS = {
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

MULTI_LIGHTING_ANSWERS = {
    '2': 'good',
    '3': 'middle',
    '4': 'poor'
}

MULTI_DEFOCUS_ANSWERS = {
    None: 'good',
    'Ob1': 'middle',
    'Ob820': 'middle',
    'Ob930': 'middle',
    'Ob2': 'poor',
    'Ob940': 'poor'
}

# 初始化统计数据结构
def initialize_stats():
    return {
        'single': {
            'lighting': {
                'total': {'correct': 0, 'count': 0},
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

# 获取提示模板
def get_prompt(distortion_type, question_type):
    if distortion_type == 'lighting':
        return ("USER: The image: <|image|> Please assess the lighting condition of this document image. "
                "Choose one of the following levels:\n"
                "good: The lighting is adequate for reading\n"
                "middle: The lighting is somewhat poor but still readable\n"
                "poor: The lighting is very poor and makes reading difficult\n"
                "Answer with just one word: good, middle, or poor. ASSISTANT:")
    elif distortion_type == 'defocus':
        return ("USER: The image: <|image|> Please assess the focus quality of this document image. "
                "Choose one of the following levels:\n"
                "good: The text is sharp and perfectly readable\n"
                "middle: The text is somewhat blurry but still readable\n"
                "poor: The text is very blurry and difficult to read\n"
                "Answer with just one word: good, middle, or poor.ASSISTANT:")

# 评估单一失真
def evaluate_single_distortion(example, index):
    lighting = str(example['lighting'])
    blur_type = example['blur_type']
    
    # 跳过运动模糊或无失真情况
    if blur_type and blur_type.startswith('Mb'):
        print(f"Index {index}: Skipping motion blur sample")
        return False
    
    if not (lighting in ['3','4','5'] or (blur_type and blur_type.startswith('Ob'))):
        print(f"Index {index}: Skipping sample without valid distortion")
        return False
    
    stats['single']['total']['count'] += 1
    
    if lighting in ['3','4','5']:
        # 评估光照失真
        correct_answer = SINGLE_LIGHTING_ANSWERS[lighting]
        prompt = get_prompt('lighting', 'single')
        image = example['image']
        
        try:
            # 生成回答
            result = model.chat(prompt, [image], max_new_tokens=1024)
            result = result.cpu()
            valid_result = [token for token in result[0] if token >= 0]
            output_text = tokenizer.decode(valid_result, skip_special_tokens=True)
            
            # 提取回答部分
            if "ASSISTANT:" in output_text:
                generated_answer = output_text.split("ASSISTANT:")[-1].strip()
            else:
                generated_answer = output_text.strip()
            
            # 清理回答
            generated_answer = generated_answer.replace(".","").replace(":","").lower().strip()
            
            # 检查答案是否正确
            is_correct = correct_answer in generated_answer
            
            # 更新统计
            stats['single']['lighting']['total']['count'] += 1
            stats['single']['lighting'][lighting]['count'] += 1
            if is_correct:
                stats['single']['lighting']['total']['correct'] += 1
                stats['single']['lighting'][lighting]['correct'] += 1
                stats['single']['total']['correct'] += 1
            
            # 打印当前状态
            print(f"\nIndex {index}: Single Distortion - Lighting {lighting}")
            print(f"Prompt: {prompt}")
            print(f"Correct Answer: {correct_answer}")
            print(f"Model Answer: {generated_answer}")
            print(f"Is Correct: {is_correct}")
            return True
        except Exception as e:
            print(f"❌ Error processing sample {index}: {e}")
            return False
    
    elif blur_type and blur_type.startswith('Ob'):
        # 评估散焦失真
        correct_answer = SINGLE_DEFOCUS_ANSWERS[blur_type]
        prompt = get_prompt('defocus', 'single')
        image = example['image']
        
        try:
            # 生成回答
            result = model.chat(prompt, [image], max_new_tokens=1024)
            result = result.cpu()
            valid_result = [token for token in result[0] if token >= 0]
            output_text = tokenizer.decode(valid_result, skip_special_tokens=True)
            
            # 提取回答部分
            if "ASSISTANT:" in output_text:
                generated_answer = output_text.split("ASSISTANT:")[-1].strip()
            else:
                generated_answer = output_text.strip()
            
            # 清理回答
            generated_answer = generated_answer.replace(".","").replace(":","").lower().strip()
            
            # 检查答案是否正确
            is_correct = correct_answer in generated_answer
            
            # 更新统计
            stats['single']['defocus']['total']['count'] += 1
            stats['single']['defocus'][blur_type]['count'] += 1
            if is_correct:
                stats['single']['defocus']['total']['correct'] += 1
                stats['single']['defocus'][blur_type]['correct'] += 1
                stats['single']['total']['correct'] += 1
            
            # 打印当前状态
            print(f"\nIndex {index}: Single Distortion - Defocus {blur_type}")
            print(f"Prompt: {prompt}")
            print(f"Correct Answer: {correct_answer}")
            print(f"Model Answer: {generated_answer}")
            print(f"Is Correct: {is_correct}")
            return True
        except Exception as e:
            print(f"❌ Error processing sample {index}: {e}")
            return False

# 评估多重失真
def evaluate_multi_distortion(example, index):
    lighting = str(example['lighting'])
    blur_type = example['blur_type']
    
    # 跳过运动模糊情况
    if blur_type and blur_type.startswith('Mb'):
        print(f"Index {index}: Skipping motion blur sample")
        return False
    
    stats['multi']['total']['count'] += 1
    processed = False
    
    try:
        # 评估光照（如果存在）
        if lighting in ['2','3','4']:
            correct_answer = MULTI_LIGHTING_ANSWERS[lighting]
            prompt = get_prompt('lighting', 'multi')
            image = example['image']
            
            # 生成回答
            result = model.chat(prompt, [image], max_new_tokens=1024)
            result = result.cpu()
            valid_result = [token for token in result[0] if token >= 0]
            output_text = tokenizer.decode(valid_result, skip_special_tokens=True)
            
            # 提取回答部分
            if "ASSISTANT:" in output_text:
                generated_answer = output_text.split("ASSISTANT:")[-1].strip()
            else:
                generated_answer = output_text.strip()
            
            # 清理回答
            generated_answer = generated_answer.replace(".","").replace(":","").lower().strip()
            
            # 检查答案是否正确
            is_correct = correct_answer in generated_answer
            
            # 更新统计
            stats['multi']['lighting']['total']['count'] += 1
            stats['multi']['lighting'][lighting]['count'] += 1
            if is_correct:
                stats['multi']['lighting']['total']['correct'] += 1
                stats['multi']['lighting'][lighting]['correct'] += 1
                stats['multi']['total']['correct'] += 1
            
            # 打印当前状态
            print(f"\nIndex {index}: Multi Distortion - Lighting {lighting}")
            print(f"Prompt: {prompt}")
            print(f"Correct Answer: {correct_answer}")
            print(f"Model Answer: {generated_answer}")
            print(f"Is Correct: {is_correct}")
            processed = True
        
        # 评估散焦（如果存在）
        if blur_type and blur_type.startswith('Ob'):
            correct_answer = MULTI_DEFOCUS_ANSWERS[blur_type]
        else:
            correct_answer = MULTI_DEFOCUS_ANSWERS[None]
        
        prompt = get_prompt('defocus', 'multi')
        image = example['image']
        
        # 生成回答
        result = model.chat(prompt, [image], max_new_tokens=1024)
        result = result.cpu()
        valid_result = [token for token in result[0] if token >= 0]
        output_text = tokenizer.decode(valid_result, skip_special_tokens=True)
        
        # 提取回答部分
        if "ASSISTANT:" in output_text:
            generated_answer = output_text.split("ASSISTANT:")[-1].strip()
        else:
            generated_answer = output_text.strip()
        
        # 清理回答
        generated_answer = generated_answer.replace(".","").replace(":","").lower().strip()
        
        # 检查答案是否正确
        is_correct = correct_answer in generated_answer
        
        # 更新统计
        stats['multi']['defocus']['total']['count'] += 1
        if blur_type:
            stats['multi']['defocus'][blur_type]['count'] += 1
        if is_correct:
            stats['multi']['defocus']['total']['correct'] += 1
            if blur_type:
                stats['multi']['defocus'][blur_type]['correct'] += 1
            stats['multi']['total']['correct'] += 1
        
        # 打印当前状态
        print(f"\nIndex {index}: Multi Distortion - Defocus {blur_type if blur_type else 'None'}")
        print(f"Prompt: {prompt}")
        print(f"Correct Answer: {correct_answer}")
        print(f"Model Answer: {generated_answer}")
        print(f"Is Correct: {is_correct}")
        return True
    
    except Exception as e:
        print(f"❌ Error processing sample {index}: {e}")
        return processed  # 如果部分处理成功，返回True


# 保存中间结果（用于调试）
def save_intermediate_results():
    try:
        with open("./results/intermediate_stats.json", "w") as f:
            json.dump(stats, f, indent=2)
        print("✅ Intermediate results saved.")
    except Exception as e:
        print(f"❌ Error saving intermediate results: {e}")

# 主评估循环
try:
    # 使用range遍历索引，避免将整个数据集加载到内存
    for idx in tqdm(range(start_index, len(ds)), desc="Evaluating", ncols=100, initial=start_index, total=len(ds)):
        example = ds[idx]
        distortion_type = example['distortion_type']
        
        if distortion_type == 'S':
            processed = evaluate_single_distortion(example, idx)
        else:
            processed = evaluate_multi_distortion(example, idx)
        
        # 每10个样本保存一次检查点
        if idx % 10 == 0:
            save_checkpoint(idx, stats)
        
        # 每50个样本打印一次进度
        if idx % 50 == 0:
            print("\n===== Progress Report =====")
            if stats['single']['total']['count'] > 0:
                single_acc = stats['single']['total']['correct'] / stats['single']['total']['count']
                print(f"Current Single Distortion Accuracy: {single_acc:.4f} ({stats['single']['total']['correct']}/{stats['single']['total']['count']})")
            if stats['multi']['total']['count'] > 0:
                multi_acc = stats['multi']['total']['correct'] / stats['multi']['total']['count']
                print(f"Current Multi Distortion Accuracy: {multi_acc:.4f} ({stats['multi']['total']['correct']}/{stats['multi']['total']['count']})")
            
            # 保存中间结果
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
single_weighted = {
    'lighting': calculate_weighted_accuracy(stats['single']['lighting']),
    'defocus': calculate_weighted_accuracy(stats['single']['defocus']),
    'total': stats['single']['total']['correct'] / stats['single']['total']['count'] if stats['single']['total']['count'] > 0 else 0
}

multi_weighted = {
    'lighting': calculate_weighted_accuracy(stats['multi']['lighting']),
    'defocus': calculate_weighted_accuracy(stats['multi']['defocus']),
    'total': stats['multi']['total']['correct'] / stats['multi']['total']['count'] if stats['multi']['total']['count'] > 0 else 0
}

# 保存最终结果
try:
    os.makedirs("./results", exist_ok=True)
    
    with open(RESULTS_FILE, "w") as f:
        # 单一失真结果
        f.write("=== Single Distortion Results ===\n")
        f.write(f"Total Samples: {stats['single']['total']['count']}\n")
        f.write(f"Total Correct: {stats['single']['total']['correct']}\n")
        f.write(f"Simple Accuracy: {stats['single']['total']['correct']/stats['single']['total']['count']:.4f}\n")
        f.write(f"Lighting Weighted Accuracy: {single_weighted['lighting']:.4f}\n")
        f.write(f"Defocus Weighted Accuracy: {single_weighted['defocus']:.4f}\n\n")
        
        f.write("Lighting Accuracy:\n")
        for lighting in ['3','4','5']:
            if stats['single']['lighting'][lighting]['count'] > 0:
                acc = stats['single']['lighting'][lighting]['correct'] / stats['single']['lighting'][lighting]['count']
                f.write(f"  Lighting {lighting}: {acc:.4f} ({stats['single']['lighting'][lighting]['correct']}/{stats['single']['lighting'][lighting]['count']})\n")
        if stats['single']['lighting']['total']['count'] > 0:
            acc = stats['single']['lighting']['total']['correct'] / stats['single']['lighting']['total']['count']
            f.write(f"  Total Lighting: {acc:.4f} ({stats['single']['lighting']['total']['correct']}/{stats['single']['lighting']['total']['count']})\n")
        
        f.write("\nDefocus Accuracy:\n")
        for blur in ['Ob1','Ob2','Ob3','Ob4','Ob820','Ob830','Ob840','Ob940','Ob910','Ob930']:
            if stats['single']['defocus'][blur]['count'] > 0:
                acc = stats['single']['defocus'][blur]['correct'] / stats['single']['defocus'][blur]['count']
                f.write(f"  {blur}: {acc:.4f} ({stats['single']['defocus'][blur]['correct']}/{stats['single']['defocus'][blur]['count']})\n")
        if stats['single']['defocus']['total']['count'] > 0:
            acc = stats['single']['defocus']['total']['correct'] / stats['single']['defocus']['total']['count']
            f.write(f"  Total Defocus: {acc:.4f} ({stats['single']['defocus']['total']['correct']}/{stats['single']['defocus']['total']['count']})\n")
        
        # 多重失真结果
        f.write("\n=== Multi Distortion Results ===\n")
        f.write(f"Total Samples: {stats['multi']['total']['count']}\n")
        f.write(f"Total Correct: {stats['multi']['total']['correct']}\n")
        f.write(f"Simple Accuracy: {stats['multi']['total']['correct']/stats['multi']['total']['count']:.4f}\n")
        f.write(f"Lighting Weighted Accuracy: {multi_weighted['lighting']:.4f}\n")
        f.write(f"Defocus Weighted Accuracy: {multi_weighted['defocus']:.4f}\n\n")
        
        f.write("Lighting Accuracy:\n")
        for lighting in ['2','3','4']:
            if stats['multi']['lighting'][lighting]['count'] > 0:
                acc = stats['multi']['lighting'][lighting]['correct'] / stats['multi']['lighting'][lighting]['count']
                f.write(f"  Lighting {lighting}: {acc:.4f} ({stats['multi']['lighting'][lighting]['correct']}/{stats['multi']['lighting'][lighting]['count']})\n")
        if stats['multi']['lighting']['total']['count'] > 0:
            acc = stats['multi']['lighting']['total']['correct'] / stats['multi']['lighting']['total']['count']
            f.write(f"  Total Lighting: {acc:.4f} ({stats['multi']['lighting']['total']['correct']}/{stats['multi']['lighting']['total']['count']})\n")
        
        f.write("\nDefocus Accuracy:\n")
        for blur in ['Ob1','Ob2','Ob820','Ob930','Ob940']:
            if stats['multi']['defocus'][blur]['count'] > 0:
                acc = stats['multi']['defocus'][blur]['correct'] / stats['multi']['defocus'][blur]['count']
                f.write(f"  {blur}: {acc:.4f} ({stats['multi']['defocus'][blur]['correct']}/{stats['multi']['defocus'][blur]['count']})\n")
        if stats['multi']['defocus']['total']['count'] > 0:
            acc = stats['multi']['defocus']['total']['correct'] / stats['multi']['defocus']['total']['count']
            f.write(f"  Total Defocus: {acc:.4f} ({stats['multi']['defocus']['total']['correct']}/{stats['multi']['defocus']['total']['count']})\n")
    
    print(f"\nEvaluation completed. Results saved to {RESULTS_FILE}")
    print("Final Results:")
    print(f"Single Distortion Accuracy: {stats['single']['total']['correct']/stats['single']['total']['count']:.4f}")
    print(f"Single Lighting Weighted Accuracy: {single_weighted['lighting']:.4f}")
    print(f"Single Defocus Weighted Accuracy: {single_weighted['defocus']:.4f}")
    print(f"Multi Distortion Accuracy: {stats['multi']['total']['correct']/stats['multi']['total']['count']:.4f}")
    print(f"Multi Lighting Weighted Accuracy: {multi_weighted['lighting']:.4f}")
    print(f"Multi Defocus Weighted Accuracy: {multi_weighted['defocus']:.4f}")
    
except Exception as e:
    print(f"❌ Error saving final results: {e}")
    # 即使保存最终结果失败，也尝试保存中间结果
    save_intermediate_results()
    print("Intermediate results saved. Please check the error.")