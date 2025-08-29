import torch
from transformers import AutoConfig, AutoModel
from tqdm import tqdm
from datasets import load_dataset, load_from_disk
import os
from PIL import Image

from transformers import AutoTokenizer, AutoProcessor
from decord import VideoReader, cpu

# Load dataset
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")

model_path = '/data/models/mPLUG-Owl3-7B-241101'
config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
model = AutoModel.from_pretrained(model_path, attn_implementation='sdpa', torch_dtype=torch.half, trust_remote_code=True)
model.eval().cuda()

tokenizer = AutoTokenizer.from_pretrained(model_path)
processor = model.init_processor(tokenizer)

# Define answer mappings
lighting_answers_single = {
    '1': 'good',
    '2': 'good',
    '3': 'poor',
    '4': 'middle',
    '5': 'middle'
}

defocus_answers_single = {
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

lighting_answers_multi = {
    '2': 'good',
    '3': 'middle',
    '4': 'poor'
}

defocus_answers_multi = {
    'None': 'good',
    'Ob1': 'middle',
    'Ob820': 'middle',
    'Ob930': 'middle',
    'Ob2': 'poor',
    'Ob940': 'poor'
}

# Initialize statistics
single_stats = {
    'lighting': {
        'good': {'correct': 0, 'total': 0},
        'middle': {'correct': 0, 'total': 0},
        'poor': {'correct': 0, 'total': 0},
        'subtypes': {
            '1': {'correct': 0, 'total': 0},
            '2': {'correct': 0, 'total': 0},
            '3': {'correct': 0, 'total': 0},
            '4': {'correct': 0, 'total': 0},
            '5': {'correct': 0, 'total': 0}
        },
        'total': {'correct': 0, 'total': 0}
    },
    'defocus': {
        'good': {'correct': 0, 'total': 0},
        'middle': {'correct': 0, 'total': 0},
        'poor': {'correct': 0, 'total': 0},
        'subtypes': {
            'Ob1': {'correct': 0, 'total': 0},
            'Ob2': {'correct': 0, 'total': 0},
            'Ob3': {'correct': 0, 'total': 0},
            'Ob4': {'correct': 0, 'total': 0},
            'Ob820': {'correct': 0, 'total': 0},
            'Ob830': {'correct': 0, 'total': 0},
            'Ob840': {'correct': 0, 'total': 0},
            'Ob910': {'correct': 0, 'total': 0},
            'Ob930': {'correct': 0, 'total': 0},
            'Ob940': {'correct': 0, 'total': 0}
        },
        'total': {'correct': 0, 'total': 0}
    },
    'total': {'correct': 0, 'total': 0}
}

multi_stats = {
    'lighting': {
        'good': {'correct': 0, 'total': 0},
        'middle': {'correct': 0, 'total': 0},
        'poor': {'correct': 0, 'total': 0},
        'subtypes': {
            '2': {'correct': 0, 'total': 0},
            '3': {'correct': 0, 'total': 0},
            '4': {'correct': 0, 'total': 0}
        },
        'total': {'correct': 0, 'total': 0}
    },
    'defocus': {
        'good': {'correct': 0, 'total': 0},
        'middle': {'correct': 0, 'total': 0},
        'poor': {'correct': 0, 'total': 0},
        'subtypes': {
            'None': {'correct': 0, 'total': 0},
            'Ob1': {'correct': 0, 'total': 0},
            'Ob2': {'correct': 0, 'total': 0},
            'Ob820': {'correct': 0, 'total': 0},
            'Ob930': {'correct': 0, 'total': 0},
            'Ob940': {'correct': 0, 'total': 0}
        },
        'total': {'correct': 0, 'total': 0}
    },
    'total': {'correct': 0, 'total': 0}
}

def get_model_response(image, question):
    messages = [
        {"role": "user", "content": f"<|image|>{question}"},
        {"role": "assistant", "content": ""}
    ]
    
    inputs = processor(messages, images=[image], videos=None)
    inputs.to('cuda')
    inputs.update({
        'tokenizer': tokenizer,
        'max_new_tokens': 20,
        'decode_text': True,
    })
    
    g = model.generate(**inputs)
    model_answer = g[0] if isinstance(g, list) and len(g) > 0 else str(g)
    return model_answer.strip().lower()

def evaluate_single_distortion(image, lighting, blur_type):
    correct_lighting = None
    correct_defocus = None
    
    # Check if we should evaluate lighting
    if lighting in ['1', '2', '3', '4', '5']:
        correct_lighting = lighting_answers_single.get(lighting)
        question = ("Evaluate the lighting condition of this document image. "
                   "Is the lighting good (sufficient), middle (moderately insufficient), or poor (very insufficient)? "
                   "Please respond with only one of these three words: good, middle, or poor.")
        
        model_answer = get_model_response(image, question)
        is_correct = correct_lighting in model_answer
        
        # Update stats
        single_stats['lighting'][correct_lighting]['total'] += 1
        single_stats['lighting']['subtypes'][lighting]['total'] += 1
        single_stats['lighting']['total']['total'] += 1
        single_stats['total']['total'] += 1
        
        if is_correct:
            single_stats['lighting'][correct_lighting]['correct'] += 1
            single_stats['lighting']['subtypes'][lighting]['correct'] += 1
            single_stats['lighting']['total']['correct'] += 1
            single_stats['total']['correct'] += 1
        
        print(f"\nLighting Question: {question}")
        print(f"Correct Answer: {correct_lighting}")
        print(f"Model Answer: {model_answer}")
        print(f"Is Correct: {is_correct}")
    
    # Check if we should evaluate defocus
    if blur_type and blur_type.startswith('Ob'):
        correct_defocus = defocus_answers_single.get(blur_type)
        if correct_defocus:
            question = ("Evaluate the focus condition of this document image. "
                       "Is the focus good (sharp), middle (slightly blurred), or poor (very blurred)? "
                       "Please respond with only one of these three words: good, middle, or poor.")
            
            model_answer = get_model_response(image, question)
            is_correct = correct_defocus in model_answer
            
            # Update stats
            single_stats['defocus'][correct_defocus]['total'] += 1
            single_stats['defocus']['subtypes'][blur_type]['total'] += 1
            single_stats['defocus']['total']['total'] += 1
            single_stats['total']['total'] += 1
            
            if is_correct:
                single_stats['defocus'][correct_defocus]['correct'] += 1
                single_stats['defocus']['subtypes'][blur_type]['correct'] += 1
                single_stats['defocus']['total']['correct'] += 1
                single_stats['total']['correct'] += 1
            
            print(f"\nDefocus Question: {question}")
            print(f"Correct Answer: {correct_defocus}")
            print(f"Model Answer: {model_answer}")
            print(f"Is Correct: {is_correct}")

def evaluate_multi_distortion(image, lighting, blur_type):
    # Skip if motion blur is present
    if blur_type and blur_type.startswith('Mb'):
        return
    
    # Evaluate lighting if applicable
    if lighting in ['2', '3', '4']:
        correct_lighting = lighting_answers_multi.get(lighting)
        question = ("Evaluate the lighting condition of this document image with multiple distortions. "
                   "Is the lighting good (sufficient), middle (moderately insufficient), or poor (very insufficient)? "
                   "Please respond with only one of these three words: good, middle, or poor.")
        
        model_answer = get_model_response(image, question)
        is_correct = correct_lighting in model_answer
        
        # Update stats
        multi_stats['lighting'][correct_lighting]['total'] += 1
        multi_stats['lighting']['subtypes'][lighting]['total'] += 1
        multi_stats['lighting']['total']['total'] += 1
        multi_stats['total']['total'] += 1
        
        if is_correct:
            multi_stats['lighting'][correct_lighting]['correct'] += 1
            multi_stats['lighting']['subtypes'][lighting]['correct'] += 1
            multi_stats['lighting']['total']['correct'] += 1
            multi_stats['total']['correct'] += 1
        
        print(f"\nLighting Question (Multi): {question}")
        print(f"Correct Answer: {correct_lighting}")
        print(f"Model Answer: {model_answer}")
        print(f"Is Correct: {is_correct}")
    
    # Evaluate defocus if applicable
    current_blur = blur_type if (blur_type and blur_type.startswith('Ob')) else 'None'
    correct_defocus = defocus_answers_multi.get(current_blur)
    
    if correct_defocus:
        question = ("Evaluate the focus condition of this document image with multiple distortions. "
                   "Is the focus good (sharp), middle (slightly blurred), or poor (very blurred)? "
                   "Please respond with only one of these three words: good, middle, or poor.")
        
        model_answer = get_model_response(image, question)
        is_correct = correct_defocus in model_answer
        
        # Update stats
        multi_stats['defocus'][correct_defocus]['total'] += 1
        multi_stats['defocus']['subtypes'][current_blur]['total'] += 1
        multi_stats['defocus']['total']['total'] += 1
        multi_stats['total']['total'] += 1
        
        if is_correct:
            multi_stats['defocus'][correct_defocus]['correct'] += 1
            multi_stats['defocus']['subtypes'][current_blur]['correct'] += 1
            multi_stats['defocus']['total']['correct'] += 1
            multi_stats['total']['correct'] += 1
        
        print(f"\nDefocus Question (Multi): {question}")
        print(f"Correct Answer: {correct_defocus}")
        print(f"Model Answer: {model_answer}")
        print(f"Is Correct: {is_correct}")

def calculate_weighted_accuracy(stats_dict, category):
    total_weight = 0
    weighted_sum = 0
    
    for level in ['good', 'middle', 'poor']:
        if stats_dict[category][level]['total'] > 0:
            weight = 1 / stats_dict[category][level]['total']
            accuracy = stats_dict[category][level]['correct'] / stats_dict[category][level]['total']
            weighted_sum += weight * accuracy
            total_weight += weight
    
    return weighted_sum / total_weight if total_weight > 0 else 0

# Main evaluation loop
for example in tqdm(ds, desc="Evaluating", ncols=100):
    image = example['image']
    distortion_type = example['distortion_type']
    lighting = str(example['lighting'])
    blur_type = example['blur_type']
    
    if distortion_type == 'S':
        evaluate_single_distortion(image, lighting, blur_type)
    else:
        evaluate_multi_distortion(image, lighting, blur_type)
    
    # Print current accuracy stats
    if single_stats['total']['total'] > 0:
        single_acc = single_stats['total']['correct'] / single_stats['total']['total']
        print(f"\nCurrent Single Distortion Accuracy: {single_acc:.4f}")
        
        if single_stats['lighting']['total']['total'] > 0:
            lighting_acc = single_stats['lighting']['total']['correct'] / single_stats['lighting']['total']['total']
            print(f"  Lighting Accuracy: {lighting_acc:.4f}")
            
        if single_stats['defocus']['total']['total'] > 0:
            defocus_acc = single_stats['defocus']['total']['correct'] / single_stats['defocus']['total']['total']
            print(f"  Defocus Accuracy: {defocus_acc:.4f}")
    
    if multi_stats['total']['total'] > 0:
        multi_acc = multi_stats['total']['correct'] / multi_stats['total']['total']
        print(f"\nCurrent Multi Distortion Accuracy: {multi_acc:.4f}")
        
        if multi_stats['lighting']['total']['total'] > 0:
            lighting_acc = multi_stats['lighting']['total']['correct'] / multi_stats['lighting']['total']['total']
            print(f"  Lighting Accuracy: {lighting_acc:.4f}")
            
        if multi_stats['defocus']['total']['total'] > 0:
            defocus_acc = multi_stats['defocus']['total']['correct'] / multi_stats['defocus']['total']['total']
            print(f"  Defocus Accuracy: {defocus_acc:.4f}")

# Calculate weighted accuracies
single_lighting_weighted = calculate_weighted_accuracy(single_stats, 'lighting')
single_defocus_weighted = calculate_weighted_accuracy(single_stats, 'defocus')
single_total_weighted = (single_lighting_weighted + single_defocus_weighted) / 2 if (single_lighting_weighted + single_defocus_weighted) > 0 else 0

multi_lighting_weighted = calculate_weighted_accuracy(multi_stats, 'lighting')
multi_defocus_weighted = calculate_weighted_accuracy(multi_stats, 'defocus')
multi_total_weighted = (multi_lighting_weighted + multi_defocus_weighted) / 2 if (multi_lighting_weighted + multi_defocus_weighted) > 0 else 0

# Save results
results_dir = "./results"
os.makedirs(results_dir, exist_ok=True)

with open(os.path.join(results_dir, "distortion_level_results.txt"), "w") as f:
    # Single distortion results
    f.write("=== Single Distortion Results ===\n")
    f.write(f"Total Accuracy (Unbalanced): {single_stats['total']['correct']/single_stats['total']['total']:.4f}\n")
    f.write(f"Total Accuracy (Weighted): {single_total_weighted:.4f}\n\n")
    
    f.write("Lighting Accuracy:\n")
    for level in ['good', 'middle', 'poor']:
        if single_stats['lighting'][level]['total'] > 0:
            acc = single_stats['lighting'][level]['correct'] / single_stats['lighting'][level]['total']
            f.write(f"  {level}: {acc:.4f} ({single_stats['lighting'][level]['correct']}/{single_stats['lighting'][level]['total']})\n")
    
    f.write("\nLighting Subtypes:\n")
    for subtype in single_stats['lighting']['subtypes']:
        if single_stats['lighting']['subtypes'][subtype]['total'] > 0:
            acc = single_stats['lighting']['subtypes'][subtype]['correct'] / single_stats['lighting']['subtypes'][subtype]['total']
            f.write(f"  {subtype}: {acc:.4f} ({single_stats['lighting']['subtypes'][subtype]['correct']}/{single_stats['lighting']['subtypes'][subtype]['total']})\n")
    
    f.write("\nDefocus Accuracy:\n")
    for level in ['good', 'middle', 'poor']:
        if single_stats['defocus'][level]['total'] > 0:
            acc = single_stats['defocus'][level]['correct'] / single_stats['defocus'][level]['total']
            f.write(f"  {level}: {acc:.4f} ({single_stats['defocus'][level]['correct']}/{single_stats['defocus'][level]['total']})\n")
    
    f.write("\nDefocus Subtypes:\n")
    for subtype in single_stats['defocus']['subtypes']:
        if single_stats['defocus']['subtypes'][subtype]['total'] > 0:
            acc = single_stats['defocus']['subtypes'][subtype]['correct'] / single_stats['defocus']['subtypes'][subtype]['total']
            f.write(f"  {subtype}: {acc:.4f} ({single_stats['defocus']['subtypes'][subtype]['correct']}/{single_stats['defocus']['subtypes'][subtype]['total']})\n")
    
    # Multi distortion results
    f.write("\n=== Multi Distortion Results ===\n")
    f.write(f"Total Accuracy (Unbalanced): {multi_stats['total']['correct']/multi_stats['total']['total']:.4f}\n")
    f.write(f"Total Accuracy (Weighted): {multi_total_weighted:.4f}\n\n")
    
    f.write("Lighting Accuracy:\n")
    for level in ['good', 'middle', 'poor']:
        if multi_stats['lighting'][level]['total'] > 0:
            acc = multi_stats['lighting'][level]['correct'] / multi_stats['lighting'][level]['total']
            f.write(f"  {level}: {acc:.4f} ({multi_stats['lighting'][level]['correct']}/{multi_stats['lighting'][level]['total']})\n")
    
    f.write("\nLighting Subtypes:\n")
    for subtype in multi_stats['lighting']['subtypes']:
        if multi_stats['lighting']['subtypes'][subtype]['total'] > 0:
            acc = multi_stats['lighting']['subtypes'][subtype]['correct'] / multi_stats['lighting']['subtypes'][subtype]['total']
            f.write(f"  {subtype}: {acc:.4f} ({multi_stats['lighting']['subtypes'][subtype]['correct']}/{multi_stats['lighting']['subtypes'][subtype]['total']})\n")
    
    f.write("\nDefocus Accuracy:\n")
    for level in ['good', 'middle', 'poor']:
        if multi_stats['defocus'][level]['total'] > 0:
            acc = multi_stats['defocus'][level]['correct'] / multi_stats['defocus'][level]['total']
            f.write(f"  {level}: {acc:.4f} ({multi_stats['defocus'][level]['correct']}/{multi_stats['defocus'][level]['total']})\n")
    
    f.write("\nDefocus Subtypes:\n")
    for subtype in multi_stats['defocus']['subtypes']:
        if multi_stats['defocus']['subtypes'][subtype]['total'] > 0:
            acc = multi_stats['defocus']['subtypes'][subtype]['correct'] / multi_stats['defocus']['subtypes'][subtype]['total']
            f.write(f"  {subtype}: {acc:.4f} ({multi_stats['defocus']['subtypes'][subtype]['correct']}/{multi_stats['defocus']['subtypes'][subtype]['total']})\n")

print("Evaluation completed. Results saved to ./results/distortion_level_results.txt")