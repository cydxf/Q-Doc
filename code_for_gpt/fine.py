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
client = OpenAI(api_key="") # 此处填入API KEY

# Create temporary folder
temp_dir = tempfile.mkdtemp()

# Checkpoint file path
CHECKPOINT_FILE = "checkpoint3.pkl"


# Load or initialize checkpoint
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'rb') as f:
            return pickle.load(f)
    return None


# Save checkpoint
def save_checkpoint(data):
    with open(CHECKPOINT_FILE, 'wb') as f:
        pickle.dump(data, f)


# Initialize data structures
def init_data_structures():
    # Single distortion accuracy tracking
    single_distortion_accuracy = {
        'lighting': {
            '1': {'good': 0, 'total': 0},
            '2': {'good': 0, 'total': 0},
            '3': {'bad': 0, 'total': 0},
            '4': {'middle': 0, 'total': 0},
            '5': {'middle': 0, 'total': 0},
            'total': {'correct': 0, 'total': 0}
        },
        'defocus': {
            'Ob1': {'good': 0, 'total': 0},
            'Ob2': {'middle': 0, 'total': 0},
            'Ob3': {'middle': 0, 'total': 0},
            'Ob4': {'bad': 0, 'total': 0},
            'Ob820': {'bad': 0, 'total': 0},
            'Ob830': {'middle': 0, 'total': 0},
            'Ob840': {'middle': 0, 'total': 0},
            'Ob940': {'bad': 0, 'total': 0},
            'Ob910': {'good': 0, 'total': 0},
            'Ob930': {'good': 0, 'total': 0},
            'total': {'correct': 0, 'total': 0}
        },
        'total': {'correct': 0, 'total': 0}
    }

    # Multi-distortion accuracy tracking
    multi_distortion_accuracy = {
        'lighting': {
            '2': {'good': 0, 'total': 0},
            '3': {'middle': 0, 'total': 0},
            '4': {'bad': 0, 'total': 0},
            'total': {'correct': 0, 'total': 0}
        },
        'defocus': {
            'None': {'good': 0, 'total': 0},
            'Ob1': {'middle': 0, 'total': 0},
            'Ob820': {'middle': 0, 'total': 0},
            'Ob930': {'middle': 0, 'total': 0},
            'Ob2': {'bad': 0, 'total': 0},
            'Ob940': {'bad': 0, 'total': 0},
            'total': {'correct': 0, 'total': 0}
        },
        'total': {'correct': 0, 'total': 0}
    }

    return single_distortion_accuracy, multi_distortion_accuracy


# Try loading checkpoint
checkpoint = load_checkpoint()
if checkpoint:
    single_distortion_accuracy = checkpoint['single_distortion_accuracy']
    multi_distortion_accuracy = checkpoint['multi_distortion_accuracy']
    processed_indices = set(checkpoint['processed_indices'])
    print(f"Loaded checkpoint. Resuming from {len(processed_indices)} processed samples.")
else:
    single_distortion_accuracy, multi_distortion_accuracy = init_data_structures()
    processed_indices = set()
    print("No checkpoint found. Starting from scratch.")

# Load dataset
ds = load_from_disk("D:\Downloads\smartdoc_qa_dataset")

# Define standard answers
SINGLE_LIGHTING_ANSWERS = {
    '1': 'good',
    '2': 'good',
    '3': 'bad',
    '4': 'middle',
    '5': 'middle'
}

SINGLE_DEFOCUS_ANSWERS = {
    'Ob1': 'good',
    'Ob2': 'middle',
    'Ob3': 'middle',
    'Ob4': 'bad',
    'Ob820': 'bad',
    'Ob830': 'middle',
    'Ob840': 'middle',
    'Ob940': 'bad',
    'Ob910': 'good',
    'Ob930': 'good'
}

MULTI_LIGHTING_ANSWERS = {
    '2': 'good',
    '3': 'middle',
    '4': 'bad'
}

MULTI_DEFOCUS_ANSWERS = {
    'None': 'good',
    'Ob1': 'middle',
    'Ob820': 'middle',
    'Ob930': 'middle',
    'Ob2': 'bad',
    'Ob940': 'bad'
}


# Function to get distortion types
def get_distortion_types(row):
    distortions = []
    if row['lighting'] in ['1', '2', '3', '4', '5']:
        distortions.append(('lighting', row['lighting']))
    if row['blur_type']:
        if row['blur_type'].startswith('Mb'):
            distortions.append(('motion_blur', row['blur_type']))
        elif row['blur_type'].startswith('Ob'):
            distortions.append(('defocus', row['blur_type']))
    return distortions


# Function to generate question based on distortion type
def generate_question(dist_type, dist_subtype, is_multi=False):
    if dist_type == 'lighting':
        if is_multi:
            prompt = ("Assess the lighting condition of this document image. "
                      "Choose one of the following levels: "
                      "'good' (slightly insufficient lighting), "
                      "'middle' (moderately insufficient lighting), "
                      "'bad' (severely insufficient lighting). "
                      "Respond with only one of these three words in lowercase.")
        else:
            prompt = ("Assess the lighting condition of this document image. "
                      "Choose one of the following levels: "
                      "'good' (adequate or slightly insufficient lighting), "
                      "'middle' (moderately insufficient lighting), "
                      "'bad' (severely insufficient lighting). "
                      "Respond with only one of these three words in lowercase.")
    elif dist_type == 'defocus':
        prompt = ("Assess the focus quality of this document image. "
                  "Choose one of the following levels: "
                  "'good' (sharp or slightly blurred), "
                  "'middle' (moderately blurred), "
                  "'bad' (severely blurred). "
                  "Respond with only one of these three words in lowercase.")

    if is_multi:
        if dist_type == 'lighting':
            correct_answer = MULTI_LIGHTING_ANSWERS.get(dist_subtype, '')
        else:  # defocus
            correct_answer = MULTI_DEFOCUS_ANSWERS.get(dist_subtype, '')
    else:
        if dist_type == 'lighting':
            correct_answer = SINGLE_LIGHTING_ANSWERS.get(dist_subtype, '')
        else:  # defocus
            correct_answer = SINGLE_DEFOCUS_ANSWERS.get(dist_subtype, '')

    return prompt, correct_answer


# Function to encode the image
def encode_image(image):
    temp_img_path = os.path.join(temp_dir, "temp_image.jpg")
    image.save(temp_img_path)
    with open(temp_img_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


# Calculate current accuracies
def calculate_accuracies(accuracy_dict):
    results = {}
    balanced_sum = 0
    total_weight = 0

    # Calculate raw accuracies
    for category, sub_dict in accuracy_dict.items():
        if category == 'total':
            if sub_dict['total'] > 0:
                results['total_accuracy'] = sub_dict['correct'] / sub_dict['total']
            continue

        results[category] = {}
        category_correct = 0
        category_total = 0
        category_weights = 0
        category_weighted_sum = 0

        for subcategory, stats in sub_dict.items():
            if subcategory == 'total':
                if stats['total'] > 0:
                    results[category]['total_accuracy'] = stats['correct'] / stats['total']
                continue

            if stats['total'] > 0:
                # Skip motion blur and Ob910/930 for balanced accuracy
                skip_for_balanced = (category == 'defocus' and subcategory in ['Ob910', 'Ob930'])

                # Calculate accuracy for this subcategory
                correct = sum(stats.values()) - stats['total']  # Sum all correct counts
                acc = correct / stats['total']
                results[category][subcategory] = acc

                category_correct += correct
                category_total += stats['total']

                if not skip_for_balanced:
                    weight = 1 / stats['total'] if stats['total'] > 0 else 0
                    category_weights += weight
                    category_weighted_sum += acc * weight

        if category_total > 0:
            results[category]['category_accuracy'] = category_correct / category_total
            if category_weights > 0:
                results[category]['balanced_accuracy'] = category_weighted_sum / category_weights

    # Calculate overall balanced accuracy
    balanced_sum = 0
    total_weight = 0

    for category, sub_dict in accuracy_dict.items():
        if category == 'total':
            continue

        category_weight = 0
        category_weighted_acc = 0

        for subcategory, stats in sub_dict.items():
            if subcategory == 'total':
                continue

            # Skip motion blur and Ob910/930 for balanced accuracy
            skip_for_balanced = (category == 'defocus' and subcategory in ['Ob910', 'Ob930'])

            if stats['total'] > 0 and not skip_for_balanced:
                correct = sum(stats.values()) - stats['total']  # Sum all correct counts
                acc = correct / stats['total']
                weight = 1 / stats['total']

                balanced_sum += acc * weight
                total_weight += weight

    if total_weight > 0:
        results['balanced_accuracy'] = balanced_sum / total_weight

    return results


# Save checkpoint data
def save_checkpoint_data(index):
    checkpoint_data = {
        'single_distortion_accuracy': single_distortion_accuracy,
        'multi_distortion_accuracy': multi_distortion_accuracy,
        'processed_indices': list(processed_indices)
    }
    save_checkpoint(checkpoint_data)
    print(f"\nCheckpoint saved at index {index}")


# Process dataset
for idx, example in enumerate(tqdm(ds, desc="Evaluating", ncols=100)):
    if idx in processed_indices:
        continue

    try:
        image = example['image']
        distortions = get_distortion_types(example)
        is_multi = example['distortion_type'] == 'M'

        # Skip motion blur cases
        has_motion_blur = any(d[0] == 'motion_blur' for d in distortions)
        if has_motion_blur:
            processed_indices.add(idx)
            continue

        if not is_multi:
            # Single distortion case
            if not distortions:  # No distortion, skip
                processed_indices.add(idx)
                continue

            dist_type, dist_subtype = distortions[0]

            # Skip if not lighting or defocus
            if dist_type not in ['lighting', 'defocus']:
                processed_indices.add(idx)
                continue

            # Skip Ob910 and Ob930 for defocus
            if dist_type == 'defocus' and dist_subtype in ['Ob910', 'Ob930']:
                processed_indices.add(idx)
                continue

            prompt, correct_answer = generate_question(dist_type, dist_subtype, is_multi=False)

            # Getting the Base64 string
            base64_image = encode_image(image)

            response = client.chat.completions.create(
                model="gpt-4o-2024-11-20",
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

            model_answer = response.choices[0].message.content.strip().lower()
            is_correct = model_answer == correct_answer

            # Update accuracy counters
            single_distortion_accuracy['total']['correct'] += is_correct
            single_distortion_accuracy['total']['total'] += 1

            single_distortion_accuracy[dist_type]['total']['correct'] += is_correct
            single_distortion_accuracy[dist_type]['total']['total'] += 1

            if is_correct:
                single_distortion_accuracy[dist_type][dist_subtype][correct_answer] += 1
            single_distortion_accuracy[dist_type][dist_subtype]['total'] += 1

            # Add to processed set
            processed_indices.add(idx)

            # Print current results
            print(f"\nIndex: {idx}")
            print(f"Distortion Type: {dist_type}")
            print(f"Distortion Subtype: {dist_subtype}")
            print(f"Prompt: {prompt}")
            print(f"Correct Answer: {correct_answer}")
            print(f"Model Answer: {model_answer}")
            print(f"Is Correct: {is_correct}")

        else:
            # Multi distortion case
            lighting_subtype = None
            defocus_subtype = 'None'  # Default if no defocus

            for dist_type, dist_subtype in distortions:
                if dist_type == 'lighting':
                    lighting_subtype = dist_subtype
                elif dist_type == 'defocus':
                    defocus_subtype = dist_subtype

            # Skip if no lighting distortion or lighting is 1 or 5 (not in multi standard answers)
            if not lighting_subtype or lighting_subtype not in ['2', '3', '4']:
                processed_indices.add(idx)
                continue

            # Skip if defocus is Ob910 or Ob930
            if defocus_subtype in ['Ob910', 'Ob930']:
                processed_indices.add(idx)
                continue

            # Process lighting question
            prompt, correct_answer = generate_question('lighting', lighting_subtype, is_multi=True)

            base64_image = encode_image(image)

            response = client.chat.completions.create(
                model="gpt-4o-2024-11-20",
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

            model_answer = response.choices[0].message.content.strip().lower()
            is_correct = model_answer == correct_answer

            # Update accuracy counters for lighting
            multi_distortion_accuracy['total']['correct'] += is_correct
            multi_distortion_accuracy['total']['total'] += 1

            multi_distortion_accuracy['lighting']['total']['correct'] += is_correct
            multi_distortion_accuracy['lighting']['total']['total'] += 1

            if is_correct:
                multi_distortion_accuracy['lighting'][lighting_subtype][correct_answer] += 1
            multi_distortion_accuracy['lighting'][lighting_subtype]['total'] += 1

            # Process defocus question
            prompt, correct_answer = generate_question('defocus', defocus_subtype, is_multi=True)

            response = client.chat.completions.create(
                model="gpt-4o-2024-11-20",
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

            model_answer = response.choices[0].message.content.strip().lower()
            is_correct = model_answer == correct_answer

            # Update accuracy counters for defocus
            multi_distortion_accuracy['total']['correct'] += is_correct
            multi_distortion_accuracy['total']['total'] += 1

            multi_distortion_accuracy['defocus']['total']['correct'] += is_correct
            multi_distortion_accuracy['defocus']['total']['total'] += 1

            if is_correct:
                multi_distortion_accuracy['defocus'][defocus_subtype][correct_answer] += 1
            multi_distortion_accuracy['defocus'][defocus_subtype]['total'] += 1

            # Add to processed set
            processed_indices.add(idx)

            # Print current results
            print(f"\nIndex: {idx}")
            print("Multi-distortion case - Lighting:")
            print(f"Lighting Subtype: {lighting_subtype}")
            print(f"Prompt: {prompt}")
            print(f"Correct Answer: {correct_answer}")
            print(f"Model Answer: {model_answer}")
            print(f"Is Correct: {is_correct}")

            print("\nMulti-distortion case - Defocus:")
            print(f"Defocus Subtype: {defocus_subtype}")
            print(f"Prompt: {prompt}")
            print(f"Correct Answer: {correct_answer}")
            print(f"Model Answer: {model_answer}")
            print(f"Is Correct: {is_correct}")

        # Calculate and print current accuracies
        if len(processed_indices) % 10 == 0:
            single_results = calculate_accuracies(single_distortion_accuracy)
            multi_results = calculate_accuracies(multi_distortion_accuracy)

            print("\nCurrent Single Distortion Accuracies:")
            print(f"Overall Accuracy: {single_results.get('total_accuracy', 0):.4f}")
            print(f"Balanced Accuracy: {single_results.get('balanced_accuracy', 0):.4f}")

            for category in ['lighting', 'defocus']:
                if category in single_results:
                    print(f"\n{category.capitalize()}:")
                    print(f"Category Accuracy: {single_results[category].get('category_accuracy', 0):.4f}")
                    print(f"Balanced Accuracy: {single_results[category].get('balanced_accuracy', 0):.4f}")
                    for subcat, acc in single_results[category].items():
                        if subcat not in ['category_accuracy', 'balanced_accuracy', 'total_accuracy']:
                            print(f"  {subcat}: {acc:.4f}")

            print("\nCurrent Multi Distortion Accuracies:")
            print(f"Overall Accuracy: {multi_results.get('total_accuracy', 0):.4f}")
            print(f"Balanced Accuracy: {multi_results.get('balanced_accuracy', 0):.4f}")

            for category in ['lighting', 'defocus']:
                if category in multi_results:
                    print(f"\n{category.capitalize()}:")
                    print(f"Category Accuracy: {multi_results[category].get('category_accuracy', 0):.4f}")
                    print(f"Balanced Accuracy: {multi_results[category].get('balanced_accuracy', 0):.4f}")
                    for subcat, acc in multi_results[category].items():
                        if subcat not in ['category_accuracy', 'balanced_accuracy', 'total_accuracy']:
                            print(f"  {subcat}: {acc:.4f}")

            # Save checkpoint
            save_checkpoint_data(idx)

    except Exception as e:
        print(f"\nError processing index {idx}: {str(e)}")
        save_checkpoint_data(idx)
        continue


# Save final results
def save_final_results(accuracy_dict, filename_prefix):
    results = calculate_accuracies(accuracy_dict)

    # Create results directory if it doesn't exist
    results_dir = "./results"
    os.makedirs(results_dir, exist_ok=True)

    with open(os.path.join(results_dir, f"{filename_prefix}_results.txt"), "w") as f:
        f.write(f"Overall Accuracy: {results.get('total_accuracy', 0):.4f}\n")
        f.write(f"Balanced Accuracy: {results.get('balanced_accuracy', 0):.4f}\n\n")

        for category in ['lighting', 'defocus']:
            if category in results:
                f.write(f"{category.capitalize()}:\n")
                f.write(f"Category Accuracy: {results[category].get('category_accuracy', 0):.4f}\n")
                f.write(f"Balanced Accuracy: {results[category].get('balanced_accuracy', 0):.4f}\n")
                for subcat, acc in results[category].items():
                    if subcat not in ['category_accuracy', 'balanced_accuracy', 'total_accuracy']:
                        f.write(f"  {subcat}: {acc:.4f}\n")
                f.write("\n")


# Save final results to files
save_final_results(single_distortion_accuracy, "single_distortion")
save_final_results(multi_distortion_accuracy, "multi_distortion")

# Clean up
shutil.rmtree(temp_dir)
if os.path.exists(CHECKPOINT_FILE):
    os.remove(CHECKPOINT_FILE)
    print("Checkpoint file removed after successful completion.")