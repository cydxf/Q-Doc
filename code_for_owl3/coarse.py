import torch
from transformers import AutoConfig, AutoModel
from tqdm import tqdm
from datasets import load_dataset, load_from_disk
import os
from PIL import Image
import pandas as pd
from transformers import AutoTokenizer, AutoProcessor

# Load dataset
ds = load_from_disk("/data/datasets/SmartDoc-QA/smartdoc_qa_dataset/")

model_path = '/data/models/mPLUG-Owl3-7B-241101'
config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
model = AutoModel.from_pretrained(model_path, attn_implementation='sdpa', torch_dtype=torch.half, trust_remote_code=True)
model.eval().cuda()

tokenizer = AutoTokenizer.from_pretrained(model_path)
processor = model.init_processor(tokenizer)

# 初始化结果存储
results = []

# 质量等级映射
quality_mapping = {
    'excellent': 5,
    'good': 4,
    'fair': 3,
    'poor': 2,
    'bad': 1
}

# 开始测试
for example in tqdm(ds, desc="Evaluating", ncols=100):
    image = example['image']
    average_acc = example['average_acc']  # 数据集中已有的质量评分
    
    # 设置提示词
    prompt = ("请评估这张文档图片的质量，着重关注文档内容的清晰度和可辨认程度。"
             "从以下五个等级中选择最合适的质量描述词：excellent、good、fair、poor、bad。"
             "请直接输出一个质量描述词，不要包含其他内容。")
    
    messages = [
        {"role": "user", "content": f"""<|image|>{prompt}"""},
        {"role": "assistant", "content": ""}
    ]

    inputs = processor(messages, images=[image], videos=None)
    inputs.to('cuda')
    inputs.update({
        'tokenizer': tokenizer,
        'max_new_tokens': 20,
        'decode_text': True,
    })

    # 生成回答
    g = model.generate(**inputs)
    model_answer = g[0] if isinstance(g, list) and len(g) > 0 else str(g)
    model_answer = model_answer.strip().lower()
    
    # 提取质量关键词
    quality_keyword = None
    for keyword in quality_mapping.keys():
        if keyword in model_answer:
            quality_keyword = keyword
            break
    
    # 如果没有匹配到关键词，尝试其他处理
    if quality_keyword is None:
        if "excel" in model_answer:
            quality_keyword = "excellent"
        elif "goo" in model_answer:
            quality_keyword = "good"
        elif "fai" in model_answer:
            quality_keyword = "fair"
        elif "poo" in model_answer:
            quality_keyword = "poor"
        elif "ba" in model_answer:
            quality_keyword = "bad"
        else:
            quality_keyword = "fair"  # 默认值
    
    # 获取质量分数
    quality_score = quality_mapping[quality_keyword]
    
    # 保存结果
    results.append({
        'average_acc': average_acc,
        'model_quality_keyword': quality_keyword,
        'model_quality_score': quality_score
    })
    
    # 实时输出
    print(f"\nImage ID: {example.get('image_id', 'N/A')}")
    print(f"Dataset Average Accuracy: {average_acc}")
    print(f"Model Quality Assessment: {quality_keyword} ({quality_score})")

# 保存结果为CSV和Excel
results_dir = "./results"
os.makedirs(results_dir, exist_ok=True)

# 转换为DataFrame
df = pd.DataFrame(results)

# 保存CSV
csv_path = os.path.join(results_dir, "quality_assessment_results.csv")
df.to_csv(csv_path, index=False)

# 保存Excel
excel_path = os.path.join(results_dir, "quality_assessment_results.xlsx")
df.to_excel(excel_path, index=False)

print(f"\nEvaluation completed. Results saved to:")
print(f"CSV: {csv_path}")
print(f"Excel: {excel_path}")

# 计算相关性等统计指标
if len(results) > 0:
    from scipy.stats import pearsonr, spearmanr
    
    # 将average_acc转换为数值
    try:
        avg_acc_values = [float(x) for x in df['average_acc']]
        model_scores = df['model_quality_score'].values
        
        pearson_corr, _ = pearsonr(avg_acc_values, model_scores)
        spearman_corr, _ = spearmanr(avg_acc_values, model_scores)
        
        print("\nStatistical Analysis:")
        print(f"Pearson Correlation: {pearson_corr:.4f}")
        print(f"Spearman Correlation: {spearman_corr:.4f}")
        
        # 保存统计结果
        with open(os.path.join(results_dir, "statistical_analysis.txt"), "w") as f:
            f.write(f"Pearson Correlation: {pearson_corr:.4f}\n")
            f.write(f"Spearman Correlation: {spearman_corr:.4f}\n")
    except Exception as e:
        print(f"Error calculating correlations: {e}")