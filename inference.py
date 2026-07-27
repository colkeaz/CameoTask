import os
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from train_experiments import BaselineModel, IntermediateModel, AdvancedModel, SimpleTokenizer, CAMEODataset
from datasets import load_dataset
import numpy as np

def load_best_model(model_path="best_model.pth", vocab_size=3000, device="cpu"):
    """
    Attempts to load the best_model.pth into one of the available architectures
    by trying to match the state_dict keys.
    """
    state_dict = torch.load(model_path, map_location=device)
    
    models = {
        "Baseline": BaselineModel(vocab_size),
        "Intermediate": IntermediateModel(vocab_size),
        "Advanced": AdvancedModel(vocab_size)
    }
    
    for name, model in models.items():
        try:
            model.load_state_dict(state_dict)
            print(f"Successfully loaded weights into {name} architecture.")
            model.to(device)
            model.eval()
            return model
        except Exception:
            pass
            
    raise RuntimeError("Could not match best_model.pth to any architecture!")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load Tokenizer & Model
    tokenizer = SimpleTokenizer(vocab_size=3000)
    dataset = CAMEODataset(tokenizer=tokenizer) # Loads queries and fits tokenizer
    
    if not os.path.exists("best_model.pth"):
        print("Warning: best_model.pth not found. Using untrained BaselineModel for demonstration.")
        model = BaselineModel(tokenizer.vocab_size).to(device)
        model.eval()
    else:
        model = load_best_model("best_model.pth", tokenizer.vocab_size, device)
    
    # 2. Database Pre-computation
    print("Pre-computing database embeddings...")
    # Get all unique product images from HuggingFace dataset
    print("Loading products gallery...")
    products = load_dataset("allietran/CAMEO", "products", split="test")

    # Build mappings: image_path (relative) -> product_id, and filename (basename) -> product_id
    image_path_to_product_id = {}
    filename_to_product_id = {}
    for item in products:
        img_path = item["image_path"]
        pid = item["product_id"]
        image_path_to_product_id[img_path] = pid
        filename_to_product_id[os.path.basename(img_path)] = pid

    gallery_images = list(set([item["image_path"] for item in products]))
    
    # We create a simple dataloader to batch process gallery images
    gallery_feats = []
    gallery_filenames = []
    
    with torch.no_grad():
        # Process in batches to avoid OOM
        batch_size = 32
        for i in tqdm(range(0, len(gallery_images), batch_size)):
            batch_filenames = gallery_images[i:i+batch_size]
            batch_imgs = torch.stack([dataset._load_image(f) for f in batch_filenames]).to(device)
            
            # Use image encoder
            feats = model.image_encoder(batch_imgs)
            
            # Since Baseline and Advanced return directly, but Intermediate returns sequence, 
            # we need a unified way. For simplicity, if feats has 3 dims, take first or mean.
            if len(feats.shape) == 3:
                feats = feats.mean(dim=1)
                
            feats = F.normalize(feats.view(feats.size(0), -1), p=2, dim=-1)
            
            gallery_feats.append(feats)
            gallery_filenames.extend(batch_filenames)
            
    gallery_feats = torch.cat(gallery_feats, dim=0) # Shape: (N, D)
    print(f"Successfully embedded {gallery_feats.size(0)} database images.")
    
    # 3. Load raw query metadata (for building structured output)
    queries_path = "final_questions_CAMEO.json"
    with open(queries_path, "r", encoding="utf-8") as f:
        queries_metadata = json.load(f)

    # 4. Query Forward Pass (CIR only — QA uses a separate pipeline)
    print("Processing queries...")
    results = {}
    
    with torch.no_grad():
        for query_id, q in dataset.queries_data.items():
            if "image_path" not in q or "question" not in q:
                continue

            # Use translated question if available, else fall back to original
            question_text = q.get("translated_question", q["question"])
            # Image path basename (just the filename, no subfolder prefix)
            image_basename = os.path.basename(q["image_path"])
            product_id_raw = q.get("product_id", "")
            # Convert product_id to int if numeric, else keep as string
            try:
                product_id = int(product_id_raw)
            except (ValueError, TypeError):
                product_id = product_id_raw

            if query_id.startswith("QA-"):
                # QA queries: image retrieval is not applicable.
                # Answer text and review IDs require a separate NLP/review-search pipeline.
                results[query_id] = {
                    "image_path": image_basename,
                    "product_id": product_id,
                    "question": question_text,
                    "answer": "",
                    "answer_review_id": []
                }
                continue

            # CIR queries: run composed image retrieval
            ref_img_path = q["image_path"]
            text = q["question"]
            
            ref_img = dataset._load_image(ref_img_path).unsqueeze(0).to(device)
            tokens = tokenizer.encode(text, max_len=32).unsqueeze(0).to(device)
            
            # Composed embedding shape: (1, D)
            composed_feat = model(ref_img, tokens) 
            
            # 5. Vectorized Ranking (Cosine Similarity via Matmul)
            similarities = torch.matmul(composed_feat, gallery_feats.T).squeeze(0) # Shape: (N,)
            
            # 6. Extraction (Top 10)
            topk_vals, topk_indices = torch.topk(similarities, k=10)
            
            top10_paths = [gallery_filenames[idx] for idx in topk_indices.cpu().numpy()]

            # Convert full relative paths -> basenames, and map to product IDs
            answer_filenames = [os.path.basename(p) for p in top10_paths]
            answer_product_ids = [
                image_path_to_product_id.get(p, filename_to_product_id.get(os.path.basename(p), -1))
                for p in top10_paths
            ]
            # Convert product IDs to int where possible
            converted_ids = []
            for pid in answer_product_ids:
                try:
                    converted_ids.append(int(pid))
                except (ValueError, TypeError):
                    converted_ids.append(pid)
            answer_product_ids = converted_ids

            results[query_id] = {
                "image_path": image_basename,
                "product_id": product_id,
                "question": question_text,
                "answer": answer_filenames,
                "answer_product_id": answer_product_ids
            }
            
    # 7. Export
    output_filename = "Fivepoint_CIR_Run1.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        
    print(f"Successfully generated competition submission: {output_filename}")

if __name__ == "__main__":
    main()
