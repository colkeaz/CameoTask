import os
import json
import math
# pyrefly: ignore [missing-import]
import numpy as np
from collections import Counter
from zipfile import ZipFile
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from datasets import load_dataset
from huggingface_hub import hf_hub_download

# ==============================================================================
# 1. DATA PIPELINE
# ==============================================================================

class SimpleTokenizer:
    """A basic whitespace/word-level tokenizer from scratch."""
    def __init__(self, vocab_size=5000, unk_token="<UNK>", pad_token="<PAD>"):
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.pad_token = pad_token
        self.word2idx = {self.pad_token: 0, self.unk_token: 1}
        self.idx2word = {0: self.pad_token, 1: self.unk_token}
        self.is_fit = False

    def fit(self, texts):
        word_counts = Counter()
        for text in texts:
            words = text.lower().replace(".", " ").replace(",", " ").replace("?", " ").split()
            word_counts.update(words)
        
        # Keep most common words up to vocab_size
        most_common = word_counts.most_common(self.vocab_size - 2)
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        self.is_fit = True
        
    def encode(self, text, max_len=32):
        if not self.is_fit:
            raise ValueError("Tokenizer must be fitted on text first.")
        words = text.lower().replace(".", " ").replace(",", " ").replace("?", " ").split()
        tokens = [self.word2idx.get(w, self.word2idx[self.unk_token]) for w in words]
        
        # Truncate or Pad
        if len(tokens) > max_len:
            tokens = tokens[:max_len]
        else:
            tokens = tokens + [self.word2idx[self.pad_token]] * (max_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)

class CAMEODataset(Dataset):
    """
    PyTorch Dataset for the CAMEO Composed Image Retrieval dataset.
    Extracts (Reference Image, Text Query, Target Image) triplets.
    """
    def __init__(self, hf_repo="allietran/CAMEO", split="test", extract_path="./images", transform=None, tokenizer=None, max_seq_len=32):
        self.extract_path = extract_path
        self.transform = transform or transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Download and extract if not present
        if not os.path.exists(self.extract_path):
            print("Downloading and extracting images...")
            zip_path = hf_hub_download(repo_id=hf_repo, filename="images.zip", repo_type="dataset")
            with ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.extract_path)
                
        # Load datasets
        print("Loading HF dataset...")
        self.products = load_dataset(hf_repo, "products", split=split)
        
        # Create a mapping for quick product_id to image lookup from the products list
        self.product_to_image = {}
        for item in self.products:
            self.product_to_image[item["product_id"]] = item["image_path"]

        # Load queries from local JSON (as the HF reviews split has a different schema)
        queries_path = "final_questions_CAMEO.json"
        if os.path.exists(queries_path):
            with open(queries_path, "r", encoding="utf-8") as f:
                self.queries_data = json.load(f)
            # The JSON is typically a dict of { "CIR-0": {...}, ... }
            self.queries = list(self.queries_data.values())
        else:
            print("Could not find final_questions_CAMEO.json. Using an empty list.")
            self.queries = []
        
        self.samples = []
        texts_for_vocab = []
        
        # Fallback target if answer is missing
        all_product_images = list(self.product_to_image.values())
        
        for i, q in enumerate(self.queries):
            if "image_path" in q and "question" in q:
                ref_img = q["image_path"]
                text = q["question"]
                
                # Use answer if it matches the schema provided in the prompt, otherwise mock it
                if "answer" in q and len(q["answer"]) > 0:
                    target_img = q["answer"][0]
                else:
                    # Mock target image from available products to allow training loop to run
                    target_img = all_product_images[i % len(all_product_images)] if all_product_images else ref_img
                    
                self.samples.append((ref_img, text, target_img))
                texts_for_vocab.append(text)
                
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        
        # Fit tokenizer if provided and not fitted
        if self.tokenizer is not None and not self.tokenizer.is_fit:
            print("Fitting tokenizer...")
            self.tokenizer.fit(texts_for_vocab)

    def __len__(self):
        return len(self.samples)

    def _load_image(self, rel_path):
        full_path = os.path.join(self.extract_path, rel_path)
        try:
            img = Image.open(full_path).convert("RGB")
        except:
            # Fallback black image if missing
            img = Image.new("RGB", (128, 128), (0, 0, 0))
        if self.transform:
            img = self.transform(img)
        return img

    def __getitem__(self, idx):
        ref_img_path, query_text, target_img_path = self.samples[idx]
        
        ref_img = self._load_image(ref_img_path)
        target_img = self._load_image(target_img_path)
        tokens = self.tokenizer.encode(query_text, max_len=self.max_seq_len)
        
        return ref_img, tokens, target_img


# ==============================================================================
# 2. MODEL ARCHITECTURE
# ==============================================================================

class BasicResBlock(nn.Module):
    """A basic Residual Block from scratch."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class MiniResNet(nn.Module):
    """A lightweight image encoder (Mini-ResNet) built from scratch."""
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, embedding_dim)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(BasicResBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicResBlock(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        # L2 Normalize
        return F.normalize(x, p=2, dim=-1)

class TextLSTMEncoder(nn.Module):
    """A standard Text Encoder using LSTM from scratch."""
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, out_dim=512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True)
        # Bidirectional gives 2*hidden_dim, project to out_dim
        self.fc = nn.Linear(hidden_dim * 2, out_dim)

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)
        output, (hn, cn) = self.lstm(embedded)
        # Concatenate final hidden states of both directions
        hidden = torch.cat((hn[-2,:,:], hn[-1,:,:]), dim=1)
        x = self.fc(hidden)
        # L2 Normalize
        return F.normalize(x, p=2, dim=-1)

class FusionMLP(nn.Module):
    """Fuses Image and Text embeddings into a single Composed query vector."""
    def __init__(self, input_dim=512, hidden_dim=1024, out_dim=512):
        super().__init__()
        # Concat Image and Text -> 2 * input_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, img_feat, text_feat):
        fused = torch.cat([img_feat, text_feat], dim=-1)
        out = self.mlp(fused)
        return F.normalize(out, p=2, dim=-1)

class CIRModel(nn.Module):
    """Complete Composed Image Retrieval Model."""
    def __init__(self, vocab_size, embed_dim=512):
        super().__init__()
        self.image_encoder = MiniResNet(embedding_dim=embed_dim)
        self.text_encoder = TextLSTMEncoder(vocab_size=vocab_size, out_dim=embed_dim)
        self.fusion = FusionMLP(input_dim=embed_dim, out_dim=embed_dim)

    def forward(self, ref_img, tokens, target_img=None):
        # Encode inputs
        ref_feat = self.image_encoder(ref_img)
        text_feat = self.text_encoder(tokens)
        
        # Compose
        composed_feat = self.fusion(ref_feat, text_feat)
        
        if target_img is not None:
            # In training, we also encode target images
            target_feat = self.image_encoder(target_img)
            return composed_feat, target_feat
        
        return composed_feat


# ==============================================================================
# 3. LOSS FUNCTION
# ==============================================================================

class InfoNCELoss(nn.Module):
    """
    Batch Contrastive Loss (InfoNCE) from scratch.
    Minimizes distance between composed query and target image, 
    maximizes distance from other target images in the batch.
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, composed_features, target_features):
        # Features should be L2 normalized
        # similarity shape: (batch_size, batch_size)
        logits = torch.matmul(composed_features, target_features.T) / self.temperature
        
        # The positive pairs are on the diagonal
        batch_size = logits.size(0)
        labels = torch.arange(batch_size, device=logits.device)
        
        # Calculate loss in both directions (symmetric)
        loss_c2t = self.cross_entropy(logits, labels)
        loss_t2c = self.cross_entropy(logits.T, labels)
        
        return (loss_c2t + loss_t2c) / 2


# ==============================================================================
# 4. EVALUATION
# ==============================================================================

def compute_dcg(relevances, k):
    """Compute Discounted Cumulative Gain (DCG) up to rank k."""
    relevances = np.asarray(relevances)[:k]
    # dcg = sum( rel_i / log2(i + 1) ) for i = 1 to k
    discounts = np.log2(np.arange(2, len(relevances) + 2))
    return np.sum(relevances / discounts)

def compute_ndcg(ranked_relevances, k):
    """Compute Normalized DCG up to rank k."""
    dcg = compute_dcg(ranked_relevances, k)
    # Ideal DCG: sorted by relevance descending
    ideal_relevances = sorted(ranked_relevances, reverse=True)
    idcg = compute_dcg(ideal_relevances, k)
    if idcg == 0:
        return 0.0
    return dcg / idcg

@torch.no_grad()
def evaluate(model, dataloader, device):
    """
    Evaluate the model on the validation/test set.
    For simplicity in this pipeline, we rank the targets within the batch pool.
    In a full evaluation, the pool would be the entire gallery.
    """
    model.eval()
    
    ndcg5_list = []
    ndcg10_list = []
    
    for ref_imgs, tokens, target_imgs in dataloader:
        ref_imgs, tokens, target_imgs = ref_imgs.to(device), tokens.to(device), target_imgs.to(device)
        
        # Extract features
        composed_feats, target_feats = model(ref_imgs, tokens, target_imgs)
        
        # Cosine similarity matrix (batch_size, batch_size)
        sim_matrix = torch.matmul(composed_feats, target_feats.T)
        
        batch_size = sim_matrix.size(0)
        for i in range(batch_size):
            # Sort indices by similarity descending
            scores = sim_matrix[i].cpu().numpy()
            ranked_indices = np.argsort(scores)[::-1]
            
            # Map to 3-point relevance scale (0, 1, 2)
            # We treat the exact target (i) as Relevance 2, others as Relevance 0.
            # If dataset provides semantic similarity, those would be 1.
            relevances = [2 if idx == i else 0 for idx in ranked_indices]
            
            ndcg5 = compute_ndcg(relevances, k=5)
            ndcg10 = compute_ndcg(relevances, k=10)
            
            ndcg5_list.append(ndcg5)
            ndcg10_list.append(ndcg10)
            
    print(f"Eval | nDCG@5: {np.mean(ndcg5_list):.4f} | nDCG@10: {np.mean(ndcg10_list):.4f}")
    return np.mean(ndcg5_list), np.mean(ndcg10_list)


# ==============================================================================
# 5. MAIN TRAINING LOOP
# ==============================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Setup Tokenizer
    tokenizer = SimpleTokenizer(vocab_size=3000)
    
    # Setup Dataset and DataLoader
    # Assuming 'test' split has our data based on user prompt. Use a small batch for demonstration.
    try:
        train_dataset = CAMEODataset(split="test", tokenizer=tokenizer)
        if len(train_dataset) == 0:
            print("Dataset appears empty or queries could not be parsed. Check schema.")
            return
            
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, drop_last=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Note: Ensure the dataset contains the 'reviews' split with the expected JSON structure.")
        return

    # Initialize Model
    model = CIRModel(vocab_size=tokenizer.vocab_size).to(device)
    
    # Optimizer & Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = InfoNCELoss(temperature=0.07)
    
    epochs = 5
    
    print("Starting Training...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_idx, (ref_imgs, tokens, target_imgs) in enumerate(train_loader):
            ref_imgs = ref_imgs.to(device)
            tokens = tokens.to(device)
            target_imgs = target_imgs.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            composed_feats, target_feats = model(ref_imgs, tokens, target_imgs)
            
            # Compute loss
            loss = criterion(composed_feats, target_feats)
            
            # Backprop
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] Batch [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}")
                
        avg_loss = total_loss / len(train_loader)
        print(f"--- Epoch {epoch+1} Completed | Average Loss: {avg_loss:.4f} ---")
        
        # Quick eval on the same set for demonstration
        evaluate(model, train_loader, device)

if __name__ == "__main__":
    main()
