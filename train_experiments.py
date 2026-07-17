import os
import json
import math
import numpy as np
from collections import Counter
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import wandb

# ==============================================================================
# DATA PIPELINE (Reused from Phase 0)
# ==============================================================================

class SimpleTokenizer:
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
        most_common = word_counts.most_common(self.vocab_size - 2)
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        self.is_fit = True
        
    def encode(self, text, max_len=32):
        words = text.lower().replace(".", " ").replace(",", " ").replace("?", " ").split()
        tokens = [self.word2idx.get(w, self.word2idx[self.unk_token]) for w in words]
        if len(tokens) > max_len:
            tokens = tokens[:max_len]
        else:
            tokens = tokens + [self.word2idx[self.pad_token]] * (max_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)

class CAMEODataset(Dataset):
    def __init__(self, extract_path="./images", transform=None, tokenizer=None, max_seq_len=32):
        self.extract_path = extract_path
        self.transform = transform or transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        queries_path = "final_questions_CAMEO.json"
        if os.path.exists(queries_path):
            with open(queries_path, "r", encoding="utf-8") as f:
                self.queries_data = json.load(f)
            self.queries = list(self.queries_data.values())
        else:
            self.queries = []
        
        self.samples = []
        texts_for_vocab = []
        for i, q in enumerate(self.queries):
            if "image_path" in q and "question" in q:
                ref_img = q["image_path"]
                text = q["question"]
                target_img = q["image_path"] # Fallback for now if answer is missing
                self.samples.append((ref_img, text, target_img))
                texts_for_vocab.append(text)
                
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        if self.tokenizer is not None and not self.tokenizer.is_fit:
            self.tokenizer.fit(texts_for_vocab)

    def __len__(self):
        return len(self.samples)

    def _load_image(self, rel_path):
        full_path = os.path.join(self.extract_path, rel_path)
        try:
            img = Image.open(full_path).convert("RGB")
        except:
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
# BASELINE: ResNet18 + LSTM + Cross-Attention
# ==============================================================================
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet18(nn.Module):
    def __init__(self):
        super(ResNet18, self).__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        return out.view(out.size(0), -1)

class BaselineModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=512):
        super().__init__()
        self.image_encoder = ResNet18()
        self.text_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.text_lstm = nn.LSTM(embed_dim, embed_dim//2, num_layers=2, batch_first=True, bidirectional=True)
        # Cross Attention: Q from image, K,V from text
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, batch_first=True)
        
    def forward(self, ref_img, tokens, target_img=None):
        img_feat = self.image_encoder(ref_img).unsqueeze(1) # (B, 1, D)
        text_emb = self.text_embedding(tokens)
        text_feat, _ = self.text_lstm(text_emb) # (B, S, D)
        
        composed_feat, _ = self.cross_attn(query=img_feat, key=text_feat, value=text_feat)
        composed_feat = composed_feat.squeeze(1)
        composed_feat = F.normalize(composed_feat, p=2, dim=-1)
        
        if target_img is not None:
            target_feat = self.image_encoder(target_img)
            return composed_feat, F.normalize(target_feat, p=2, dim=-1)
        return composed_feat

# ==============================================================================
# INTERMEDIATE: MobileNetV3 + GRU + Self-Attention
# ==============================================================================
class InvertedResidual(nn.Module):
    def __init__(self, inp, hidden_dim, oup, kernel_size, stride):
        super(InvertedResidual, self).__init__()
        self.use_res_connect = stride == 1 and inp == oup
        layers = []
        if inp != hidden_dim:
            layers.extend([nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False), nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True)])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, kernel_size//2, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup)
        ])
        self.conv = nn.Sequential(*layers)
    def forward(self, x):
        if self.use_res_connect: return x + self.conv(x)
        return self.conv(x)

class MiniMobileNetV3(nn.Module):
    def __init__(self):
        super(MiniMobileNetV3, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(inplace=True),
            InvertedResidual(16, 16, 16, 3, 1),
            InvertedResidual(16, 64, 24, 3, 2),
            InvertedResidual(24, 72, 24, 3, 1),
            InvertedResidual(24, 72, 40, 5, 2),
            InvertedResidual(40, 120, 40, 5, 1),
            InvertedResidual(40, 120, 40, 5, 1),
            InvertedResidual(40, 240, 80, 3, 2),
            InvertedResidual(80, 200, 80, 3, 1),
            InvertedResidual(80, 184, 80, 3, 1),
            InvertedResidual(80, 184, 80, 3, 1),
            InvertedResidual(80, 480, 112, 3, 1),
            InvertedResidual(112, 672, 112, 3, 1),
            InvertedResidual(112, 672, 160, 5, 2),
            InvertedResidual(160, 960, 160, 5, 1),
            InvertedResidual(160, 960, 160, 5, 1),
            nn.Conv2d(160, 960, 1, 1, 0, bias=False), nn.BatchNorm2d(960), nn.ReLU6(inplace=True)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(960, 512)
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x).view(x.size(0), -1)
        return self.fc(x)

class IntermediateModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=512):
        super().__init__()
        self.image_encoder = MiniMobileNetV3()
        self.text_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.text_gru = nn.GRU(embed_dim, embed_dim//2, num_layers=2, batch_first=True, bidirectional=True)
        # Self Attention over concat [IMG, TEXT_1, ..., TEXT_N]
        self.self_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=4, batch_first=True)
        
    def forward(self, ref_img, tokens, target_img=None):
        img_feat = self.image_encoder(ref_img).unsqueeze(1) # (B, 1, D)
        text_emb = self.text_embedding(tokens)
        text_feat, _ = self.text_gru(text_emb) # (B, S, D)
        
        # Concat
        seq = torch.cat([img_feat, text_feat], dim=1) # (B, S+1, D)
        attn_out, _ = self.self_attn(seq, seq, seq)
        
        # Take first token (IMG token enriched with text)
        composed_feat = attn_out[:, 0, :]
        composed_feat = F.normalize(composed_feat, p=2, dim=-1)
        
        if target_img is not None:
            target_feat = self.image_encoder(target_img)
            return composed_feat, F.normalize(target_feat, p=2, dim=-1)
        return composed_feat

# ==============================================================================
# ADVANCED: ViT + Transformer Encoder + MLP Projection
# ==============================================================================
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=128, patch_size=16, in_c=3, embed_dim=512):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        x = self.proj(x) # (B, E, H, W)
        return x.flatten(2).transpose(1,2) # (B, N, E)

class MiniViT(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        self.patch_embed = PatchEmbedding()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 64 + 1, embed_dim))
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=8, dim_feedforward=1024, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=4)
        
    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.transformer(x)
        return x[:, 0] # Return CLS token

class AdvancedModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=512):
        super().__init__()
        self.image_encoder = MiniViT(embed_dim)
        self.text_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=1024, batch_first=True)
        self.text_transformer = nn.TransformerEncoder(layer, num_layers=2)
        
        self.mlp_fusion = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*2),
            nn.GELU(),
            nn.Linear(embed_dim*2, embed_dim)
        )
        
    def forward(self, ref_img, tokens, target_img=None):
        img_feat = self.image_encoder(ref_img)
        
        text_emb = self.text_embedding(tokens)
        text_out = self.text_transformer(text_emb)
        text_feat = text_out.mean(dim=1) # simple mean pooling
        
        fused = torch.cat([img_feat, text_feat], dim=-1)
        composed_feat = self.mlp_fusion(fused)
        composed_feat = F.normalize(composed_feat, p=2, dim=-1)
        
        if target_img is not None:
            target_feat = self.image_encoder(target_img)
            return composed_feat, F.normalize(target_feat, p=2, dim=-1)
        return composed_feat


# ==============================================================================
# LOSS & EVAL
# ==============================================================================
class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.ce = nn.CrossEntropyLoss()
    def forward(self, composed, target):
        logits = torch.matmul(composed, target.T) / self.temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return (self.ce(logits, labels) + self.ce(logits.T, labels))/2

def compute_ndcg(relevances, k):
    relevances = np.asarray(relevances)[:k]
    discounts = np.log2(np.arange(2, len(relevances) + 2))
    dcg = np.sum(relevances / discounts)
    ideal = sorted(relevances, reverse=True)
    idcg = np.sum(ideal / discounts)
    return dcg / idcg if idcg > 0 else 0.0

@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    ndcg5_list, ndcg10_list = [], []
    for ref_imgs, tokens, target_imgs in dataloader:
        ref_imgs, tokens, target_imgs = ref_imgs.to(device), tokens.to(device), target_imgs.to(device)
        composed, target = model(ref_imgs, tokens, target_imgs)
        sim = torch.matmul(composed, target.T).cpu().numpy()
        for i in range(sim.shape[0]):
            ranked = np.argsort(sim[i])[::-1]
            rels = [2 if idx == i else 0 for idx in ranked]
            ndcg5_list.append(compute_ndcg(rels, 5))
            ndcg10_list.append(compute_ndcg(rels, 10))
    return np.mean(ndcg5_list), np.mean(ndcg10_list)

# ==============================================================================
# MAIN SCRIPT
# ==============================================================================
def train_model(model_name, model, dataloader, device, epochs=3):
    wandb.init(project="CAMEO-CIR", name=model_name, config={"epochs": epochs, "model": model_name})
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = InfoNCELoss()
    
    best_ndcg10 = 0.0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_idx, (ref_imgs, tokens, target_imgs) in enumerate(dataloader):
            ref_imgs, tokens, target_imgs = ref_imgs.to(device), tokens.to(device), target_imgs.to(device)
            optimizer.zero_grad()
            composed, target = model(ref_imgs, tokens, target_imgs)
            loss = criterion(composed, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            wandb.log({"train_loss": loss.item(), "lr": 1e-4, "step": epoch*len(dataloader)+batch_idx})
            
        ndcg5, ndcg10 = evaluate(model, dataloader, device)
        print(f"[{model_name}] Epoch {epoch+1} | Loss: {total_loss/len(dataloader):.4f} | nDCG@5: {ndcg5:.4f} | nDCG@10: {ndcg10:.4f}")
        wandb.log({"epoch": epoch+1, "val_ndcg5": ndcg5, "val_ndcg10": ndcg10})
        
        if ndcg10 >= best_ndcg10:
            best_ndcg10 = ndcg10
            path = f"best_{model_name}.pth"
            torch.save(model.state_dict(), path)
            
    # Log artifact
    artifact = wandb.Artifact(name=f"{model_name}_weights", type="model")
    artifact.add_file(f"best_{model_name}.pth")
    wandb.log_artifact(artifact)
    wandb.finish()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    tokenizer = SimpleTokenizer(vocab_size=3000)
    dataset = CAMEODataset(tokenizer=tokenizer)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, drop_last=True)
    
    models = {
        "Baseline": BaselineModel(tokenizer.vocab_size).to(device),
        "Intermediate": IntermediateModel(tokenizer.vocab_size).to(device),
        "Advanced": AdvancedModel(tokenizer.vocab_size).to(device)
    }
    
    for name, model in models.items():
        print(f"--- Training {name} ---")
        train_model(name, model, dataloader, device, epochs=3)

if __name__ == "__main__":
    main()
