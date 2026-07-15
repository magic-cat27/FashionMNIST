import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset
from torchvision import datasets, transforms
import random

######################### Data Preprocessing ###########################
class TranslatedFashionMNIST(Dataset):
    def __init__(self,root_dir='./data',train=True,canvas_size=64,is_random=False,seed=42,transform=None):
        self.original = datasets.FashionMNIST(
            root=root_dir,train=train,download=False,transform=transforms.ToTensor()
        )
        self.canvas_size = canvas_size
        self.img_size = 28
        self.gap = canvas_size - 28
        self.is_random = is_random
        self.transform = transform

        N = len(self.original)
        if is_random:
            rng = np.random.RandomState(seed)
            self.positions = torch.tensor(
                [(rng.randint(0,self.gap+1), rng.randint(0,self.gap+1)) for _ in range(N)],
                dtype=torch.long
            )
        else:
            start = self.gap // 2
            self.positions = torch.full((N,2), start, dtype=torch.long)
    
    def __len__(self):
        return len(self.original)

    def __getitem__(self, idx):
        img, label = self.original[idx]
        y, x = self.positions[idx]

        canvas = torch.ones(1, self.canvas_size, self.canvas_size)
        canvas[0, y:y+self.img_size, x:x+self.img_size] = img[0]

        if self.transform:
            canvas = self.transform(canvas)

        return canvas, label
    
######################### Model Architecture ###########################
# Without Canvas
class MNISTCNN(nn.Module):
    def __init__(self):
        super(MNISTCNN, self).__init__()

        # Convolution Module
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)  # 1 feature -> 32 features
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1) # 32 features -> 64 features

        # Pool Module
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) # reduce the size by half

        # Linear Classifiers
        self.fc1 = nn.Linear(64*7*7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) # (batch,1,28,28) -> (batch,32,14,14)
        x = self.pool(F.relu(self.conv2(x))) # (batch,32,14,14)-> (batch,64,7,7)
        x = x.view(-1, 64*7*7)               # (batch,64,7,7)  -> (batch,64*7*7)
        x = F.relu(self.fc1(x))              # (batch,64*7*7)  -> (batch,128)
        x = self.fc2(x)                      # (batch,128)     -> (batch,10)

        return x

# With Canvas
class Fashion_MNISTCNN(nn.Module):
    def __init__(self):
        super(Fashion_MNISTCNN, self).__init__()

        # Convolution Module
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)  # 1 feature -> 32 features
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1) # 32 features -> 64 features
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1) # 64 features -> 128 features

        # Pool Module
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) # reduce the size by half

        # Linear Classifiers
        self.fc1 = nn.Linear(128*8*8, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) # (batch,1,64,64) -> (batch,32,32,32)
        x = self.pool(F.relu(self.conv2(x))) # (batch,32,32,32)-> (batch,64,16,16)
        x = self.pool(F.relu(self.conv3(x))) # (batch,64,16,16)-> (batch,128,8,8)
        x = x.view(-1, 128*8*8)              # (batch,128,8,8)  -> (batch,128*8*8)
        x = F.relu(self.fc1(x))              # (batch,128*8*8)  -> (batch,256)
        x = self.fc2(x)                      # (batch,256)     -> (batch,10)

        return x

class Fashion_MNISTViT(nn.Module):
    def __init__(self):
        super(Fashion_MNISTViT, self).__init__()

        self.patch_embed = nn.Conv2d(in_channels=1,out_channels=128,kernel_size=8,stride=8)
        self.cls_token = nn.Parameter(torch.zeros(1,1,128))
        self.pos_embed = nn.Parameter(torch.randn(1,65,128)*0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=512,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer,num_layers=4)

        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128,10)

    def forward(self,x):
        B = x.shape[0]
        x = self.patch_embed(x)                     # (B,1,64,64) -> (B,128,8,8)
        x = x.flatten(2).transpose(1,2)             # (B,128,8,8) -> (B,64,128)
        cls_tokens = self.cls_token.expand(B,-1,-1) # (B,1,128)
        x = torch.cat([cls_tokens,x],dim=1)         # (B,1,128) + (B,64,128) -> (B,65,128)
        x = x + self.pos_embed                      # Position Embedding
        x = self.transformer(x)                     # Attention
        x = self.norm(x[:,0])                       # CLS token -> (B,128)
        x = self.head(x)                            # (B,128) -> (B,10)
        return x

class Fashion_MNISTViT_Position(nn.Module):
    def __init__(self):
        super(Fashion_MNISTViT_Position, self).__init__()

        self.patch_embed = nn.Conv2d(in_channels=1, out_channels=128, kernel_size=8, stride=8)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 128))

        # pos(row, col) = x_col + y_row
        self.pos_embed_x = nn.Parameter(torch.randn(8, 128) * 0.02)   # column 0~7
        self.pos_embed_y = nn.Parameter(torch.randn(8, 128) * 0.02)   # row 0~7
        self.register_buffer('row_ids', torch.arange(8).repeat_interleave(8))  # [0,0,...,1,1,...,7,7]
        self.register_buffer('col_ids', torch.arange(8).repeat(8))             # [0,1,...,7,...,0,1,...,7]

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=512,
            activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                              # (B,128,8,8)
        x = x.flatten(2).transpose(1, 2)                     # (B,64,128)

        # 2D Position Encoding
        patch_pos = self.pos_embed_y[self.row_ids] + \
                    self.pos_embed_x[self.col_ids]           # (64, 128)  
        pos_embed = torch.cat([
            torch.zeros(1, 128, device=x.device),            # CLS → 0
            patch_pos                                        # 64 个 patch
        ], dim=0).unsqueeze(0)                               # (1, 65, 128)

        cls_tokens = self.cls_token.expand(B, -1, -1)        # (B,1,128)
        x = torch.cat([cls_tokens, x], dim=1)                # (B,65,128)
        x = x + pos_embed
        x = self.transformer(x)
        x = self.norm(x[:, 0])
        x = self.head(x)
        return x


        
######################### Model Training & Evaluation ###########################

def train_one_epoch(model, device, train_loader, optimizer, criterion, epoch):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # Five Step Pipeline
        optimizer.zero_grad()            # Initialize gradient to zero
        outputs = model(images)          # forward()
        loss = criterion(outputs,labels) # loss computation
        loss.backward()                  # backward()
        optimizer.step()                 # Optimization

        # Recording
        running_loss += loss.item()
        pred = outputs.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)

        if batch_idx % 200 == 0:
            print(f"Train Epoch: {epoch} [{batch_idx * len(images)}/{len(train_loader.dataset)} "
                  f"({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}")
            
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    print(f"--> Epoch {epoch} Done! Average Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")
    return epoch_loss, epoch_acc

def evaluate(model,device,loader,criterion):
    # Shift to Evaluation Mode
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    # Close Gradient Computation
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs,labels)

            total_loss += loss.item() * images.size(0)
            pred = outputs.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy
    