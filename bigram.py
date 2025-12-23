import torch
import torch.nn as nn
from torch.nn import functional as F

#hyperparameters
batch_size = 64  #number of independent sequence that will be processed in parallel
block_size = 256   #maximum context length for predictions
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embed = 512
n_layer = 6
n_head = 8
dropout = 0.2
#-----------------------
torch.manual_seed(1335)

with open('new_poem.txt', 'r', encoding='utf-8')as f:
    text = f.read()

#all the unique characters and length of vocab
chars = sorted(list(set(text)))
vocab_size = len(chars)
#print(vocab_size)

#create a mapping
stoi = {char:idx for idx, char in enumerate(chars)}
itos = {idx:char for idx, char in enumerate(chars)}
encode = lambda s: [stoi[char] for char in s]
decode = lambda n: ''.join([itos[i] for i in n])

#train and test split
data = torch.tensor(encode(text), dtype=torch.long)  #first convert to tensor i.e. numbers
n = int(len(data)*0.9)
train_data = data[:n]
val_data = data[n:]

#data loading
def get_batch(split):
    data = train_data if split == 'train' else val_data
    #get random block_size tensor from the data 
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    #one head of a self-attention
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        
        #compute attention scores -> affinities
        wei = q @ k.transpose(-2, -1) * C**-0.5   # (B, T, C) @ (B, C, T)  -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))    # (B, T, T)
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        #weighted aggregation with value    
        v = self.value(x)
        out = wei @ v     # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out

class MultiHeadAttention(nn.Module):
    #multiple heads of self-attention
    
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])    
        self.proj = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)    
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)


class Block(nn.Module):

    def __init__(self, n_embed, n_head):
        super().__init__()
        head_size = n_embed // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ff = FeedForward()
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))    # addition for residual connection
        x = x + self.ff(self.ln2(x))    # apply layer norm before multi-head and feed forward
        return x

#simple bigram model
class BigramLanguageModel(nn.Module):
    
    def __init__(self):
        super().__init__()
        #each token directly reads up logist of next token from a lookup table
        self.token_embeddings = nn.Embedding(vocab_size, n_embed)  # (B, T, C)
        self.position_embeddings = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed, n_head=n_head) for _ in range(n_layer)] )
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)  # (B, T, vocab_size)

        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        #idx and target are both of shape (B, T)
        token_emb = self.token_embeddings(idx)  # (B, T, C)
        pos_emb = self.position_embeddings(torch.arange(T, device=device))  # (T, C)
        x = token_emb + pos_emb    # (B, T, C)
        x = self.blocks(x)
        x = self.ln_f(x)          # (B, T, C)
        logits = self.lm_head(x)    # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C) #convert into 2 dim for cross_entropy input matching
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss

    def generate(self, idx, max_tokens):
        for _ in range(max_tokens):
            #crop the idx to the last block_size token    
            idx_crop = idx[:, -block_size:]
            #get the prediction
            logits, loss = self(idx_crop)
            #let logits focus on only next time step 
            logits = logits[:, -1, :]
            #softmax to get probabilities
            probs = F.softmax(logits, dim=-1) #(B, C)
            #create sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            #add to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) #(B, T+1)
        return idx

"""
uncomment for trainig
-------------------
#load instance of the model
model = BigramLanguageModel().to(device)

#create a optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
"""

"""
training part uncomment if you want to train
-------------
for iter in range(max_iters + 1):

    #every once in a while evaluate the loss
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"Step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    #sample a batch of data
    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
"""

model = torch.load("transformer_model.pth", weights_only=False, map_location=device)

model.eval()

#context 
prompt_text = "She "
context = torch.tensor([encode(prompt_text)], dtype=torch.long, device=device)

#generate the sequence
#context = torch.zeros((1,1), dtype=torch.long, device=device)

#torch.save(model, "transformer_model.pth")
output = decode(model.generate(context, max_tokens=200)[0].tolist())
print(output)