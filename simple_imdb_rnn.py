import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
import re
import os

# 设置超参数（简化版）
BATCH_SIZE = 32
EMBEDDING_DIM = 50
HIDDEN_DIM = 128
NUM_LAYERS = 1
OUTPUT_DIM = 2
DROPOUT = 0.3
LEARNING_RATE = 1e-3
N_EPOCHS = 5
MAX_VOCAB_SIZE = 10000
MAX_SEQ_LEN = 200

# 简单的tokenizer
def simple_tokenizer(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    return text.split()[:MAX_SEQ_LEN]

# 示例数据（简化版，直接定义一些样例数据）
def load_sample_data():
    # 正面评论
    pos_samples = [
        "This movie is amazing and fantastic!",
        "I loved every minute of this film.",
        "Great acting and wonderful story.",
        "Highly recommended, excellent movie.",
        "Best film I have seen this year!",
        "Wonderful performance, loved it!",
        "Amazing cinematography and great direction.",
        "Beautiful story with excellent actors.",
        "Perfect movie, highly enjoyable.",
        "Excellent film, must watch!",
        "Loved the plot and characters.",
        "Outstanding movie, highly entertaining.",
        "Brilliant performance by all actors.",
        "Fantastic story and great cast.",
        "Incredible film, very moving.",
        "Superb acting and amazing direction.",
        "Wonderful movie, highly recommend.",
        "Great story and excellent production.",
        "Amazing film with great message.",
        "Beautifully made, loved every moment."
    ]
    
    # 负面评论
    neg_samples = [
        "Terrible movie, waste of time.",
        "Awful film, did not enjoy at all.",
        "Bad acting and boring story.",
        "Disappointing movie, not worth watching.",
        "Horrible film, very disappointing.",
        "Poorly made, bad script.",
        "Terrible acting and boring plot.",
        "Awful movie, hated it.",
        "Bad film, waste of money.",
        "Disgusting movie, very bad.",
        "Horrible story and bad acting.",
        "Poor production and boring direction.",
        "Terrible film, not recommended.",
        "Awful performance by all actors.",
        "Bad movie with terrible script.",
        "Horrible experience, very disappointing.",
        "Poorly directed and badly acted.",
        "Terrible plot and boring characters.",
        "Bad film, did not like it at all.",
        "Awful movie, regret watching."
    ]
    
    train_data = [(text, 1) for text in pos_samples[:15]] + [(text, 0) for text in neg_samples[:15]]
    test_data = [(text, 1) for text in pos_samples[15:]] + [(text, 0) for text in neg_samples[15:]]
    
    return train_data, test_data

# 构建词汇表
def build_vocab(data, max_size=MAX_VOCAB_SIZE):
    word_counts = {}
    for text, _ in data:
        tokens = simple_tokenizer(text)
        for token in tokens:
            word_counts[token] = word_counts.get(token, 0) + 1
    
    sorted_words = sorted(word_counts.items(), key=lambda x: -x[1])
    vocab = {'<unk>': 0, '<pad>': 1}
    for word, _ in sorted_words[:max_size-2]:
        vocab[word] = len(vocab)
    
    return vocab

# 文本转索引
def text_to_indices(text, vocab):
    tokens = simple_tokenizer(text)
    indices = []
    for token in tokens:
        indices.append(vocab.get(token, vocab['<unk>']))
    while len(indices) < MAX_SEQ_LEN:
        indices.append(vocab['<pad>'])
    return indices[:MAX_SEQ_LEN]

# 创建数据加载器
def create_dataloader(data, vocab, batch_size=BATCH_SIZE):
    texts = []
    labels = []
    
    for text, label in data:
        texts.append(text_to_indices(text, vocab))
        labels.append(label)
    
    texts = torch.LongTensor(texts)
    labels = torch.LongTensor(labels)
    
    dataset = torch.utils.data.TensorDataset(texts, labels)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    return dataloader

# 定义RNN模型
class RNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers, 
                          bidirectional=True, dropout=dropout, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, text):
        embedded = self.dropout(self.embedding(text))
        output, (hidden, cell) = self.rnn(embedded)
        hidden = self.dropout(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        return self.fc(hidden)

# 定义准确率计算函数
def calculate_accuracy(preds, y):
    rounded_preds = torch.argmax(preds, dim=1)
    correct = (rounded_preds == y).float()
    acc = correct.sum() / len(correct)
    return acc

# 定义训练函数
def train(model, dataloader, optimizer, criterion, device):
    epoch_loss = 0
    epoch_acc = 0
    model.train()
    
    for texts, labels in dataloader:
        texts = texts.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        predictions = model(texts)
        loss = criterion(predictions, labels)
        acc = calculate_accuracy(predictions, labels)
        
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        epoch_acc += acc.item()
    
    return epoch_loss / len(dataloader), epoch_acc / len(dataloader)

# 定义测试函数
def evaluate(model, dataloader, criterion, device):
    epoch_loss = 0
    epoch_acc = 0
    model.eval()
    
    with torch.no_grad():
        for texts, labels in dataloader:
            texts = texts.to(device)
            labels = labels.to(device)
            
            predictions = model(texts)
            loss = criterion(predictions, labels)
            acc = calculate_accuracy(predictions, labels)
            
            epoch_loss += loss.item()
            epoch_acc += acc.item()
    
    return epoch_loss / len(dataloader), epoch_acc / len(dataloader)

# 示例预测
def predict_sentiment(model, vocab, sentence):
    model.eval()
    indices = text_to_indices(sentence, vocab)
    tensor = torch.LongTensor(indices).unsqueeze(0).to(device)
    prediction = model(tensor)
    pred_prob = torch.softmax(prediction, dim=1)
    pred_label = torch.argmax(prediction, dim=1).item()
    
    sentiment = "positive" if pred_label == 1 else "negative"
    confidence = pred_prob[0][pred_label].item()
    
    return sentiment, confidence

# 主程序
if __name__ == "__main__":
    print("Loading sample data...")
    train_data, test_data = load_sample_data()
    print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")
    
    print("Building vocabulary...")
    vocab = build_vocab(train_data)
    print(f"Vocabulary size: {len(vocab)}")
    
    print("Creating dataloaders...")
    train_loader = create_dataloader(train_data, vocab)
    test_loader = create_dataloader(test_data, vocab)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 初始化模型
    model = RNN(len(vocab), EMBEDDING_DIM, HIDDEN_DIM, OUTPUT_DIM, NUM_LAYERS, DROPOUT)
    model = model.to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 训练模型
    print("\nStarting training...")
    best_test_acc = 0.0
    
    for epoch in range(N_EPOCHS):
        start_time = time.time()
        
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        end_time = time.time()
        epoch_time = end_time - start_time
        
        print(f'Epoch: {epoch+1:02} | Time: {epoch_time:.2f}s')
        print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%')
        print(f'\tTest Loss: {test_loss:.3f} | Test Acc: {test_acc*100:.2f}%')
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), 'simple_rnn_model.pt')
    
    print("\nTraining complete!")
    print(f"Best test accuracy: {best_test_acc*100:.2f}%")
    
    # 测试示例
    print("\nTesting sentiment prediction:")
    test_sentences = [
        "This movie is absolutely fantastic! I loved every minute.",
        "Terrible film, waste of time.",
        "The acting was great but the plot was confusing.",
        "Highly recommended, amazing cinematography."
    ]
    
    for sentence in test_sentences:
        sentiment, confidence = predict_sentiment(model, vocab, sentence)
        print(f"Sentence: {sentence}")
        print(f"Sentiment: {sentiment} (confidence: {confidence*100:.2f}%)")
        print()