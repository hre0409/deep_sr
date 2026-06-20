# =============================================================================
# 本文件包含详细的逐行注释，解释每一句代码的含义
# =============================================================================

# 导入PyTorch深度学习框架核心库
import torch  
# 导入PyTorch的神经网络模块（包含各种层和损失函数）
import torch.nn as nn  
# 导入PyTorch的优化器模块（包含Adam、SGD等优化算法）
import torch.optim as optim  
# 导入NumPy数值计算库（用于数据处理）
import numpy as np  
# 导入时间模块（用于记录训练时间）
import time  
# 导入正则表达式模块（用于文本预处理）
import re  
# 导入操作系统模块（用于文件和目录操作）
import os  
# 导入URL请求模块（用于下载数据集）
import urllib.request  
# 导入tar文件解压模块（用于解压数据集）
import tarfile  

# ==================== 超参数设置 ====================
BATCH_SIZE = 64  # 每次训练迭代处理的样本数量（批次大小）
EMBEDDING_DIM = 100  # 词向量的维度（每个词表示为100维向量）
HIDDEN_DIM = 256  # LSTM隐藏层的维度（隐藏状态的大小）
NUM_LAYERS = 2  # LSTM的层数（堆叠2层LSTM）
OUTPUT_DIM = 2  # 输出维度（二分类：正面/负面）
DROPOUT = 0.5  # Dropout率（随机丢弃50%的神经元，防止过拟合）
LEARNING_RATE = 1e-3  # 学习率（Adam优化器的步长）
N_EPOCHS = 10  # 训练轮数（整个数据集训练10次）
MAX_VOCAB_SIZE = 25000  # 词汇表最大容量（只保留最常见的25000个词）
TRAIN_SAMPLES = 5000  # 训练样本数量
TEST_SAMPLES = 1000  # 测试样本数量

# ==================== 文本预处理函数 ====================

# 定义简单的分词函数（tokenizer）
def simple_tokenizer(text):
    # 1. 使用正则表达式去除所有非字母和非空格的字符
    # r'[^a-zA-Z\s]' 匹配不是字母也不是空格的字符，用空字符串替换
    # .lower() 将所有字母转为小写
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    # 2. 按空格分割文本为单词列表
    return text.split()

# ==================== 数据下载与加载 ====================

# 定义下载IMDB数据集的函数
def download_imdb():
    # IMDB数据集的下载链接（斯坦福大学提供）
    url = "http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
    # 下载后的文件名
    filename = "aclImdb_v1.tar.gz"
    
    # 检查压缩包是否已存在，如果不存在则下载
    if not os.path.exists(filename):
        print("Downloading IMDB dataset...")
        # 使用urllib下载文件，保存到当前目录
        urllib.request.urlretrieve(url, filename)
    
    # 检查解压后的文件夹是否存在，如果不存在则解压
    if not os.path.exists("aclImdb"):
        print("Extracting dataset...")
        # 打开tar.gz压缩文件
        with tarfile.open(filename, 'r:gz') as tar:
            # 解压所有文件到当前目录
            tar.extractall()

# 定义加载数据的函数
def load_data():
    # 首先调用下载函数确保数据存在
    download_imdb()
    
    # 初始化训练数据和测试数据列表
    train_data = []
    test_data = []
    
    # 遍历负面(neg)和正面(pos)两个文件夹
    # enumerate返回索引和值，索引0对应neg（负面），索引1对应pos（正面）
    for label, folder in enumerate(['neg', 'pos']):
        # 构造训练集文件夹路径
        train_folder = f"aclImdb/train/{folder}"
        # 构造测试集文件夹路径
        test_folder = f"aclImdb/test/{folder}"
        
        # 加载训练数据：遍历训练文件夹中的文件，取前TRAIN_SAMPLES//2个
        # 因为要分别从neg和pos各取一半，所以是TRAIN_SAMPLES//2
        for filename in os.listdir(train_folder)[:TRAIN_SAMPLES//2]:
            # 打开文件，读取文本内容
            with open(os.path.join(train_folder, filename), 'r', encoding='utf-8') as f:
                text = f.read()
                # 将（文本，标签）元组添加到训练数据列表
                train_data.append((text, label))
        
        # 加载测试数据：遍历测试文件夹中的文件，取前TEST_SAMPLES//2个
        for filename in os.listdir(test_folder)[:TEST_SAMPLES//2]:
            with open(os.path.join(test_folder, filename), 'r', encoding='utf-8') as f:
                text = f.read()
                test_data.append((text, label))
    
    # 返回训练数据和测试数据
    return train_data, test_data

# ==================== 词汇表构建 ====================

# 定义构建词汇表的函数
def build_vocab(data, max_size=MAX_VOCAB_SIZE):
    # 创建空字典用于统计词频
    word_counts = {}
    # 遍历数据集中的每个文本
    for text, _ in data:
        # 对文本进行分词
        tokens = simple_tokenizer(text)
        # 统计每个词出现的次数
        for token in tokens:
            # 如果词已在字典中，计数+1；否则初始化为0再+1
            word_counts[token] = word_counts.get(token, 0) + 1
    
    # 按词频从高到低排序，key=lambda x: -x[1]表示按值（词频）降序排列
    sorted_words = sorted(word_counts.items(), key=lambda x: -x[1])
    # 初始化词汇表，包含两个特殊标记：
    # <unk>: 未知词标记（索引0），<pad>: 填充标记（索引1）
    vocab = {'<unk>': 0, '<pad>': 1}
    # 将词频最高的前max_size-2个词加入词汇表（预留两个特殊标记的位置）
    for word, _ in sorted_words[:max_size-2]:
        # 词的索引就是当前词汇表的大小（自动递增）
        vocab[word] = len(vocab)
    
    # 返回构建好的词汇表
    return vocab

# ==================== 文本转索引 ====================

# 定义文本转索引序列的函数
def text_to_indices(text, vocab, max_len=500):
    # 对文本进行分词
    tokens = simple_tokenizer(text)
    # 初始化索引列表
    indices = []
    # 遍历前max_len个词（截断过长的文本）
    for token in tokens[:max_len]:
        # 如果词在词汇表中，取其索引；否则取<unk>的索引
        indices.append(vocab.get(token, vocab['<unk>']))
    # 如果文本长度不足max_len，用<pad>的索引填充
    while len(indices) < max_len:
        indices.append(vocab['<pad>'])
    # 返回长度为max_len的索引序列
    return indices

# ==================== 数据加载器创建 ====================

# 定义创建PyTorch数据加载器的函数
def create_dataloader(data, vocab, batch_size=BATCH_SIZE):
    # 初始化文本索引列表和标签列表
    texts = []
    labels = []
    
    # 遍历数据集中的每个样本
    for text, label in data:
        # 将文本转换为索引序列
        texts.append(text_to_indices(text, vocab))
        # 添加对应的标签
        labels.append(label)
    
    # 将列表转换为PyTorch的LongTensor（长整型张量）
    texts = torch.LongTensor(texts)
    labels = torch.LongTensor(labels)
    
    # 创建TensorDataset，将文本和标签组合在一起
    dataset = torch.utils.data.TensorDataset(texts, labels)
    # 创建DataLoader，实现批量加载和随机打乱
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 返回数据加载器
    return dataloader

# ==================== RNN模型定义 ====================

# 定义RNN模型类，继承自nn.Module
class RNN(nn.Module):
    # 构造函数：接收模型参数
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, dropout):
        # 调用父类的构造函数
        super().__init__()
        # 定义Embedding层：将词索引转换为词向量
        # vocab_size: 词汇表大小，embedding_dim: 词向量维度
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        # 定义LSTM层：
        # embedding_dim: 输入维度（词向量维度）
        # hidden_dim: 隐藏层维度
        # num_layers: LSTM层数
        # bidirectional=True: 使用双向LSTM
        # dropout=dropout: 在层间使用Dropout
        # batch_first=True: 输入张量的第一维是batch_size
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers, 
                          bidirectional=True, dropout=dropout, batch_first=True)
        # 定义全连接层：将LSTM输出映射到分类结果
        # hidden_dim * 2: 双向LSTM的输出维度（前向+后向）
        # output_dim: 输出维度（2分类）
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        # 定义Dropout层：在全连接层前使用
        self.dropout = nn.Dropout(dropout)
    
    # 前向传播函数：定义数据在模型中的流动
    def forward(self, text):
        # text的形状: [batch_size, sentence_length]
        # 通过Embedding层得到词向量，并应用Dropout
        embedded = self.dropout(self.embedding(text))
        # embedded的形状: [batch_size, sentence_length, embedding_dim]
        
        # 将词向量输入LSTM，得到输出和最终隐藏状态
        # output: 所有时间步的输出，hidden: 最后一层的隐藏状态
        output, (hidden, cell) = self.rnn(embedded)
        # output的形状: [batch_size, sentence_length, hidden_dim * 2]
        # hidden的形状: [num_layers * 2, batch_size, hidden_dim]
        
        # 取最后一层的双向隐藏状态（前向隐藏状态和后向隐藏状态）
        # hidden[-2,:,:] 是最后一层的前向隐藏状态
        # hidden[-1,:,:] 是最后一层的后向隐藏状态
        # torch.cat将它们在第1维度（特征维度）拼接
        hidden = self.dropout(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        # hidden的形状: [batch_size, hidden_dim * 2]
        
        # 通过全连接层得到最终分类结果
        return self.fc(hidden)

# ==================== 准确率计算 ====================

# 定义计算准确率的函数
def calculate_accuracy(preds, y):
    # preds是模型的输出（logits），形状为[batch_size, output_dim]
    # 使用argmax取概率最大的类别索引
    rounded_preds = torch.argmax(preds, dim=1)
    # 将预测结果与真实标签比较，得到布尔张量
    # .float()将布尔值转换为0.0或1.0
    correct = (rounded_preds == y).float()
    # 计算准确率：正确样本数 / 总样本数
    acc = correct.sum() / len(correct)
    return acc

# ==================== 训练函数 ====================

# 定义训练函数
def train(model, dataloader, optimizer, criterion, device):
    # 初始化本轮训练的总损失和总准确率
    epoch_loss = 0
    epoch_acc = 0
    # 将模型设置为训练模式（启用Dropout等训练时特有的操作）
    model.train()
    
    # 遍历数据加载器中的每个批次
    for texts, labels in dataloader:
        # 将文本和标签移动到指定设备（CPU或GPU）
        texts = texts.to(device)
        labels = labels.to(device)
        
        # 清空优化器的梯度（防止梯度累积）
        optimizer.zero_grad()
        
        # 将文本输入模型，得到预测结果
        predictions = model(texts)
        
        # 计算损失（使用定义的损失函数）
        loss = criterion(predictions, labels)
        # 计算准确率
        acc = calculate_accuracy(predictions, labels)
        
        # 反向传播：计算梯度
        loss.backward()
        # 更新模型参数
        optimizer.step()
        
        # 累加损失和准确率
        epoch_loss += loss.item()
        epoch_acc += acc.item()
    
    # 返回本轮的平均损失和平均准确率
    return epoch_loss / len(dataloader), epoch_acc / len(dataloader)

# ==================== 测试函数 ====================

# 定义测试/评估函数
def evaluate(model, dataloader, criterion, device):
    # 初始化本轮测试的总损失和总准确率
    epoch_loss = 0
    epoch_acc = 0
    # 将模型设置为评估模式（关闭Dropout等训练时特有的操作）
    model.eval()
    
    # 使用torch.no_grad()上下文管理器，禁用梯度计算（节省内存和计算时间）
    with torch.no_grad():
        # 遍历数据加载器中的每个批次
        for texts, labels in dataloader:
            # 将文本和标签移动到指定设备
            texts = texts.to(device)
            labels = labels.to(device)
            
            # 将文本输入模型，得到预测结果
            predictions = model(texts)
            
            # 计算损失和准确率
            loss = criterion(predictions, labels)
            acc = calculate_accuracy(predictions, labels)
            
            # 累加损失和准确率
            epoch_loss += loss.item()
            epoch_acc += acc.item()
    
    # 返回本轮的平均损失和平均准确率
    return epoch_loss / len(dataloader), epoch_acc / len(dataloader)

# ==================== 情感预测函数 ====================

# 定义预测单句情感的函数
def predict_sentiment(model, vocab, sentence):
    # 将模型设置为评估模式
    model.eval()
    # 将输入句子转换为索引序列
    indices = text_to_indices(sentence, vocab)
    # 将索引列表转换为PyTorch张量，并添加batch维度（unsqueeze(0)）
    # 然后移动到指定设备
    tensor = torch.LongTensor(indices).unsqueeze(0).to(device)
    # 将张量输入模型，得到预测结果
    prediction = model(tensor)
    # 使用softmax将logits转换为概率分布
    pred_prob = torch.softmax(prediction, dim=1)
    # 取概率最大的类别索引
    pred_label = torch.argmax(prediction, dim=1).item()
    
    # 根据索引判断情感：1表示正面，0表示负面
    sentiment = "positive" if pred_label == 1 else "negative"
    # 获取预测的置信度（对应类别的概率）
    confidence = pred_prob[0][pred_label].item()
    
    # 返回情感标签和置信度
    return sentiment, confidence

# ==================== 主程序 ====================

# 当脚本直接运行时执行以下代码
if __name__ == "__main__":
    # 打印加载数据的提示信息
    print("Loading IMDB dataset...")
    # 加载训练数据和测试数据
    train_data, test_data = load_data()
    # 打印数据加载结果
    print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")
    
    # 打印构建词汇表的提示信息
    print("Building vocabulary...")
    # 使用训练数据构建词汇表
    vocab = build_vocab(train_data)
    # 打印词汇表大小
    print(f"Vocabulary size: {len(vocab)}")
    
    # 打印创建数据加载器的提示信息
    print("Creating dataloaders...")
    # 创建训练数据和测试数据的加载器
    train_loader = create_dataloader(train_data, vocab)
    test_loader = create_dataloader(test_data, vocab)
    
    # 选择设备：如果有GPU则使用GPU，否则使用CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 打印使用的设备
    print(f"Using device: {device}")
    
    # 初始化RNN模型
    model = RNN(len(vocab), EMBEDDING_DIM, HIDDEN_DIM, OUTPUT_DIM, NUM_LAYERS, DROPOUT)
    # 将模型移动到指定设备
    model = model.to(device)
    
    # 计算并打印模型参数总数
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 定义损失函数：交叉熵损失（用于分类任务）
    criterion = nn.CrossEntropyLoss()
    # 定义优化器：Adam优化器
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 打印开始训练的提示信息
    print("\nStarting training...")
    # 初始化最佳测试准确率
    best_test_acc = 0.0
    
    # 遍历训练轮数
    for epoch in range(N_EPOCHS):
        # 记录本轮开始时间
        start_time = time.time()
        
        # 训练模型，得到训练损失和准确率
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
        # 测试模型，得到测试损失和准确率
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        # 记录本轮结束时间，计算耗时
        end_time = time.time()
        epoch_time = end_time - start_time
        
        # 打印本轮训练信息
        print(f'Epoch: {epoch+1:02} | Time: {epoch_time:.2f}s')
        print(f'\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%')
        print(f'\tTest Loss: {test_loss:.3f} | Test Acc: {test_acc*100:.2f}%')
        
        # 如果本轮测试准确率高于之前的最佳准确率
        if test_acc > best_test_acc:
            # 更新最佳准确率
            best_test_acc = test_acc
            # 保存当前模型（只保存参数，不保存整个模型）
            torch.save(model.state_dict(), 'best_rnn_model.pt')
            # 打印保存提示
            print(f'\tBest model saved!')
    
    # 打印训练完成的提示信息
    print("\nTraining complete!")