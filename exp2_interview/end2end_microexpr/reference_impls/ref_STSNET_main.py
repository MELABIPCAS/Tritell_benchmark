from os import path
import os
import numpy as np
import cv2 
import time
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt 
import torch.nn as nn
import torch
# from torchsummary import summary
from torch.utils.data import TensorDataset, DataLoader
import argparse
from distutils.util import strtobool
import pandas as pd
from torch.utils.tensorboard import SummaryWriter

# class STSTNet(nn.Module):
#     def __init__(self, in_channels=3, out_channels=3):
#         super(STSTNet, self).__init__()
#         self.conv1 = nn.Conv2d(in_channels, out_channels=3, kernel_size=3, padding=2)
#         self.conv2 = nn.Conv2d(in_channels, out_channels=5, kernel_size=3, padding=2)
#         self.conv3 = nn.Conv2d(in_channels, out_channels=8, kernel_size=3, padding=2)
#         self.relu = nn.ReLU()
#         self.bn1 = nn.BatchNorm2d(3)
#         self.bn2 = nn.BatchNorm2d(5)
#         self.bn3 = nn.BatchNorm2d(8)
#         self.maxpool = nn.MaxPool2d(kernel_size=3, stride=3, padding=1)
#         self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
#         self.dropout = nn.Dropout(p=0.5)
#         self.fc = nn.Linear(in_features=5*5*16, out_features=out_channels)
#
#     def forward(self, x):
#         x1 = self.conv1(x)
#         x1 = self.relu(x1)
#         x1 = self.bn1(x1)
#         x1 = self.maxpool(x1)
#         x1 = self.dropout(x1)
#         x2 = self.conv2(x)
#         x2 = self.relu(x2)
#         x2 = self.bn2(x2)
#         x2 = self.maxpool(x2)
#         x2 = self.dropout(x2)
#         x3 = self.conv3(x)
#         x3 = self.relu(x3)
#         x3 = self.bn3(x3)
#         x3 = self.maxpool(x3)
#         x3 = self.dropout(x3)
#         x = torch.cat((x1, x2, x3),1)
#         x = self.avgpool(x)
#         x = x.view(x.size(0), -1)
#         x = self.fc(x)
#         return x

# 定义一个名为ChannelSELayer的类，继承自nn.Module，用于实现Squeeze-and-Excitation（SE）模块

class ChannelAttention(nn.Module):
    """
    该类重新实现了论文《Squeeze-and-Excitation Networks》中描述的Squeeze-and-Excitation（SE）块：
        *Hu et al., Squeeze-and-Excitation Networks, arXiv:1709.01507*
    """

    def __init__(self, num_channels, reduction_ratio=2):
        """
        初始化方法
        :param num_channels: 输入通道数量
        :param reduction_ratio: 通道数量的压缩比例，默认为2
        """
        super(ChannelAttention, self).__init__()  # 调用父类nn.Module的初始化方法
        num_channels_reduced = max(num_channels // reduction_ratio,1)  # 计算压缩后的通道数量
        self.reduction_ratio = reduction_ratio  # 保存压缩比例参数
        self.fc1 = nn.Linear(num_channels, num_channels_reduced, bias=True)  # 第一个全连接层，用于降维
        self.fc2 = nn.Linear(num_channels_reduced, num_channels, bias=True)  # 第二个全连接层，用于恢复维度
        self.relu = nn.ReLU()  # 激活函数ReLU
        self.sigmoid = nn.Sigmoid()  # 激活函数Sigmoid

    def forward(self, input_tensor):
        """
        前向传播方法
        :param input_tensor: 输入张量X，形状为(batch_size, num_channels, H, W)
        :return: 输出张量
        """
        batch_size, num_channels, H, W = input_tensor.size()  # 获取输入张量的尺寸信息
        # 将输入张量按通道维度进行平均池化操作
        squeeze_tensor = input_tensor.view(batch_size, num_channels, -1).mean(dim=2)

        # 进行通道激励操作
        fc_out_1 = self.relu(self.fc1(squeeze_tensor))  # 经过第一个全连接层并使用ReLU激活
        fc_out_2 = self.sigmoid(self.fc2(fc_out_1))  # 经过第二个全连接层并使用Sigmoid激活

        a, b = squeeze_tensor.size()  # 获取压缩后的特征向量尺寸
        # 将得到的通道权重与原始输入特征图相乘，实现动态调整各通道重要性的目的
        output_tensor = torch.mul(input_tensor, fc_out_2.view(a, b, 1, 1))
        return output_tensor

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        input = x
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x) * input


class Attention_STSTNet_Modified(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(Attention_STSTNet_Modified, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 3, kernel_size=3, padding=2)
        self.conv2 = nn.Conv2d(in_channels, 5, kernel_size=3, padding=2)
        self.conv3 = nn.Conv2d(in_channels, 8, kernel_size=3, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(3)
        self.bn2 = nn.BatchNorm2d(5)
        self.bn3 = nn.BatchNorm2d(8)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=3, padding=1)
        self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.dropout = nn.Dropout(p=0.5)
        self.spatial_attention = SpatialAttention(kernel_size=3)  # 空间注意力模块

        feature_size = 11 * 11 * (3 + 5 + 8)  # Width * Height * Num Channels
        self.fc = nn.Linear(in_features=feature_size, out_features=out_channels)

    def forward(self, x):
        x1 = self.conv1(x)
        x1 = self.relu(x1)
        x1 = self.bn1(x1)
        x1 = self.spatial_attention(x1)  # 添加注意力机制
        x1 = self.maxpool(x1)
        x1 = self.dropout(x1)

        x2 = self.conv2(x)
        x2 = self.relu(x2)
        x2 = self.bn2(x2)
        x2 = self.spatial_attention(x2)  # 添加注意力机制
        x2 = self.maxpool(x2)
        x2 = self.dropout(x2)

        x3 = self.conv3(x)
        x3 = self.relu(x3)
        x3 = self.bn3(x3)
        x3 = self.spatial_attention(x3)  # 添加注意力机制
        x3 = self.maxpool(x3)
        x3 = self.dropout(x3)

        x = torch.cat((x1, x2, x3), 1)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class STSTNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(STSTNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels=3, kernel_size=3, padding=2)
        self.spatial_attention1 = SpatialAttention()
        self.bn1 = nn.BatchNorm2d(3)
        self.conv2 = nn.Conv2d(in_channels, out_channels=5, kernel_size=3, padding=2)
        self.spatial_attention2 = SpatialAttention()
        self.bn2 = nn.BatchNorm2d(5)
        self.conv3 = nn.Conv2d(in_channels, out_channels=8, kernel_size=3, padding=2)
        self.spatial_attention3 = SpatialAttention()
        self.bn3 = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=3, padding=1)
        self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Linear(in_features=5 * 5 * 16, out_features=out_channels)

    def forward(self, x):
        x1 = self.conv1(x)
        x1 = self.spatial_attention1(x1)
        x1 = self.relu(x1)
        x1 = self.bn1(x1)
        x1 = self.maxpool(x1)
        x1 = self.dropout(x1)
        x2 = self.conv2(x)
        x2 = self.spatial_attention2(x2)
        x2 = self.relu(x2)
        x2 = self.bn2(x2)
        x2 = self.maxpool(x2)
        x2 = self.dropout(x2)
        x3 = self.conv3(x)
        x3 = self.spatial_attention3(x3)
        x3 = self.relu(x3)
        x3 = self.bn3(x3)
        x3 = self.maxpool(x3)
        x3 = self.dropout(x3)
        x = torch.cat((x1, x2, x3), 1)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# 适应64*64的输入
class STSTNet_Modified(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(STSTNet_Modified, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels=3, kernel_size=3, padding=2)
        self.conv2 = nn.Conv2d(in_channels, out_channels=5, kernel_size=3, padding=2)
        self.conv3 = nn.Conv2d(in_channels, out_channels=8, kernel_size=3, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(3)
        self.bn2 = nn.BatchNorm2d(5)
        self.bn3 = nn.BatchNorm2d(8)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=3, padding=1)
        self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.dropout = nn.Dropout(p=0.5)

        feature_size = 11 * 11 * (3 + 5 + 8)  # Width * Height * Num Channels
        self.fc = nn.Linear(in_features=feature_size, out_features=out_channels)
        self.apply(self._initialize_weights)

    def forward(self, x):
        x1 = self.conv1(x)
        x1 = self.relu(x1)
        x1 = self.bn1(x1)
        x1 = self.maxpool(x1)
        x1 = self.dropout(x1)

        x2 = self.conv2(x)
        x2 = self.relu(x2)
        x2 = self.bn2(x2)
        x2 = self.maxpool(x2)
        x2 = self.dropout(x2)

        x3 = self.conv3(x)
        x3 = self.relu(x3)
        x3 = self.bn3(x3)
        x3 = self.maxpool(x3)
        x3 = self.dropout(x3)

        # Concatenate along the channel dimension
        x = torch.cat((x1, x2, x3), 1)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def _initialize_weights(self, m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def reset_weights(m):
    # 对于模型中的每个子模块
    for layer in m.children():
        # 检查当前层是否有 'reset_parameters' 这个方法
        if hasattr(layer, 'reset_parameters'):
            # 如果有，调用这个方法来重置该层的参数（权重和偏置）
            layer.reset_parameters()

# 定义函数confusionMatrix，接收参数gt（真实标签），pred（预测标签）和show（是否显示结果，默认为False）
def confusionMatrix(gt, pred, show=False):
    # 使用confusion_matrix函数计算混淆矩阵，然后使用ravel方法展平矩阵为一维数组，分别赋值给TN, FP, FN, TP
    TN, FP, FN, TP = confusion_matrix(gt, pred).ravel()
    # 计算F1分数，F1分数是精确率和召回率的调和平均，通常用于二分类模型的性能评估
    f1_score = (2*TP) / (2*TP + FP + FN)
    # 计算num_samples，即真实标签中属于正类（值为1）的样本数量
    num_samples = len([x for x in gt if x==1])
    # 计算平均召回率，即真阳性（TP）除以正类样本总数（num_samples）
    print("TP:",TP, "num_samples:", num_samples)
    average_recall = TP / (num_samples+1e-12)
    # 返回计算得到的F1分数和平均召回率
    return f1_score, average_recall



def recognition_evaluation(final_gt, final_pred, show=False):
    # 建立一个字典，将情感标签映射到数值索引
    label_dict = {'negative': 0, 'positive': 1, 'surprise': 2}

    # 初始化列表用于存储每个情感类别的F1分数和平均召回率
    f1_list = [0, 0, 0]
    ar_list = [0, 0, 0]

    try:
        # 遍历所有情感类别
        for emotion, emotion_index in label_dict.items():
            # 根据真实标签和预测标签创建二元列表，用于后续计算
            gt_recog = [1 if x == emotion_index else 0 for x in final_gt]
            pred_recog = [1 if x == emotion_index else 0 for x in final_pred]

            try:
                # 计算当前情感类别的F1分数和平均召回率
                f1_recog, ar_recog = confusionMatrix(gt_recog, pred_recog)
                # 将计算结果添加到列表中
                f1_list[emotion_index] = f1_recog
                ar_list[emotion_index] = ar_recog
            except Exception as e:
                # 如果计算过程中发生异常，忽略异常并继续执行
                pass

        # 计算所有情感类别的F1分数和平均召回率的平均值
        UF1 = np.mean(f1_list)
        UAR = np.mean(ar_list)

        # 返回计算得到的UF1和UAR
        return UF1, UAR
    except:
        # 如果在执行过程中发生任何异常，返回两个空字符串
        return '', ''

# ststnet训练
# 定义主函数 main，接收一个配置对象 config
def main(config):
    # 设置学习率，批量大小和训练的轮数
    learning_rate = config.lr
    batch_size = config.batch_size
    epochs = config.epoch
    # 检查CUDA（GPU加速）是否可用，如果可用则使用GPU，否则使用CPU
    is_cuda = torch.cuda.is_available()
    if is_cuda:
        device = torch.device('cuda:'+str(config.gpu_id))
        print("gpu加速成功")
    else:
        device = torch.device('cpu')

    # 定义损失函数为交叉熵损失
    loss_fn = nn.CrossEntropyLoss()
    base_path = 'casme^3_loso_Experminent'
    output_path = base_path + '/lr=' + str(learning_rate) + '_test'+str(config.test_index)
    # 如果配置中包含训练选项
    if (config.train):
        # 如果权重文件夹不存在则创建
        if not path.exists(base_path):
            os.mkdir(base_path)
        if not path.exists(output_path):
            os.mkdir(output_path)


    # 打印学习率，训练轮数和使用的设备
    print('lr=%f, epochs=%d, device=%s\n' % (learning_rate, epochs, device))

    # 初始化总的预测和真实标签列表
    total_gt = []
    total_pred = []

    # 记录开始时间
    t = time.time()

    # 设置数据的主路径
    main_path = 'casme^3_loso'
    # 获取所有子路径名，即不同的主题（subject）
    subName = os.listdir(main_path)
    total_acc = 0
    total_subject = 0
    subject_acc_list = []
    # 初始化一个空的 DataFrame 来存储所有结果
    results_df = pd.DataFrame(columns=['subject', 'best_epoch', 'best_acc', 'final_acc', 'epoch', '当前被试UF1', '当前被试UAR', '直到当前被试整体UF1', '直到当前被试整体UAR', '直到当前被试整体Acc'])

    # 遍历文件
    for n_subName in subName:
        total_subject += 1
        # 打印当前处理的文件名
        print('Subject:', n_subName)

        # 初始化训练和测试数据集
        X_train = []
        y_train = []
        X_test = []
        y_test = []

        # # 获取训练数据集
        # expression = os.listdir(main_path + '/' + n_subName + '/u_train')
        # for n_expression in expression:
        #     img = os.listdir(main_path + '/' + n_subName + '/u_train/' + n_expression)
        #
        #     for n_img in img:
        #         # 将标签（表情类别）添加到训练标签列表
        #         y_train.append(int(n_expression))
        #         # 读取图片并添加到训练数据集
        #         img = cv2.imread(main_path + '/' + n_subName + '/u_train/' + n_expression + '/' + n_img)
        #         img = cv2.resize(img,(64,64))
        #         X_train.append(img)
        #
        # # 获取测试数据集
        # expression = os.listdir(main_path + '/' + n_subName + '/u_test')
        # for n_expression in expression:
        #     img = os.listdir(main_path + '/' + n_subName + '/u_test/' + n_expression)
        #
        #     for n_img in img:
        #         # 将标签（表情类别）添加到测试标签列表
        #         y_test.append(int(n_expression))
        #         # 读取图片并添加到测试数据集
        #         img = cv2.imread(main_path + '/' + n_subName + '/u_test/' + n_expression + '/' + n_img)
        #         img = cv2.resize(img,(64,64))
        #         X_test.append(img)

        # 获取训练数据集
        expression = os.listdir(main_path + '/' + n_subName + '/train')
        for n_expression in expression:
            img = os.listdir(main_path + '/' + n_subName + '/train/' + n_expression)

            for n_img in img:
                # 将标签（表情类别）添加到训练标签列表
                y_train.append(int(n_expression))
                # 读取图片并添加到训练数据集
                img = cv2.imread(main_path + '/' + n_subName + '/train/' + n_expression + '/' + n_img)
                img = cv2.resize(img, (64, 64))
                X_train.append(img)

        # 获取测试数据集
        expression = os.listdir(main_path + '/' + n_subName + '/test')
        for n_expression in expression:
            img = os.listdir(main_path + '/' + n_subName + '/test/' + n_expression)

            for n_img in img:
                # 将标签（表情类别）添加到测试标签列表
                y_test.append(int(n_expression))
                # 读取图片并添加到测试数据集
                img = cv2.imread(main_path + '/' + n_subName + '/test/' + n_expression + '/' + n_img)
                img = cv2.resize(img, (64, 64))
                X_test.append(img)

        # 权重路径，用于保存或加载模型权重
        weight_path = output_path+'/' + n_subName + '.pth'


        # 根据配置重置或加载模型权重
        model = STSTNet_Modified().to(device)
        if (config.train):
            # 重置模型权重
            model.apply(reset_weights)
        else:
            model.load_state_dict(torch.load(weight_path))

        # 定义优化器
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        # 初始化训练数据加载器
        # PyTorch通常期望输入数据的形状为(batch_size, channels, height, width)，即先通道后空间的顺序。
        # 而OpenCV默认读取图像的顺序是(height, width, channels)，
        # 所以需要通过permute方法将其转换为PyTorch期望的顺序，即(channels, height, width)。
        X_train = torch.Tensor(X_train).permute(0, 3, 1, 2)  # 调整张量的维度以适应模型输入
        y_train = torch.Tensor(y_train).to(dtype=torch.long)
        # 创建了一个TensorDataset实例，它是PyTorch中用于组合数据集的一种便捷方式。TensorDataset
        # 将输入数据和标签组合成一个单一的对象，这样就可以很容易地与PyTorch的数据加载器（DataLoader）一起使用，以便在训练深度学习模型时批量加载数据。
        dataset_train = TensorDataset(X_train, y_train)
        train_dl = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)

        # 初始化测试数据加载器
        X_test = torch.Tensor(X_test).permute(0, 3, 1, 2)
        y_test = torch.Tensor(y_test).to(dtype=torch.long)
        dataset_test = TensorDataset(X_test, y_test)
        test_dl = DataLoader(dataset_test, batch_size=batch_size, shuffle=True)

        # 在训练开始之前创建一个SummaryWriter实例
        # writer = SummaryWriter('1_My_STSTNet_train_log/'+n_subName)
        cur_acc = 0
        best_epoch = 0
        best_acc = 0
        for epoch in range(1, epochs + 1):
            # 训练模型
            if config.train:
                model.train()
                train_loss = 0.0
                num_train_correct = 0
                num_train_examples = 0

                for batch in train_dl:
                    optimizer.zero_grad()
                    x = batch[0].to(device)
                    y = batch[1].to(device)
                    yhat = model(x)
                    loss = loss_fn(yhat, y)
                    loss.backward()
                    optimizer.step()
                    # print('训练：', torch.max(yhat, 1)[1].tolist(), y)
                    train_loss += loss.data.item() * x.size(0)
                    num_train_correct += (torch.max(yhat, 1)[1] == y).sum().item()
                    num_train_examples += x.shape[0]

                train_acc = num_train_correct / num_train_examples
                train_loss = train_loss / len(train_dl.dataset)

                # 记录训练损失和准确率到TensorBoard
                # writer.add_scalar('Training/Loss', train_loss, epoch)
                # writer.add_scalar('Training/Accuracy', train_acc, epoch)

            # 测试模型
            model.eval()
            val_loss = 0.0
            num_val_correct = 0
            num_val_examples = 0

            for batch in test_dl:
                x = batch[0].to(device)
                y = batch[1].to(device)
                yhat = model(x)
                loss = loss_fn(yhat, y)

                val_loss += loss.data.item() * x.size(0)
                # print('测试：', torch.max(yhat, 1)[1].tolist(), y)
                num_val_correct += (torch.max(yhat, 1)[1] == y).sum().item()
                num_val_examples += y.shape[0]

            val_acc = num_val_correct / num_val_examples
            val_loss = val_loss / len(test_dl.dataset)
            if epoch == epochs:
                total_acc += val_acc
                subject_acc_list.append(val_acc)
                cur_acc = val_acc

            if val_acc > best_acc:
                best_epoch = epoch
                best_acc = val_acc

            # 可选：在特定轮数输出当前轮数的损失和准确率
            if epoch == 1 or epoch % 5 == 0:
                print('Epoch %3d/%3d, train loss: %5.4f, train acc: %5.4f, val loss: %5.4f, val acc: %5.4f' % (epoch, epochs, train_loss, train_acc, val_loss, val_acc))

        # 如果配置中包含训练选项，则保存模型权重
        if (config.train):
            torch.save(model.state_dict(), weight_path)

        # 进行预测并计算UF1和UAR指标
        print('Predicted    :', torch.max(yhat, 1)[1].tolist())
        print('Ground Truth :', y.tolist())

        total_pred.extend(torch.max(yhat, 1)[1].tolist())
        total_gt.extend(y.tolist())
        cur_UF1, cur_UAR = recognition_evaluation(y.tolist(), torch.max(yhat, 1)[1].tolist(),  show=True)
        print('Evaluation until this subject: ')
        UF1, UAR = recognition_evaluation(total_gt, total_pred, show=True)
        acc = sum(x == y for x, y in zip(total_gt, total_pred)) / len(total_gt)
        print('UF1:', round(UF1, 4), '| UAR:', round(UAR, 4), '| acc:', acc)
        result = {
            'subject': n_subName,
            'best_epoch': best_epoch,
            'best_acc': best_acc,
            'final_acc': cur_acc,
            'epoch': epochs,
            '当前被试UF1': cur_UF1,
            '当前被试UAR': cur_UAR,
            '直到当前被试整体UF1': UF1,
            '直到当前被试整体UAR': UAR,
            '直到当前被试整体Acc': acc
        }
        results_df = results_df.append(result, ignore_index=True)

    # 打印最终的评估结果
    print('Final Evaluation: ')
    UF1, UAR = recognition_evaluation(total_gt, total_pred)
    print('UF1:', round(UF1, 4), '| UAR:', round(UAR, 4))
    print('Total Time Taken:', time.time() - t)  # 打印总耗时
    # 将结果保存到 CSV 文件中
    results_df.to_csv(output_path+'/test'+str(config.test_index)+'_result.csv', index=False)
    print("Results saved to "+output_path+'/test'+str(config.test_index)+'_result.csv')


# if __name__ == '__main__':
#
#     # 初始化DataFrame来存储结果
#     # results = pd.DataFrame(columns=['Learning Rate', 'Baseline Accuracy', 'Attention Accuracy', 'Result'])
#     parser = argparse.ArgumentParser()
#     # input parameters
#     parser.add_argument('--train', type=strtobool, default=True) #Train or use pre-trained weight for prediction
#     parser.add_argument('--model', type=str, default='baseline')
#     parser.add_argument('--lr', default=0.00045, type=float)
#     parser.add_argument('--test_index', default=1, type=int)
#     parser.add_argument('--epoch', default=800, type=int)
#     parser.add_argument('--batch_size', default=512, type=int)
#     parser.add_argument('--gpu_id', default=1, type=int)
#     config = parser.parse_args()
#     main(config)

if __name__ == '__main__':
    # 初始化DataFrame来存储结果
    # results = pd.DataFrame(columns=['Learning Rate', 'Baseline Accuracy', 'Attention Accuracy', 'Result'])
    epoch = 750
    for test_index in range(9, 15):
        epoch += 50
        parser = argparse.ArgumentParser()
        # input parameters
        parser.add_argument('--train', type=strtobool,
                            default=True)  # Train or use pre-trained weight for prediction
        parser.add_argument('--model', type=str, default='baseline')
        parser.add_argument('--lr', default=0.00045, type=float)
        parser.add_argument('--test_index', default=test_index, type=int)
        parser.add_argument('--epoch', default=epoch, type=int)
        parser.add_argument('--batch_size', default=512, type=int)
        parser.add_argument('--gpu_id', default=1, type=int)

        config = parser.parse_args()
        main(config)





