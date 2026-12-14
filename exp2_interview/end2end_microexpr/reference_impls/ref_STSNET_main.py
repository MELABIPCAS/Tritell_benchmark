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

# Define a class named ChannelSELayer, inheriting nn.Module, implementing the Squeeze-and-Excitation (SE) module

class ChannelAttention(nn.Module):
    """
    this class re-implements the Squeeze-and-Excitation (SE) block described in the paper "Squeeze-and-Excitation Networks":
        *Hu et al., Squeeze-and-Excitation Networks, arXiv:1709.01507*
    """

    def __init__(self, num_channels, reduction_ratio=2):
        """
        initializer method
        :param num_channels: number of input channels
        :param reduction_ratio: channel reduction ratio, default 2
        """
        super(ChannelAttention, self).__init__()  # call the parent nn.Module initializer
        num_channels_reduced = max(num_channels // reduction_ratio,1)  # compute the reduced channel count
        self.reduction_ratio = reduction_ratio  # save the reduction-ratio parameter
        self.fc1 = nn.Linear(num_channels, num_channels_reduced, bias=True)  # first fully-connected layer, for dimensionality reduction
        self.fc2 = nn.Linear(num_channels_reduced, num_channels, bias=True)  # second fully-connected layer, restoring dimensions
        self.relu = nn.ReLU()  # ReLU activation
        self.sigmoid = nn.Sigmoid()  # Sigmoid activation

    def forward(self, input_tensor):
        """
        forward propagation method
        :param input_tensor: input tensor X, shape (batch_size, num_channels, H, W)
        :return: output tensor
        """
        batch_size, num_channels, H, W = input_tensor.size()  # get the input tensor size info
        # apply average pooling over the channel dimension of the input tensor
        squeeze_tensor = input_tensor.view(batch_size, num_channels, -1).mean(dim=2)

        # perform channel excitation
        fc_out_1 = self.relu(self.fc1(squeeze_tensor))  # first fully-connected layer with ReLU activation
        fc_out_2 = self.sigmoid(self.fc2(fc_out_1))  # second fully-connected layer with Sigmoid activation

        a, b = squeeze_tensor.size()  # get the squeezed feature vector size
        # Multiply the obtained channel weights with the original input feature map to dynamically adjust channel importance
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
        self.spatial_attention = SpatialAttention(kernel_size=3)  # spatial attention module

        feature_size = 11 * 11 * (3 + 5 + 8)  # Width * Height * Num Channels
        self.fc = nn.Linear(in_features=feature_size, out_features=out_channels)

    def forward(self, x):
        x1 = self.conv1(x)
        x1 = self.relu(x1)
        x1 = self.bn1(x1)
        x1 = self.spatial_attention(x1)  # add attention mechanism
        x1 = self.maxpool(x1)
        x1 = self.dropout(x1)

        x2 = self.conv2(x)
        x2 = self.relu(x2)
        x2 = self.bn2(x2)
        x2 = self.spatial_attention(x2)  # add attention mechanism
        x2 = self.maxpool(x2)
        x2 = self.dropout(x2)

        x3 = self.conv3(x)
        x3 = self.relu(x3)
        x3 = self.bn3(x3)
        x3 = self.spatial_attention(x3)  # add attention mechanism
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


# adapt to 64*64 input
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
    # for each submodule of the model
    for layer in m.children():
        # check whether the current layer has a 'reset_parameters' method
        if hasattr(layer, 'reset_parameters'):
            # if present, call this method to reset the layer's parameters (weights and biases)
            layer.reset_parameters()

# define function confusionMatrix, taking gt (ground truth), pred (predictions) and show (whether to print, default False)
def confusionMatrix(gt, pred, show=False):
    # Use confusion_matrix to compute the confusion matrix, then ravel it to a 1-D array and assign to TN, FP, FN, TP
    TN, FP, FN, TP = confusion_matrix(gt, pred).ravel()
    # compute the F1 score, the harmonic mean of precision and recall, commonly used for binary classification
    f1_score = (2*TP) / (2*TP + FP + FN)
    # compute num_samples, the number of positive samples (value 1) in the ground truth
    num_samples = len([x for x in gt if x==1])
    # compute mean recall, i.e. true positives (TP) divided by the total number of positive samples (num_samples)
    print("TP:",TP, "num_samples:", num_samples)
    average_recall = TP / (num_samples+1e-12)
    # return the computed F1 score and mean recall
    return f1_score, average_recall



def recognition_evaluation(final_gt, final_pred, show=False):
    # build a dict mapping emotion labels to numeric indices
    label_dict = {'negative': 0, 'positive': 1, 'surprise': 2}

    # initialize lists to store F1 scores and mean recall per emotion category
    f1_list = [0, 0, 0]
    ar_list = [0, 0, 0]

    try:
        # iterate over all emotion categories
        for emotion, emotion_index in label_dict.items():
            # create binary lists from the true and predicted labels for later computation
            gt_recog = [1 if x == emotion_index else 0 for x in final_gt]
            pred_recog = [1 if x == emotion_index else 0 for x in final_pred]

            try:
                # compute the F1 score and mean recall for the current emotion category
                f1_recog, ar_recog = confusionMatrix(gt_recog, pred_recog)
                # add the computed results to the list
                f1_list[emotion_index] = f1_recog
                ar_list[emotion_index] = ar_recog
            except Exception as e:
                # if an exception occurs during computation, ignore it and continue
                pass

        # compute the mean of F1 scores and mean recalls across all emotion categories
        UF1 = np.mean(f1_list)
        UAR = np.mean(ar_list)

        # return the computed UF1 and UAR
        return UF1, UAR
    except:
        # if any exception occurs during execution, return two empty strings
        return '', ''

# ststnet training
# define the main function main, taking a config object
def main(config):
    # set learning rate, batch size and number of training epochs
    learning_rate = config.lr
    batch_size = config.batch_size
    epochs = config.epoch
    # check whether CUDA (GPU acceleration) is available; use GPU if so, otherwise CPU
    is_cuda = torch.cuda.is_available()
    if is_cuda:
        device = torch.device('cuda:'+str(config.gpu_id))
        print("gpu acceleration enabled")
    else:
        device = torch.device('cpu')

    # define the loss function as cross-entropy loss
    loss_fn = nn.CrossEntropyLoss()
    base_path = 'casme^3_loso_Experminent'
    output_path = base_path + '/lr=' + str(learning_rate) + '_test'+str(config.test_index)
    # if the config contains training options
    if (config.train):
        # create the weights folder if it does not exist
        if not path.exists(base_path):
            os.mkdir(base_path)
        if not path.exists(output_path):
            os.mkdir(output_path)


    # print learning rate, number of training epochs and the device used
    print('lr=%f, epochs=%d, device=%s\n' % (learning_rate, epochs, device))

    # initialize the overall prediction and ground-truth label lists
    total_gt = []
    total_pred = []

    # record the start time
    t = time.time()

    # set the root path of the data
    main_path = 'casme^3_loso'
    # get all subdirectory names, i.e. the different subjects
    subName = os.listdir(main_path)
    total_acc = 0
    total_subject = 0
    subject_acc_list = []
    # initialize an empty DataFrame to store all results
    results_df = pd.DataFrame(columns=['subject', 'best_epoch', 'best_acc', 'final_acc', 'epoch', 'current subject UF1', 'current subject UAR', 'overall UF1 up to current subject', 'overall UAR up to current subject', 'overall Acc up to current subject'])

    # iterate over files
    for n_subName in subName:
        total_subject += 1
        # print the file currently being processed
        print('Subject:', n_subName)

        # initialize train and test datasets
        X_train = []
        y_train = []
        X_test = []
        y_test = []

        # # Get the train dataset
        # expression = os.listdir(main_path + '/' + n_subName + '/u_train')
        # for n_expression in expression:
        #     img = os.listdir(main_path + '/' + n_subName + '/u_train/' + n_expression)
        #
        #     for n_img in img:
        #         # Append the label (expression category) to the train label list
        #         y_train.append(int(n_expression))
        #         # Read the image and add it to the train dataset
        #         img = cv2.imread(main_path + '/' + n_subName + '/u_train/' + n_expression + '/' + n_img)
        #         img = cv2.resize(img,(64,64))
        #         X_train.append(img)
        #
        # # Get the test dataset
        # expression = os.listdir(main_path + '/' + n_subName + '/u_test')
        # for n_expression in expression:
        #     img = os.listdir(main_path + '/' + n_subName + '/u_test/' + n_expression)
        #
        #     for n_img in img:
        #         # Append the label (expression category) to the test label list
        #         y_test.append(int(n_expression))
        #         # Read the image and add it to the test dataset
        #         img = cv2.imread(main_path + '/' + n_subName + '/u_test/' + n_expression + '/' + n_img)
        #         img = cv2.resize(img,(64,64))
        #         X_test.append(img)

        # get the train dataset
        expression = os.listdir(main_path + '/' + n_subName + '/train')
        for n_expression in expression:
            img = os.listdir(main_path + '/' + n_subName + '/train/' + n_expression)

            for n_img in img:
                # append the label (expression category) to the train label list
                y_train.append(int(n_expression))
                # read the image and add it to the train dataset
                img = cv2.imread(main_path + '/' + n_subName + '/train/' + n_expression + '/' + n_img)
                img = cv2.resize(img, (64, 64))
                X_train.append(img)

        # get the test dataset
        expression = os.listdir(main_path + '/' + n_subName + '/test')
        for n_expression in expression:
            img = os.listdir(main_path + '/' + n_subName + '/test/' + n_expression)

            for n_img in img:
                # append the label (expression category) to the test label list
                y_test.append(int(n_expression))
                # read the image and add it to the test dataset
                img = cv2.imread(main_path + '/' + n_subName + '/test/' + n_expression + '/' + n_img)
                img = cv2.resize(img, (64, 64))
                X_test.append(img)

        # weights path, for saving or loading model weights
        weight_path = output_path+'/' + n_subName + '.pth'


        # reset or load model weights according to the config
        model = STSTNet_Modified().to(device)
        if (config.train):
            # reset model weights
            model.apply(reset_weights)
        else:
            model.load_state_dict(torch.load(weight_path))

        # define the optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        # initialize the train data loader
        # PyTorch usually expects input data of shape (batch_size, channels, height, width), i.e. channels-first.
        # whereas OpenCV reads images in (height, width, channels) order,
        # so it must be converted with permute to the order PyTorch expects, i.e. (channels, height, width).
        X_train = torch.Tensor(X_train).permute(0, 3, 1, 2)  # adjust tensor dimensions to fit the model input
        y_train = torch.Tensor(y_train).to(dtype=torch.long)
        # Create a TensorDataset instance, a convenient PyTorch way to combine data; TensorDataset
        # Combine the input data and labels into a single object so it can be easily used with PyTorch DataLoader for batched loading during training.
        dataset_train = TensorDataset(X_train, y_train)
        train_dl = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)

        # initialize the test data loader
        X_test = torch.Tensor(X_test).permute(0, 3, 1, 2)
        y_test = torch.Tensor(y_test).to(dtype=torch.long)
        dataset_test = TensorDataset(X_test, y_test)
        test_dl = DataLoader(dataset_test, batch_size=batch_size, shuffle=True)

        # create a SummaryWriter instance before training starts
        # writer = SummaryWriter('1_My_STSTNet_train_log/'+n_subName)
        cur_acc = 0
        best_epoch = 0
        best_acc = 0
        for epoch in range(1, epochs + 1):
            # train the model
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
                    # print('train: ', torch.max(yhat, 1)[1].tolist(), y)
                    train_loss += loss.data.item() * x.size(0)
                    num_train_correct += (torch.max(yhat, 1)[1] == y).sum().item()
                    num_train_examples += x.shape[0]

                train_acc = num_train_correct / num_train_examples
                train_loss = train_loss / len(train_dl.dataset)

                # log training loss and accuracy to TensorBoard
                # writer.add_scalar('Training/Loss', train_loss, epoch)
                # writer.add_scalar('Training/Accuracy', train_acc, epoch)

            # test the model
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
                # print('test: ', torch.max(yhat, 1)[1].tolist(), y)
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

            # optional: print the loss and accuracy at specific epochs
            if epoch == 1 or epoch % 5 == 0:
                print('Epoch %3d/%3d, train loss: %5.4f, train acc: %5.4f, val loss: %5.4f, val acc: %5.4f' % (epoch, epochs, train_loss, train_acc, val_loss, val_acc))

        # if the config contains training options, save the model weights
        if (config.train):
            torch.save(model.state_dict(), weight_path)

        # predict and compute UF1 and UAR metrics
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
            'current subject UF1': cur_UF1,
            'current subject UAR': cur_UAR,
            'overall UF1 up to current subject': UF1,
            'overall UAR up to current subject': UAR,
            'overall Acc up to current subject': acc
        }
        results_df = results_df.append(result, ignore_index=True)

    # print the final evaluation results
    print('Final Evaluation: ')
    UF1, UAR = recognition_evaluation(total_gt, total_pred)
    print('UF1:', round(UF1, 4), '| UAR:', round(UAR, 4))
    print('Total Time Taken:', time.time() - t)  # print total elapsed time
    # save the results to a CSV file
    results_df.to_csv(output_path+'/test'+str(config.test_index)+'_result.csv', index=False)
    print("Results saved to "+output_path+'/test'+str(config.test_index)+'_result.csv')


# if __name__ == '__main__':
#
#     # Initialize the DataFrame to store results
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
    # initialize the DataFrame to store results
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





