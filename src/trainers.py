# -*- coding: utf-8 -*-

import random

import numpy as np
from tqdm import tqdm
import torch
import torch.distributions as dist
from torch.optim import Adam
import torch.nn.functional as F

from data_augmentation import get_aug_type_count
from llm_chat import LLMChat
from utils import recall_at_k, ndcg_k, get_metric


class Trainer:
    def __init__(self, model, train_dataloader,
                 eval_dataloader,
                 test_dataloader,
                 args):

        self.args = args
        self.cuda_condition = torch.cuda.is_available() and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.model = model
        if self.args.model_name == 'NextItNet':
            self.model_item_embeddings = self.model.item_embedding
        else:
            self.model_item_embeddings = self.model.item_embeddings

        if self.cuda_condition:
            self.model.cuda()
        # Setting the train and test data loader
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader

        # self.data_name = self.args.data_name
        self.optim = Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        self.n_whole_level = args.n_whole_level
        print("Total Parameters:", sum([p.nelement() for p in self.model.parameters()]))

    def train(self, epoch):
        self.iteration(epoch, self.train_dataloader)

    def valid(self, epoch, full_sort=False):
        return self.iteration(epoch, self.eval_dataloader, full_sort=full_sort, train=False)

    def test(self, epoch, full_sort=False):
        return self.iteration(epoch, self.test_dataloader, full_sort=full_sort, train=False)

    def iteration(self, epoch, dataloader, full_sort=False, train=True):
        raise NotImplementedError

    def get_sample_scores(self, epoch, pred_list):
        pred_list = (-pred_list).argsort().argsort()[:, 0]
        HIT_1, NDCG_1, MRR = get_metric(pred_list, 1)
        HIT_5, NDCG_5, MRR = get_metric(pred_list, 5)
        HIT_10, NDCG_10, MRR = get_metric(pred_list, 10)
        post_fix = {
            "Epoch": epoch,
            "HIT@1": '{:.4f}'.format(HIT_1), "NDCG@1": '{:.4f}'.format(NDCG_1),
            "HIT@5": '{:.4f}'.format(HIT_5), "NDCG@5": '{:.4f}'.format(NDCG_5),
            "HIT@10": '{:.4f}'.format(HIT_10), "NDCG@10": '{:.4f}'.format(NDCG_10),
            "MRR": '{:.4f}'.format(MRR),
        }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return [HIT_1, NDCG_1, HIT_5, NDCG_5, HIT_10, NDCG_10, MRR], str(post_fix)

    def get_full_sort_score(self, epoch, answers, pred_list):
        recall, ndcg = [], []
        user_recall, user_ndcg = [], []
        for k in [5, 10, 15, 20]:
            if k == 20:
                recall_t, user_recall = recall_at_k(answers, pred_list, k)
                ndcg_t, user_ndcg = ndcg_k(answers, pred_list, k)
            else:
                recall_t, _ = recall_at_k(answers, pred_list, k)
                ndcg_t, _ = ndcg_k(answers, pred_list, k)
            recall.append(recall_t)
            ndcg.append(ndcg_t)
        post_fix = {
            "Epoch": epoch,
            "HIT@5": '{:.4f}'.format(recall[0]), "NDCG@5": '{:.4f}'.format(ndcg[0]),
            "HIT@10": '{:.4f}'.format(recall[1]), "NDCG@10": '{:.4f}'.format(ndcg[1]),
            "HIT@20": '{:.4f}'.format(recall[3]), "NDCG@20": '{:.4f}'.format(ndcg[3])
        }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return [recall[0], ndcg[0], recall[1], ndcg[1], recall[3], ndcg[3]], str(post_fix), user_recall, user_ndcg

    def save(self, file_name):
        torch.save(self.model.cpu().state_dict(), file_name)
        self.model.to(self.device)

    def load(self, file_name):
        self.model.load_state_dict(torch.load(file_name, map_location=self.device))

    def cross_entropy(self, seq_out, pos_ids, neg_ids):
        # [batch seq_len hidden_size]
        pos_emb = self.model_item_embeddings(pos_ids)
        neg_emb = self.model_item_embeddings(neg_ids)
        # [batch*seq_len hidden_size]
        pos = pos_emb.view(-1, pos_emb.size(2))
        neg = neg_emb.view(-1, neg_emb.size(2))
        seq_emb = seq_out.view(-1, self.args.hidden_size)  # [batch*seq_len hidden_size]
        pos_logits = torch.sum(pos * seq_emb, -1)  # [batch*seq_len]
        neg_logits = torch.sum(neg * seq_emb, -1)
        istarget = (pos_ids > 0).view(pos_ids.size(0) * self.model.args.max_seq_length).float()  # [batch*seq_len]
        loss = torch.sum(
            - torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget -
            torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget)

        return loss

    def cross_entropy_NextItNet(self, seq_out, pos_ids, neg_ids):
        # [batch seq_len hidden_size]
        pos_emb = self.model.item_embedding(pos_ids)
        neg_emb = self.model.item_embedding(neg_ids)

        seq_out_expanded = seq_out.unsqueeze(1).expand_as(pos_emb)

        pos_scores = torch.sum(seq_out_expanded * pos_emb, dim=2)
        neg_scores = torch.sum(seq_out_expanded * neg_emb, dim=2)

        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])

        logits = torch.cat([pos_scores, neg_scores])

        loss = F.binary_cross_entropy_with_logits(logits, labels)

        return loss

    def predict_sample(self, seq_out, test_neg_sample):
        # [batch 100 hidden_size]
        test_item_emb = self.model_item_embeddings(test_neg_sample)
        # [batch hidden_size]
        test_logits = torch.bmm(test_item_emb, seq_out.unsqueeze(-1)).squeeze(-1)  # [B 100]
        return test_logits

    def predict_full(self, seq_out):
        # [item_num hidden_size]
        test_item_emb = self.model_item_embeddings.weight
        # [batch hidden_size ]
        rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
        return rating_pred


class SASRecTrainer(Trainer):

    def __init__(self, model,
                 train_dataloader,
                 eval_dataloader,
                 test_dataloader,
                 args):
        super(SASRecTrainer, self).__init__(
            model,
            train_dataloader,
            eval_dataloader,
            test_dataloader,
            args
        )
        self.user_count = len(train_dataloader.dataset)
        self.num_aug_type = get_aug_type_count() + 2  # Two types of representation level operators
        self.llm_chat = LLMChat(args)
        self.history_hit5 = np.zeros(0)
        self.history_ndcg5 = np.zeros(0)
        self.history_hit10 = np.zeros(0)
        self.history_ndcg10 = np.zeros(0)
        self.history_hit20 = np.zeros(0)
        self.history_ndcg20 = np.zeros(0)
        self.history_choice = np.zeros((0, self.num_aug_type), dtype=int)
        self.history_intensity = np.zeros((0, self.num_aug_type))
        if self.args.random_search:
            # self.init_intensity = [random.random() for _ in range(self.num_aug_type)]
            zero_indices = set(random.sample(range(self.num_aug_type), k := random.randint(0, self.num_aug_type)))
            self.init_intensity = [0 if i in zero_indices else random.random() for i in range(self.num_aug_type)]
            print('random_intensity:\n' + str(self.init_intensity) + '\n')
            with open(self.args.log_file, 'a') as f:
                f.write('random_intensity:\n' + str(self.init_intensity) + '\n')
        else:
            self.init_intensity = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        self.intensity = self.init_intensity
        # self.intensity = [0, 0, 0, 0, 0.1, 0, 0, 0, 0]
        # self.intensity = [0, 0, 0, 0, 0, 0, 0]
        self.aug_beta = self.intensity[-2]
        # self.aug_noise_rate = self.intensity[-2]
        self.aug_dropout_prob = self.intensity[-1]
        self.aug_epoch_counter = 0

    def iteration(self, epoch, dataloader, full_sort=True, train=True):

        str_code = "train" if train else "valid"
        if train:
            self.model.train()
            rec_avg_loss = 0.0
            aug_avg_loss = 0.0
            whole_mix_avg_loss = 0.0
            # noise_avg_loss = 0.0
            joint_avg_loss = 0.0
            rec_cf_data_iter = tqdm(enumerate(dataloader), total=len(dataloader))

            for i, (rec_batch, aug_batch) in rec_cf_data_iter:
                '''
                rec_batch shape: key_name x batch_size x feature_dim
                cl_batches shape: 
                    list of n_views x batch_size x feature_dim tensors
                '''
                # 0. batch_data will be sent into the device(GPU or CPU)
                rec_batch = tuple(t.to(self.device) for t in rec_batch)
                user_id, input_ids, target_pos, target_neg, _ = rec_batch
                # Note that user_id is a index, not a real id

                # ---------- recommendation task ---------------#
                sequence_output = self.model.rec_model_encoder(input_ids)
                if self.args.model_name == 'NextItNet':
                    rec_loss = self.cross_entropy_NextItNet(sequence_output, target_pos, target_neg)
                else:
                    rec_loss = self.cross_entropy(sequence_output, target_pos, target_neg)

                # ---------- mixup augmentation ---------------
                if self.aug_beta > 0:
                    whole_mix_loss = self.whole_mix_learning(sequence_output, target_pos, target_neg, input_ids, self.aug_beta)
                else:
                    whole_mix_loss = 0

                # ---------- noise augmentation(based on SimGCL) ---------------
                # if self.aug_noise_rate > 0:
                #     sequence_output = self.model.transformer_encoder_noise(input_ids, self.aug_noise_rate)
                #     noise_loss = self.cross_entropy(sequence_output, target_pos, target_neg)
                # else:
                #     noise_loss = 0

                # Calculate the loss for the enhanced sequence as well
                aug_batch = tuple(t.to(self.device) for t in aug_batch)
                user_id, input_ids, target_pos, target_neg, _ = aug_batch

                # ---------- augmented recommendation task ---------------#
                sequence_output = self.model.rec_model_encoder_dropout(input_ids, self.aug_dropout_prob)
                if self.args.model_name == 'NextItNet':
                    aug_loss = self.cross_entropy_NextItNet(sequence_output, target_pos, target_neg)
                else:
                    aug_loss = self.cross_entropy(sequence_output, target_pos, target_neg)

                joint_loss = rec_loss + aug_loss + whole_mix_loss
                self.optim.zero_grad()
                joint_loss.backward()
                self.optim.step()

                rec_avg_loss += rec_loss.item()
                aug_avg_loss += aug_loss.item()
                whole_mix_avg_loss += whole_mix_loss
                # noise_avg_loss += noise_loss
                joint_avg_loss += joint_loss.item()

            post_fix = {
                "epoch": epoch,
                "rec_avg_loss": '{:.4f}'.format(rec_avg_loss / len(rec_cf_data_iter)),
                "aug_avg_loss": '{:.4f}'.format(aug_avg_loss / len(rec_cf_data_iter)),
                "whole_mix_avg_loss": '{:.4f}'.format(whole_mix_avg_loss / len(rec_cf_data_iter)),
                "joint_avg_loss": '{:.4f}'.format(joint_avg_loss / len(rec_cf_data_iter)),
            }

            if (epoch + 1) % self.args.log_freq == 0:
                print(str(post_fix))

            with open(self.args.log_file, 'a') as f:
                f.write(str(post_fix) + '\n')

            if self.args.auto_aug and epoch == 0:
                self.args.auto_aug_freq = self.args.noise_valid_freq
            self.aug_epoch_counter += 1
            if self.args.auto_aug and self.aug_epoch_counter % self.args.auto_aug_freq == 0:
                # Evaluation during Training
                scores, _, user_recall, _ = self.valid(epoch, full_sort=True)

                # Record the hit and ndcg situations and update them to the dataset for dynamic data augmentation
                total = len(user_recall)
                hit5 = scores[0]
                ndcg5 = scores[1]
                hit10 = scores[2]
                ndcg10 = scores[3]
                hit20 = scores[4]
                ndcg20 = scores[5]
                self.update_aug(hit5, ndcg5,
                                hit10, ndcg10,
                                hit20, ndcg20,
                                epoch)

            dataloader.dataset.update_aug(self.intensity)
            # sys.exit(0)



        else:
            rec_data_iter = tqdm(enumerate(dataloader),
                                 desc="Recommendation EP_%s:%d" % (str_code, epoch),
                                 total=len(dataloader),
                                 bar_format="{l_bar}{r_bar}")
            self.model.eval()
            pred_list = None
            if full_sort:
                answer_list = None
                for i, batch in rec_data_iter:
                    # 0. batch_data will be sent into the device(GPU or cpu)
                    batch = tuple(t.to(self.device) for t in batch)
                    user_ids, input_ids, target_pos, target_neg, answers = batch
                    recommend_output = self.model.rec_model_encoder(input_ids)
                    if self.args.model_name != 'NextItNet':
                        recommend_output = recommend_output[:, -1, :]
                    rating_pred = self.predict_full(recommend_output)

                    rating_pred = rating_pred.cpu().data.numpy().copy()
                    batch_user_index = user_ids.cpu().numpy()

                    rating_pred[self.args.train_matrix[batch_user_index].toarray() > 0] = 0

                    ind = np.argpartition(rating_pred, -20)[:, -20:]
                    arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
                    arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
                    batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]

                    if i == 0:
                        pred_list = batch_pred_list
                        answer_list = answers.cpu().data.numpy()
                    else:
                        pred_list = np.append(pred_list, batch_pred_list, axis=0)
                        answer_list = np.append(answer_list, answers.cpu().data.numpy(), axis=0)

                return self.get_full_sort_score(epoch, answer_list, pred_list)

            else:
                for i, batch in rec_data_iter:
                    # 0. batch_data will be sent into the device(GPU or cpu)
                    batch = tuple(t.to(self.device) for t in batch)
                    user_ids, input_ids, target_pos, target_neg, answers, sample_negs = batch
                    recommend_output = self.model.finetune(input_ids)
                    test_neg_items = torch.cat((answers, sample_negs), -1)
                    recommend_output = recommend_output[:, -1, :]

                    test_logits = self.predict_sample(recommend_output, test_neg_items)
                    test_logits = test_logits.cpu().detach().numpy().copy()
                    if i == 0:
                        pred_list = test_logits
                    else:
                        pred_list = np.append(pred_list, test_logits, axis=0)

                return self.get_sample_scores(epoch, pred_list)

    def whole_mix_learning(self, seq_out, pos_ids, neg_ids, input_ids, beta):
        pos_emb = self.model_item_embeddings(pos_ids)  # [batch, seq_len, emb_dim]
        neg_emb = self.model_item_embeddings(neg_ids)

        if self.args.model_name == 'NextItNet':
            seq_out = seq_out.unsqueeze(1)  # [batch, 1, hidden]
            seq_out = seq_out.expand(-1, pos_emb.size(1), -1)  # [batch, seq_len, hidden]

        mix_rec_loss = 0.0
        beta_distribution = dist.Beta(torch.tensor([beta]), torch.tensor([beta]))

        for i in range(self.n_whole_level):
            alpha = beta_distribution.sample([input_ids.shape[0]]).unsqueeze(-1).to(self.device)
            indices = torch.randperm(seq_out.shape[0])

            mixed_seq_out = alpha * seq_out + (1 - alpha) * seq_out[indices]
            mixed_pos_emb = alpha * pos_emb + (1 - alpha) * pos_emb[indices]
            mixed_neg_emb = alpha * neg_emb + (1 - alpha) * neg_emb[indices]

            # [batch, seq_len]
            mix_pos_logits = (mixed_seq_out * mixed_pos_emb).sum(dim=-1).view(-1)
            mix_neg_logits = (mixed_seq_out * mixed_neg_emb).sum(dim=-1).view(-1)

            istarget = (pos_ids > 0).view(-1).float()
            mix_rec_loss += torch.sum(
                -torch.log(torch.sigmoid(mix_pos_logits) + 1e-24) * istarget -
                torch.log(1 - torch.sigmoid(mix_neg_logits) + 1e-24) * istarget
            ) / (torch.sum(istarget) + 1e-8)

        return mix_rec_loss

    def update_aug(self, hit5, ndcg5, hit10, ndcg10, hit20, ndcg20, epoch=0):
        # Combine new data into a list for easy unified processing
        new_data_list = [hit5, ndcg5, hit10, ndcg10, hit20, ndcg20, np.array(self.intensity).reshape(1, -1)]
        history_list = [self.history_hit5, self.history_ndcg5, self.history_hit10, self.history_ndcg10,
                        self.history_hit20, self.history_ndcg20, self.history_intensity]
        # Unified processing of data updates and length control
        len_limit = self.args.llm_memory_size
        for idx, (new_data, history) in enumerate(zip(new_data_list, history_list)):
            if isinstance(new_data, (list, np.ndarray)):
                history = np.append(history, new_data) if idx < 6 else np.vstack((history, new_data))
            else:
                history = np.append(history, [new_data])
            history = history[-len_limit:] if len(history) > len_limit else history
            history_list[idx] = history

        self.history_hit5, self.history_ndcg5, self.history_hit10, self.history_ndcg10, \
            self.history_hit20, self.history_ndcg20, self.history_intensity = history_list

        self.llm_chat.update_input(self.user_count,
                                   hit5, ndcg5,
                                   hit10, ndcg10,
                                   hit20, ndcg20,
                                   self.history_hit5, self.history_ndcg5,
                                   self.history_hit10, self.history_ndcg10,
                                   self.history_hit20, self.history_ndcg20,
                                   self.history_intensity, epoch)

        # Perform LLM operation after the end of the last epoch of each round
        if self.aug_epoch_counter % self.args.auto_aug_freq == 0:
            if self.args.use_reflection:
                self.llm_chat.reflection()  # reflection
            next_intensity = self.llm_chat.get_llm_result()  # Retrieve parameter updates from LLM
            if not next_intensity:
                # next_intensity = self.intensity
                next_intensity = self.init_intensity
            self.aug_epoch_counter = 0
        else:
            next_intensity = self.intensity

        self.intensity = np.array(next_intensity)
        print('final_intensity: ', self.intensity)
        self.aug_beta = self.intensity[-2]
        # self.aug_noise_rate = self.intensity[-2]
        self.aug_dropout_prob = self.intensity[-1]

        # print("beta:", self.aug_beta, " noise_rate:", self.aug_noise_rate, " dropout_prob:", self.aug_dropout_prob)

