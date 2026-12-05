# -*- coding: utf-8 -*-

import torch
import copy

from data_augmentation import aug_implement
from utils import neg_sample
from torch.utils.data import Dataset


class SASRecDataset(Dataset):

    def __init__(self, args, user_seq, test_neg_items=None, data_type='train'):
        self.args = args
        self.user_seq = user_seq
        self.test_neg_items = test_neg_items
        self.data_type = data_type
        self.max_len = args.max_seq_length
        self.user_count = len(user_seq)
        self.aug_implement = aug_implement
        self.intensity = []
        # self.intensity = [0, 0, 0, 0, 0.1, 0, 0, 0, 0]

    # Perform data augmentation, input the original sequence, return the enhanced sequence
    def _auto_data_augmentation(self, input_ids):
        return self.aug_implement(self.args.offline_similarity_model, input_ids, self.intensity)

    # Update the history information, called by the trainer during training
    def update_aug(self, next_intensity):
        self.intensity = next_intensity

    def _data_sample_rec_task(self, user_id, items, input_ids, target_pos, answer):
        # make a deep copy to avoid original sequence be modified
        copied_input_ids = copy.deepcopy(input_ids)
        target_neg = []
        seq_set = set(items)
        for _ in copied_input_ids:
            target_neg.append(neg_sample(seq_set, self.args.item_size))

        pad_len = self.max_len - len(copied_input_ids)
        copied_input_ids = [0] * pad_len + copied_input_ids
        target_pos = [0] * pad_len + target_pos
        target_neg = [0] * pad_len + target_neg

        copied_input_ids = copied_input_ids[-self.max_len:]
        target_pos = target_pos[-self.max_len:]
        target_neg = target_neg[-self.max_len:]

        # print("copied_input_ids", len(copied_input_ids))
        # print("target_pos", len(target_pos))

        assert len(copied_input_ids) == self.max_len
        assert len(target_pos) == self.max_len
        assert len(target_neg) == self.max_len

        cur_rec_tensors = (
            torch.tensor(user_id, dtype=torch.long),  # user_id for testing
            torch.tensor(copied_input_ids, dtype=torch.long),
            torch.tensor(target_pos, dtype=torch.long),
            torch.tensor(target_neg, dtype=torch.long),
            torch.tensor(answer, dtype=torch.long),
        )

        return cur_rec_tensors

    def __getitem__(self, index):

        user_id = index
        items = self.user_seq[index]

        assert self.data_type in {"train", "valid", "test"}

        # [0, 1, 2, 3, 4, 5, 6]
        # train [0, 1, 2, 3]
        # target [1, 2, 3, 4]

        # valid [0, 1, 2, 3, 4]
        # answer [5]

        # test [0, 1, 2, 3, 4, 5]
        # answer [6]

        if self.data_type == "train":
            original_ids = items[:-2]
            aug_ids = self._auto_data_augmentation(original_ids)
            adjusted_original_ids = [0] * self.max_len + original_ids
            aug_input_ids = aug_ids[:-1]
            # aug_target_pos = aug_ids[1:]
            aug_target_pos = adjusted_original_ids[1:]
            input_ids = items[:-3]
            target_pos = items[1:-2]
            # answer = [items[-3]]
            answer = [0]  # no use

        elif self.data_type == 'valid':
            input_ids = items[:-2]
            target_pos = items[1:-1]
            answer = [items[-2]]

        else:
            input_ids = items[:-1]
            target_pos = items[1:]
            answer = [items[-1]]

        # Use data augmentation during training
        if self.data_type == "train":
            cur_rec_tensors_aug = self._data_sample_rec_task(user_id, items, aug_input_ids,
                                                             aug_target_pos, answer)
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids,
                                                         target_pos, answer)
            return cur_rec_tensors, cur_rec_tensors_aug
        else:
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids,
                                                         target_pos, answer)

        return cur_rec_tensors

    def __len__(self):
        return len(self.user_seq)
