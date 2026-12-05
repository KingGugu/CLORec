# -*- coding = utf-8 -*-

import random
import copy


# Implement enhancement on the sequence according to the given strategy
def aug_implement(similarity_model, input_ids, tot_intensity):
    _augment_list = aug_operators_list()
    intensity = tot_intensity[:-3]
    selected_indices = [index for index, intensity in enumerate(intensity) if 0 < intensity < 1]

    if selected_indices:
        aug_index = random.choice(selected_indices)
        op, min_val, max_val = _augment_list[aug_index]
        val = intensity[aug_index] * float(max_val - min_val) + min_val
        if op in [Insert, Substitute, Jitter]:
            op = op(similarity_model, val)
        else:
            op = op(val)
        aug_ids = op(input_ids)

        return aug_ids
    else:
        return input_ids


# Return a list of enhancement operators and their parameter ranges
def aug_operators_list():
    return [
        (Crop, 0, 1),
        (Mask, 0, 1),
        (Reorder, 0, 1),
        (Insert, 0, 1),
        (Substitute, 0, 1)
        # (Rotate, 0, 1),
        # (FrequencyBoost, 0, 1),
        # (Jitter, 0, 1),
        # (Perturb, 0, 1)
    ]


# Return the number of operators
def get_aug_type_count():
    return len(aug_operators_list())


# The following is the enhancement operator
class Crop(object):
    """Randomly crop a subseq from the original sequence"""

    def __init__(self, tao=0.2):
        self.tao = tao

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        sub_seq_length = int(self.tao * len(copied_sequence))
        # randint generate int x in range: a <= x <= b
        start_index = random.randint(0, len(copied_sequence) - sub_seq_length - 1)
        if sub_seq_length < 1:
            return [copied_sequence[start_index]]
        else:
            cropped_seq = copied_sequence[start_index:start_index + sub_seq_length]
            return cropped_seq


class Mask(object):
    """Randomly mask k items given a sequence"""

    def __init__(self, gamma=0.7):
        self.gamma = gamma

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        mask_nums = int(self.gamma * len(copied_sequence))
        mask = [0 for i in range(mask_nums)]
        mask_idx = random.sample([i for i in range(len(copied_sequence))], k=mask_nums)
        for idx, mask_value in zip(mask_idx, mask):
            copied_sequence[idx] = mask_value
        return copied_sequence


class Reorder(object):
    """Randomly shuffle a continuous sub-sequence"""

    def __init__(self, beta=0.2):
        self.beta = beta

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        sub_seq_length = int(self.beta * len(copied_sequence))
        start_index = random.randint(0, len(copied_sequence) - sub_seq_length - 1)
        sub_seq = copied_sequence[start_index:start_index + sub_seq_length]
        random.shuffle(sub_seq)
        reordered_seq = (copied_sequence[:start_index] + sub_seq +
                         copied_sequence[start_index + sub_seq_length:])
        assert len(copied_sequence) == len(reordered_seq)
        return reordered_seq


def _ensemble_sim_models(top_k_one, top_k_two):
    # only support top k = 1 case so far
    #     print("offline: ",top_k_one, "online: ", top_k_two)
    if top_k_one[0][1] >= top_k_two[0][1]:
        return [top_k_one[0][0]]
    else:
        return [top_k_two[0][0]]


class Insert(object):
    """Insert similar items every time call"""

    def __init__(self, item_similarity_model, insert_rate=0.4, max_insert_num_per_pos=1,
                 augment_threshold=14):
        self.augment_threshold = augment_threshold
        if type(item_similarity_model) is list:
            self.item_sim_model_1 = item_similarity_model[0]
            self.item_sim_model_2 = item_similarity_model[1]
            self.ensemble = True
        else:
            self.item_similarity_model = item_similarity_model
            self.ensemble = False
        self.insert_rate = insert_rate
        self.max_insert_num_per_pos = max_insert_num_per_pos

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        insert_nums = max(int(self.insert_rate * len(copied_sequence)), 1)
        insert_idx = random.sample([i for i in range(len(copied_sequence))], k=insert_nums)
        inserted_sequence = []
        for index, item in enumerate(copied_sequence):
            if index in insert_idx:
                top_k = random.randint(1, max(1, int(self.max_insert_num_per_pos / insert_nums)))
                if self.ensemble:
                    top_k_one = self.item_sim_model_1.most_similar(item,
                                                                   top_k=top_k, with_score=True)
                    top_k_two = self.item_sim_model_2.most_similar(item,
                                                                   top_k=top_k, with_score=True)
                    inserted_sequence += _ensemble_sim_models(top_k_one, top_k_two)
                else:
                    inserted_sequence += self.item_similarity_model.most_similar(item,
                                                                                 top_k=top_k)
            inserted_sequence += [item]

        return inserted_sequence


class Substitute(object):
    """Substitute with similar items"""

    def __init__(self, item_similarity_model, substitute_rate=0.1):
        if type(item_similarity_model) is list:
            self.item_sim_model_1 = item_similarity_model[0]
            self.item_sim_model_2 = item_similarity_model[1]
            self.ensemble = True
        else:
            self.item_similarity_model = item_similarity_model
            self.ensemble = False
        self.substitute_rate = substitute_rate

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        substitute_nums = max(int(self.substitute_rate * len(copied_sequence)), 1)
        substitute_idx = random.sample([i for i in range(len(copied_sequence))], k=substitute_nums)
        inserted_sequence = []
        for index in substitute_idx:
            if self.ensemble:
                top_k_one = self.item_sim_model_1.most_similar(copied_sequence[index],
                                                               with_score=True)
                top_k_two = self.item_sim_model_2.most_similar(copied_sequence[index],
                                                               with_score=True)
                substitute_items = _ensemble_sim_models(top_k_one, top_k_two)
                copied_sequence[index] = substitute_items[0]
            else:
                copied_sequence[index] = copied_sequence[index] = \
                    self.item_similarity_model.most_similar(copied_sequence[index])[0]
        return copied_sequence


class Rotate(object):
    """Rotate the sequence by a random number of steps"""

    def __init__(self, rotation_rate=0.3):
        self.rotation_rate = rotation_rate

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence being modified
        copied_sequence = copy.deepcopy(sequence)
        rotation_steps = int(self.rotation_rate * len(copied_sequence))
        if rotation_steps == 0:
            return copied_sequence

        rotation_steps = rotation_steps % len(copied_sequence)  # Ensure it's within bounds
        rotated_seq = copied_sequence[-rotation_steps:] + copied_sequence[:-rotation_steps]
        return rotated_seq


class FrequencyBoost(object):
    """Randomly duplicate items based on their frequency in the original sequence"""

    def __init__(self, boost_rate=0.2):
        self.boost_rate = boost_rate

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        item_counts = {}

        # Count occurrences of each item
        for item in copied_sequence:
            item_counts[item] = item_counts.get(item, 0) + 1

        # Determine the number of items to boost
        boost_num = int(self.boost_rate * len(copied_sequence))
        boosted_sequence = []

        # Create a list of items based on their frequencies
        frequency_items = []
        for item, count in item_counts.items():
            frequency_items.extend([item] * count)

        # Randomly select items to add to the boosted sequence
        for _ in range(boost_num):
            if frequency_items:
                boosted_item = random.choice(frequency_items)
                boosted_sequence.append(boosted_item)

        # Combine original sequence with boosted items
        return copied_sequence + boosted_sequence


class Jitter(object):
    """Randomly perturb items in the sequence to create slight variations."""

    def __init__(self, item_similarity_model, epsilon=0.1):
        self.epsilon = epsilon
        self.item_similarity_model = item_similarity_model

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence being modified
        copied_sequence = copy.deepcopy(sequence)
        jitter_sequence = []

        for item in copied_sequence:
            if random.random() < self.epsilon:
                # If condition to jitter
                if self.item_similarity_model:
                    # Replace with a similar item
                    similar_items = self.item_similarity_model.most_similar(item, top_k=1)
                    jitter_sequence.append(similar_items[0] if similar_items else item)
                else:
                    # No model provided, retain the original
                    jitter_sequence.append(item)
            else:
                jitter_sequence.append(item)

        return jitter_sequence


class Perturb(object):
    """Randomly perturb the original sequence by introducing noise in the form of missed items"""

    def __init__(self, missing_item_probability=0.5, noise_rate=0.15):
        self.noise_rate = noise_rate
        self.missing_item_probability = missing_item_probability

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        noise_num = max(int(self.noise_rate * len(copied_sequence)), 1)
        perturb_indices = random.sample(range(len(copied_sequence)), k=noise_num)

        for index in perturb_indices:
            # Randomly decide whether to introduce a noise item (i.e., replace with None)
            if random.random() < self.missing_item_probability:
                copied_sequence[index] = None  # Introduce a noise (missing item)

        # Filter out None values from the sequence
        perturbed_sequence = [item for item in copied_sequence if item is not None]

        return perturbed_sequence
