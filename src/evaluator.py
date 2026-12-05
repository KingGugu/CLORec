# -*- coding = utf-8 -*-

import numpy as np


class DataAugStrategyEvaluator:
    def __init__(self, memory_size=50, window_size=5, num_ratio=1, amplify=100):
        self.memory_size = memory_size
        self.window_size = window_size
        self.num_ratio = num_ratio
        self.amplify = amplify
        self.metric_names = ['HIT@5', 'HIT@10', 'HIT@20', 'NDCG@5', 'NDCG@10', 'NDCG@20']
        # self.metric_names = ['HIT@5']
        self.metric_cur_windows = {name: [] for name in self.metric_names}
        self.metric_cur_avg_value = {name: 0.0 for name in self.metric_names}
        self.metric_last_avg_value = {name: 0.0 for name in self.metric_names}
        self.metric_memory_avg_values = {name: [] for name in self.metric_names}
        self.change_short_memory_values = {name: [] for name in self.metric_names}
        self.change_long_memory_values = {name: [] for name in self.metric_names}

    def update_metrics(self, **kwargs):
        for name in self.metric_names:
            if name not in kwargs:
                raise ValueError(f"Missing metric: {name}")
            self.metric_cur_windows[name].append(kwargs[name])
            if len(self.metric_cur_windows[name]) >= self.window_size:
                tot = 0.0
                for val in self.metric_cur_windows[name]:
                    tot += val * self.amplify
                tot = tot / self.window_size
                self.metric_cur_windows[name] = []
                self.metric_last_avg_value[name] = self.metric_cur_avg_value[name]
                self.metric_cur_avg_value[name] = tot
                self.metric_memory_avg_values[name].append(self.metric_last_avg_value[name])
                self.metric_memory_avg_values[name] = self.metric_memory_avg_values[name][-self.memory_size:]

    def get_score(self, alpha=0.5, beta=0.6):
        final_score = 0.0
        for name in self.metric_names:
            # short-term changes
            change_short = 0
            if self.metric_last_avg_value[name] > 0:
                change_short = self.metric_cur_avg_value[name] - self.metric_last_avg_value[name]
            if change_short < 0:
                change_short = 0

            # long-term change
            change_long = 0
            if len(self.metric_memory_avg_values[name]) > 1:
                change_long = self.metric_cur_avg_value[name] - sum(self.metric_memory_avg_values[name]) / len(self.metric_memory_avg_values[name])
            if change_long < 0:
                change_long = 0

            # Amplify numerical values to improve calculation accuracy
            change_short *= self.amplify
            change_long *= self.amplify

            # short-term change score
            self.change_short_memory_values[name].append(change_short)
            self.change_short_memory_values[name] = self.change_short_memory_values[name][-self.memory_size:]
            min_max = max(self.change_short_memory_values[name]) - min(self.change_short_memory_values[name])
            change_short_score = 0
            if min_max != 0:
                change_short_score = (change_short - min(self.change_short_memory_values[name])) / min_max

            # long-term change score
            self.change_long_memory_values[name].append(change_long)
            self.change_long_memory_values[name] = self.change_long_memory_values[name][-self.memory_size:]
            min_max = max(self.change_long_memory_values[name]) - min(self.change_long_memory_values[name])
            change_long_score = 0
            if min_max != 0:
                change_long_score = (change_long - min(self.change_long_memory_values[name])) / min_max

            # Score of the indicator itself
            self.metric_memory_avg_values[name].append(self.metric_cur_avg_value[name])
            min_max = max(self.metric_memory_avg_values[name]) - min(self.metric_memory_avg_values[name])
            metric_score = 0
            if min_max != 0:
                metric_score = (self.metric_cur_avg_value[name] - min(self.metric_memory_avg_values[name])) / min_max
            self.metric_memory_avg_values[name].pop()

            # alpha represents the ratio of short-term to long-term improvements
            # beta represents the ratio of indicators to improvements in the overall score
            change_score = alpha * change_short_score + (1 - alpha) * change_long_score
            name_score = beta * metric_score + (1 - beta) * change_score
            # name_score = change_short_score
            final_score += name_score

        final_score = final_score / len(self.metric_names)
        final_score = final_score * self.num_ratio

        return final_score


# example
if __name__ == "__main__":
    evaluator = DataAugStrategyEvaluator(memory_size=50, window_size=5, num_ratio=100)

    for step in range(100):
        mock_metrics = {
            'HIT@5': np.random.uniform(0.01, 0.02),
        }

        evaluator.update_metrics(**mock_metrics)
        print(mock_metrics)
        print(evaluator.metric_memory_avg_values)

        if step > 0 and step % 5 == 0:
            score = evaluator.get_score()
            print(f"Step {step + 1}:")
            print(f"  Total Score: {score:.4f}")
            print(evaluator.change_short_memory_values["HIT@5"])
            print(evaluator.change_long_memory_values["HIT@5"])
            print("-" * 40)
