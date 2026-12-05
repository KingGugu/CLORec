# -*- coding = utf-8 -*-

from openai import OpenAI, NotFoundError, InternalServerError
from openai import BadRequestError
from openai import RateLimitError
from anthropic import Anthropic
import json
import time
import random
import math

from evaluator import DataAugStrategyEvaluator
from utils import Logger


class LLMChat:
    def __init__(self, args):
        self.args = args
        self.user_count = 0
        self.hit_5 = 0
        self.ndcg_5 = 0
        self.hit_10 = 0
        self.ndcg_10 = 0
        self.hit_20 = 0
        self.ndcg_20 = 0
        self.history_hit_5 = []
        self.history_ndcg_5 = []
        self.history_hit_10 = []
        self.history_ndcg_10 = []
        self.history_hit_20 = []
        self.history_ndcg_20 = []
        self.history_operator_parameters = []
        self.last_operator_parameters = []
        self.last_answer = ""
        self.cot_answer = ""
        self.target_task = ""
        self.task_answers = []
        self.answers_score = 0
        self.history_answers_score = []
        self.init_intensity = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        self.epoch = 0
        self.accumulator = 0  # Accumulated value, used to adjust probability and request LLM waiting time
        self.reflection_window = 1  # Window size for reflection
        self.reflection_experience = ""
        self.reflection_experience_summary = ""
        # self.freq = self.args.auto_aug_freq
        self.freq = 1
        self.evaluator = DataAugStrategyEvaluator(memory_size=self.freq * self.args.evaluator_memory_size,
                                                  window_size=self.freq,
                                                  num_ratio=100)  # evaluator
        self.beta_start = 0.1  # Lower limit of dynamic ratio
        self.beta_end = 0.9  # Upper limit of dynamic ratio
        # self.beta_start = 1
        # self.beta_end = 1
        self.beta_cur = self.beta_start
        self.beta_step = 0.2  # Step size of dynamic ratio
        self.reflection_warmup = 0  # Reflection warmup epochs
        self.warmup = self.args.warmup_number  # warmup frequency
        self.warmup_counter = 0
        self.warmup_done = False
        self.history_window = self.args.llm_history_window_size
        self.random_noise_counter = 0
        self.random_noise_freq = self.args.random_noise_freq
        self.random_noise_stop = self.args.random_noise_stop_epoch
        # self.messages = []
        if 'claude' in self.args.llm_model:
            self.llm_client = Anthropic(api_key=self.args.llm_api_key,
                                        base_url=self.args.llm_base_url)
        else:
            self.llm_client = OpenAI(api_key=self.args.llm_api_key,
                                     base_url=self.args.llm_base_url)

        self.logger = Logger(self.args)  # logger
        self.stored_aug_freq = self.args.auto_aug_freq

    def update_input(self, user_count, hit_5, ndcg_5,
                     hit_10, ndcg_10, hit_20, ndcg_20,
                     history_hit_5, history_ndcg_5,
                     history_hit_10, history_ndcg_10,
                     history_hit_20, history_ndcg_20,
                     history_operator_parameters, epoch=0):
        self.user_count = user_count
        self.hit_5 = hit_5
        self.ndcg_5 = ndcg_5
        self.hit_10 = hit_10
        self.ndcg_10 = ndcg_10
        self.hit_20 = hit_20
        self.ndcg_20 = ndcg_20
        self.history_hit_5 = history_hit_5.tolist()
        self.history_ndcg_5 = history_ndcg_5.tolist()
        self.history_hit_10 = history_hit_10.tolist()
        self.history_ndcg_10 = history_ndcg_10.tolist()
        self.history_hit_20 = history_hit_20.tolist()
        self.history_ndcg_20 = history_ndcg_20.tolist()
        self.history_operator_parameters.append(history_operator_parameters.tolist()[-1])
        self.epoch = epoch
        metrics = {
            'HIT@5': self.hit_5, 'HIT@10': self.hit_10, 'HIT@20': self.hit_20,
            'NDCG@5': self.ndcg_5, 'NDCG@10': self.ndcg_10, 'NDCG@20': self.ndcg_20
        }
        self.evaluator.update_metrics(**metrics)

    def get_input(self):
        result = ""
        result += "hit_5=" + str(self.hit_5) + ", "
        result += "ndcg_5=" + str(self.ndcg_5) + ", "
        result += "hit_10=" + str(self.hit_10) + ", "
        result += "ndcg_10=" + str(self.ndcg_10) + ", "
        result += "hit_20=" + str(self.hit_20) + ", "
        result += "ndcg_20=" + str(self.ndcg_20) + ", "
        result += "history_hit_5=" + json.dumps(self.history_hit_5) + ", "
        result += "history_ndcg_5=" + json.dumps(self.history_ndcg_5) + ", "
        result += "history_hit_10=" + json.dumps(self.history_hit_10) + ", "
        result += "history_ndcg_10=" + json.dumps(self.history_ndcg_10) + ", "
        result += "history_hit_20=" + json.dumps(self.history_hit_20) + ", "
        result += "history_ndcg_20=" + json.dumps(self.history_ndcg_20) + ", "
        result += "history_operator_parameters=" + json.dumps(self.history_operator_parameters) + ", "
        result += "epoch=" + str(self.epoch)
        # print(result)
        return result

    def get_prompt(self, question_file):
        with open(question_file, 'r') as file:
            data = json.load(file)

        if "real_input" in data:
            data["real_input"] = self.get_input()
            # with open(self.args.log_file, 'a') as f:
            #    f.write("real_input: " + self.get_input() + '\n')
        if "output_format" in data and "output_example" in data["output_format"] and self.last_operator_parameters:
            new_dict = {"operator_parameters": self.last_operator_parameters}
            correct_json_str = json.dumps(new_dict)
            data["output_format"]["output_example"] = correct_json_str
        if "history" in data and "history_decisions" in data["history"]:
            data["history"]["history_decisions"]["operator_parameters"] = self.history_operator_parameters[-10:]
        if "history" in data and "history_performance" in data["history"]:
            data["history"]["history_decisions"]["hit@5"] = self.history_hit_5[-10:]
            data["history"]["history_decisions"]["ndcg@5"] = self.history_ndcg_5[-10:]
            data["history"]["history_decisions"]["hit@10"] = self.history_hit_10[-10:]
            data["history"]["history_decisions"]["ndcg@10"] = self.history_ndcg_10[-10:]
            data["history"]["history_decisions"]["hit@20"] = self.history_hit_20[-10:]
            data["history"]["history_decisions"]["ndcg@20"] = self.history_ndcg_20[-10:]
        if "chain_of_thought" in data:
            data["chain_of_thought"] = self.cot_answer
        if "target_task" in data:
            data["target_task"] = self.target_task
        if "task_answers" in data:
            data["task_answers"] = self.task_answers
        if "answers_score" in data:
            data["answers_score"] = self.answers_score
        if "reflection_experience" in data:
            data["reflection_experience"] = self.reflection_experience_summary
        if "history_answers_score" in data:
            data["history_answers_score"] = self.history_answers_score
        if "answer_content" in data:
            data["answer_content"] = self.reflection_experience

        json_str = json.dumps(data, indent=4)
        # print(json_str)
        return json_str

    def get_llm_result(self):
        # warmup
        if self.warmup_counter < self.warmup:
            self.warmup_counter += 1
            # return [random.random() for _ in range(7)]
            self.logger.write_log("---warm up result---")
            self.args.auto_aug_freq = self.args.noise_valid_freq
            return [round(random.random(), 2) for _ in range(7)]

        # 正常窗口
        self.args.auto_aug_freq = self.stored_aug_freq

        # 可变插入频率
        if self.args.stage1_stop_epoch <= self.epoch < self.args.stage2_stop_epoch:
            self.random_noise_freq = self.args.stage2_noise_freq
        elif self.epoch >= self.args.stage2_stop_epoch:
            self.random_noise_freq = self.args.stage3_noise_freq

        # Variable window, randomly inserted
        self.random_noise_counter += 1
        if (self.random_noise_counter % self.random_noise_freq == 0 and self.epoch < self.random_noise_stop):
            self.logger.write_log("---random noise result---")
            self.args.auto_aug_freq = self.args.noise_valid_freq
            self.random_noise_counter = 0
            # if random.random() < 0.3:
            #     return [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
            return [round(random.random(), 2) for _ in range(7)]

        if self.epoch >= self.args.stage2_stop_epoch:
            self.args.auto_aug_freq = self.args.noise_valid_freq
        try:
            result = self.llm_get_response(prompt=self.get_prompt_string())

        except BadRequestError as e:
            self.logger.write_log("---BadRequestError---")
            self.logger.write_log(e)
            return self.init_intensity
        except RateLimitError as e:
            self.logger.write_log("---RateLimitError---")
            self.logger.write_log(e)
            return self.init_intensity
        except NotFoundError as e:
            self.logger.write_log("---NotFoundError---")
            self.logger.write_log(e)
            time.sleep(300)
            return self.init_intensity
        except InternalServerError as e:
            self.logger.write_log("---InternalServerError---")
            self.logger.write_log(e)
            time.sleep(300)
            return self.init_intensity

        # self.messages.append({"role": "assistant", "content": result})
        self.last_answer = result
        self.logger.write_log("\nLLM: ", result, "\n")
        # print("\nLLM: ", result, "\n")
        # with open(self.args.log_file, 'a') as f:
        #     f.write("LLM: " + result + '\n')
        start_index = result.find('{')
        end_index = result.rfind('}')
        if start_index != -1 and end_index != -1:
            json_str = result[start_index:end_index + 1]
            try:
                data_dict = json.loads(json_str)
                operator_parameters_array = data_dict["operator_parameters"]
                if len(operator_parameters_array) < 7:
                    operator_parameters_array = self.init_intensity
                if len(operator_parameters_array) > 7:
                    operator_parameters_array = operator_parameters_array[:7]
                # Handling null and values less than 0
                for i in range(len(operator_parameters_array)):
                    if operator_parameters_array[i] is None or (
                            isinstance(operator_parameters_array[i], (int, float)) and operator_parameters_array[
                        i] < 0):
                        operator_parameters_array[i] = 0
                self.last_operator_parameters = operator_parameters_array
                return operator_parameters_array
            except json.JSONDecodeError as e:
                self.logger.write_log(f"Error parsing JSON: {e}")
                # return self.last_operator_parameters
                return self.init_intensity
        else:
            self.logger.write_log("No valid JSON format content found")
            # return self.last_operator_parameters
            return self.init_intensity

    def reflection(self):
        print("===beta:", self.beta_cur)
        # Obtain and update scores
        self.answers_score = self.evaluator.get_score(alpha=0.5, beta=self.beta_cur)
        self.answers_score = round(self.answers_score, 2)

        if self.epoch < self.reflection_warmup:
            return
        self.beta_cur += self.beta_step
        if self.beta_cur > self.beta_end:
            self.beta_cur = self.beta_end
        if self.beta_cur < self.beta_start:
            self.beta_cur = self.beta_start
        try:
            self.task_answers = self.task_answers[-self.reflection_window:]

            self.logger.write_log("\nEval_Score: ", str(self.answers_score), "\n")

            self.history_answers_score.append(self.answers_score)

        except BadRequestError as e:
            self.logger.write_log("---BadRequestError-LLM_Eval---")
            self.logger.write_log(e)
        except RateLimitError as e:
            self.logger.write_log("---RateLimitError-LLM_Eval---")
            self.logger.write_log(e)
        except NotFoundError as e:
            self.logger.write_log("---NotFoundError-LLM_Eval---")
            self.logger.write_log(e)
            time.sleep(300)
        except InternalServerError as e:
            self.logger.write_log("---InternalServerError-LLM_Eval---")
            self.logger.write_log(e)
            time.sleep(300)

    def llm_get_response(self, prompt, temperature=1, top_p=1, max_token=4096, wait_time=8):
        self.random_wait(wait_time)
        if 'claude' in self.args.llm_model:
            message = self.llm_client.messages.create(
                model=self.args.llm_model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_token,
                temperature=temperature,
                top_p=top_p
            )
            return message.content[0].text.strip()
        response = self.llm_client.chat.completions.create(
            model=self.args.llm_model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_token,
            temperature=temperature,
            top_p=top_p
        )
        return response.choices[0].message.content.strip()

    def random_wait(self, upper_bound):
        base_prob = max(0.05, 0.6 - self.accumulator * 0.05)
        if random.random() < base_prob:
            wait_time = random.uniform(0, 0.5)
        else:
            shape = max(0.1, 1.5 - self.accumulator * 0.1)

            exp_value = random.expovariate(shape)
            normalized = 1 - math.exp(-exp_value)

            wait_time = 0.5 + (upper_bound - 0.5) * normalized
        self.logger.write_log(f"等待 {wait_time:.2f} 秒")
        time.sleep(wait_time)

        if wait_time >= upper_bound * 0.95:
            self.accumulator = 0
        else:
            self.accumulator += 1

        return wait_time

    def get_prompt_string(self):
        with open('prompts/prompt_neo_cot_01.txt', 'r', encoding='utf-8') as file:
            prompt = file.read()
        if self.warmup_counter >= self.warmup and not self.warmup_done:
            # Remove the first two outliers
            if (self.warmup_counter - 2) * self.freq >= 0:
                self.history_operator_parameters = self.history_operator_parameters[(2 * self.freq):]
            if (self.warmup_counter - 2) >= 0:
                self.history_answers_score = self.history_answers_score[2:]
            self.warmup_done = True
            # print("check1")
        if len(self.history_operator_parameters) > self.history_window * self.freq:
            self.history_operator_parameters = self.history_operator_parameters[-self.history_window * self.freq:]
            # print("check2")
        if len(self.history_answers_score) > self.history_window:
            self.history_answers_score = self.history_answers_score[-self.history_window:]
            # print("check3")
        for i in range(0, self.history_window):
            j = i * self.freq
            if i >= len(self.history_answers_score) or j >= len(self.history_operator_parameters):
                break
            prompt += str(i + 1) + '. "operator_parameters":' + str(self.history_operator_parameters[j]) + \
                      ' "evaluate_score":' + str(self.history_answers_score[i]) + '\n'
        self.logger.write_log('------prompt------\n', prompt, '\n------prompt------\n')
        return prompt

