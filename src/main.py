# -*- coding: utf-8 -*-

import os
import sys

import torch
import argparse
import time
import numpy as np
import random

from models import SASRecModel, OfflineItemSimilarity, GRU4Rec, FMLPRecModel, NextItNetModel
from datasets import SASRecDataset
from timer import Timer
from trainers import SASRecTrainer
from utils import EarlyStopping, get_user_seqs, check_path, set_seed, Logger
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler


def redacted_args(args):
    values = vars(args).copy()
    values['llm_api_key'] = '[REDACTED]'
    return argparse.Namespace(**values)


def show_args_info(args):
    print(f"--------------------Configure Info:------------")
    with open(args.log_file, 'a') as f:
        for arg, value in vars(redacted_args(args)).items():
            info = f"{arg:<30} : {str(value):>35}"
            print(info)
            f.write(info + '\n')


def main():
    timer = Timer()
    timer.start()
    parser = argparse.ArgumentParser()
    run_time = time.strftime('%Y_%m_%d-%H_%M_%S', time.localtime())
    # system args
    parser.add_argument('--data_dir', default='../data/', type=str)
    parser.add_argument('--output_dir', default='output/', type=str)
    parser.add_argument('--data_name', default='Beauty', type=str)
    # parser.add_argument('--data_name', default='Sports_and_Outdoors', type=str)
    parser.add_argument('--do_eval', action='store_true')
    parser.add_argument('--eval_checkpoint_path', default=None, type=str,
                        help='Checkpoint to load when --do_eval is set')
    parser.add_argument('--model_idx', default=1, type=int, help="model idenfier 10, 20, 30...")
    parser.add_argument("--gpu_id", type=str, default="0", help="gpu_id")
    parser.add_argument("--no_cuda", action="store_true")

    # model args
    parser.add_argument("--model_name", default='SASRec', type=str)
    parser.add_argument("--hidden_size", type=int, default=64, help="hidden size of transformer model")
    parser.add_argument("--num_hidden_layers", type=int, default=2, help="number of layers")
    parser.add_argument('--num_attention_heads', default=2, type=int)
    parser.add_argument('--hidden_act', default="gelu", type=str)  # gelu relu
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.5, help="attention dropout p")
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5, help="hidden dropout p")
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument('--max_seq_length', default=50, type=int)

    # train args
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight_decay of adam")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate of adam")
    parser.add_argument("--batch_size", type=int, default=256, help="number of batch_size")
    # parser.add_argument("--batch_size", type=int, default=3, help="number of batch_size")
    parser.add_argument("--epochs", type=int, default=500, help="number of epochs")
    parser.add_argument("--patience", type=int, default=20, help="early stop patience")
    parser.add_argument("--log_freq", type=int, default=1, help="per epoch print res")
    parser.add_argument("--seed", default=2026, type=int)
    parser.add_argument("--no_filters", action="store_true",
                        help="if no filters, filter layers transform to self-attention")
    parser.add_argument("--star_test", default=200, type=int)

    # augmentation args
    parser.add_argument("--auto_aug", default=True, action='store_false')
    parser.add_argument("--random_search", default=False, action='store_true')  # Random Search
    parser.add_argument("--no_pretrain", default=False, action='store_true')

    parser.add_argument("--pretrain_checkpoint_path",
                        default='./pretrain_model/SASRec-Beauty-1-400.pt', type=str)  # Pretrained model
    parser.add_argument('--similarity_model_name', default='ItemCF_IUF', type=str,
                        help="Method to generate item similarity score. choices: \
                            Random, ItemCF, ItemCF_IUF(Inverse user frequency), Item2Vec")  # Similarity calculation
    parser.add_argument('--n_whole_level', default=1, type=int, metavar='N',
                        help='Number of whole level mix learning.')  # whole_mix_up
    parser.add_argument("--auto_aug_freq", default=10, type=int)
    parser.add_argument("--llm_memory_size", default=50, type=int)
    parser.add_argument("--use_reflection", action='store_true', default=True)

    parser.add_argument("--warmup_number", default=6, type=int)
    parser.add_argument("--evaluator_memory_size", default=15, type=int)
    parser.add_argument("--llm_history_window_size", default=10, type=int)
    # random noise setup
    parser.add_argument("--random_noise_freq", default=3, type=int)
    parser.add_argument("--stage2_noise_freq", default=3, type=int)
    parser.add_argument("--stage3_noise_freq", default=5, type=int)
    parser.add_argument("--random_noise_stop_epoch", default=200, type=int)  # Boundary line with or without disturbance

    parser.add_argument("--stage1_stop_epoch", default=2000, type=int)
    parser.add_argument("--stage2_stop_epoch", default=2000, type=int)

    parser.add_argument("--noise_valid_freq", default=5, type=int)  # Warm up, random noise, and number of epochs used for each group during validation

    parser.add_argument('--llm_model', default='gpt-4.1', type=str)

    # Environment variables avoid putting credentials in shell commands.
    parser.add_argument('--llm_api_key', default=os.getenv('CLOREC_LLM_API_KEY', 'example'), type=str)
    parser.add_argument('--llm_base_url', default=os.getenv('CLOREC_LLM_BASE_URL', 'example'), type=str)

    args = parser.parse_args()
    if args.do_eval:
        if not args.eval_checkpoint_path:
            parser.error('--do_eval requires --eval_checkpoint_path')
        if not os.path.isfile(args.eval_checkpoint_path):
            parser.error('--eval_checkpoint_path must point to an existing file')
    args_str = f'{args.model_name}-{args.data_name}-{args.model_idx}-aug={args.auto_aug}-{run_time}'
    check_path(args.output_dir)
    args.log_file = os.path.join(args.output_dir, args_str + '.txt')
    if not args.random_search:
        set_seed(args.seed)
    else:
        seed = random.randint(0, 10000)
        set_seed(seed)
        print('seed:' + str(seed) + '\n')
        with open(args.log_file, 'a') as f:
            f.write('seed:' + str(seed) + '\n')

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    args.data_file = args.data_dir + args.data_name + '.txt'
    user_seq, max_item, valid_rating_matrix, test_rating_matrix = get_user_seqs(args.data_file, args)
    args.item_size = max_item + 2

    # save model args
    # args_str = f'{args.model_name}-{args.data_name}-{args.model_idx}-aug={args.auto_aug}-{run_time}'
    # args.log_file = os.path.join(args.output_dir, args_str + '.txt')
    show_args_info(args)
    with open(args.log_file, 'a') as f:
        f.write(str(redacted_args(args)) + '\n')

    logger = Logger(args)

    # set item score in train set to `0` in validation
    args.train_matrix = valid_rating_matrix

    # save model
    checkpoint = args_str + '.pt'
    args.checkpoint_path = os.path.join(args.output_dir, checkpoint)

    # -----------   pre-computation for item similarity   ------------ #
    args.similarity_model_path = os.path.join(args.data_dir,
                                              args.data_name + '_' + args.similarity_model_name + '_similarity.pkl')

    offline_similarity_model = OfflineItemSimilarity(data_file=args.data_file,
                                                     similarity_path=args.similarity_model_path,
                                                     model_name=args.similarity_model_name,
                                                     dataset_name=args.data_name)
    args.offline_similarity_model = offline_similarity_model

    # training data for node classification
    train_dataset = SASRecDataset(args, user_seq, data_type='train')
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size)

    eval_dataset = SASRecDataset(args, user_seq, data_type='valid')
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.batch_size)

    test_dataset = SASRecDataset(args, user_seq, data_type='test')
    test_sampler = SequentialSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size)

    base_model_name = args.model_name
    if base_model_name == 'SASRec':
        model = SASRecModel(args=args)
    elif base_model_name == 'GRU4Rec':
        model = GRU4Rec(args=args)
    elif base_model_name == 'FMLP-Rec':
        model = FMLPRecModel(args=args)
    elif base_model_name == 'NextItNet':
        model = NextItNetModel(args=args)
    else:
        base_model_missing_info = f'Base model {base_model_name} does not exist!'
        print(base_model_missing_info)
        with open(args.log_file, 'a') as f:
            f.write(base_model_missing_info + '\n')
        sys.exit(0)

    trainer = SASRecTrainer(model, train_dataloader, eval_dataloader,
                            test_dataloader, args)

    if args.do_eval:
        trainer.args.train_matrix = test_rating_matrix
        trainer.load(args.eval_checkpoint_path)
        print(f'Load model from {args.eval_checkpoint_path} for test!')
        scores, result_info, _, _ = trainer.test(0, full_sort=True)

    else:
        if not args.no_pretrain:
            trainer.model.load_state_dict(torch.load(args.pretrain_checkpoint_path))  # 预训练
        early_stopping = EarlyStopping(args.checkpoint_path, patience=args.patience, verbose=True)
        for epoch in range(args.epochs):
            trainer.train(epoch)
            if epoch > args.star_test:
                scores, _, _, _ = trainer.valid(epoch, full_sort=True)
                early_stopping(np.array(scores[2:]), trainer.model)  # HIT@10 NDCG@10 HIT@20 NDCG@20
                if early_stopping.early_stop:
                    print("Early stopping")
                    break
        trainer.args.train_matrix = test_rating_matrix
        # load the best model
        trainer.model.load_state_dict(torch.load(args.checkpoint_path))
        scores, result_info, _, _ = trainer.test(0, full_sort=True)

    with open(args.log_file, 'a') as f:
        f.write(args_str + '\n')
        f.write(result_info + '\n')

    total_elapsed_time = timer.get_elapsed_time()
    logger.write_log(total_elapsed_time)
    logger.write_log('Finish training')


if __name__ == '__main__':
    main()
