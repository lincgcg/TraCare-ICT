#!/usr/bin/python3
#-*- coding:utf-8 -*-

import scapy.all as scapy
import binascii
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
import json
import os
import csv
from sklearn.model_selection import StratifiedShuffleSplit
import numpy as np
from flowcontainer.extractor import extract
import tqdm
import random

random.seed(40)
word_path = "./traffic_corpus.txt"

def preprocess(pcap_dir):
    print("now pre-process pcap_dir is %s"%pcap_dir)
    
    packet_num = 0
    n = 0
    
    for parent,dirs,files in os.walk(pcap_dir):
        for file in files:
            if "pcapng" not in file:
                n += 1
                pcap_name = parent + "/" + file
                print("No.%d pacp is processed ... %s ..."%(n,file))
                try:
                    packets = scapy.rdpcap(pcap_name)
                except Exception as e:
                    print("Error")

                words_txt = []

                for p in packets:
                    packet_num += 1
                    word_packet = p.copy()
                    words = (binascii.hexlify(bytes(word_packet)))

                    words_string = words.decode()[76:]
                    length = len(words_string)
                    if length < 10:
                        continue
                    for string_txt in cut(words_string, int(length / 2)):
                        token_count = 0
                        sentence = cut(string_txt,1)
                        for sub_string_index in range(len(sentence)):
                            if sub_string_index != (len(sentence) - 1):
                                token_count += 1
                                if token_count > 256:
                                    break
                                else:
                                    merge_word_bigram = sentence[sub_string_index] + sentence[sub_string_index + 1]
                            else:
                                break
                            words_txt.append(merge_word_bigram)
                            words_txt.append(' ')
                        words_txt.append("\n")
                    words_txt.append("\n")

                
                result_file = open("./traffic_corpus_burst.txt", 'a')
                for words in words_txt:
                    result_file.write(words)
                result_file.close()
    print("finish preprocessing %d pcaps"%n)
    return packet_num

def cut(obj, sec):
    result = [obj[i:i+sec] for i in range(0,len(obj),sec)]
    remanent_count = len(result[0])%4
    if remanent_count == 0:
        pass
    else:
        result = [obj[i:i+sec+remanent_count] for i in range(0,len(obj),sec+remanent_count)]
    return result
