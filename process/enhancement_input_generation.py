import psutil
import mmap
import numpy as np
import json
import os
import time
import pickle
import binascii
from sklearn.model_selection import StratifiedShuffleSplit
import pandas as pd
import scapy.all as scapy
from scipy.stats import skew,kurtosis
import sys
import csv
csv.field_size_limit(sys.maxsize)
import copy
import tqdm
import random
import shutil
import argparse
from scapy.utils import PcapReader

def cut(obj, sec):
    result = [obj[i:i+sec] for i in range(0,len(obj),sec)]
    try:
        remanent_count = len(result[0])%4
    except Exception as e:
        remanent_count = 0
        print(1)
    if remanent_count == 0:
        pass
    else:
        result = [obj[i:i+sec+remanent_count] for i in range(0,len(obj),sec+remanent_count)]
    return result

def bigram_generation(packet_datagram, packet_len, flag=True, num_interval=2):
    result = ''
    generated_datagram = cut(packet_datagram,1)
    token_count = 0

    for sub_string_index in range(0,len(generated_datagram),num_interval):
        if sub_string_index != (len(generated_datagram) - 1):
            token_count += num_interval
            if token_count > packet_len:
                break
            else:
                merge_word_bigram = generated_datagram[sub_string_index] + generated_datagram[sub_string_index + 1]
        else:
            break
        result += merge_word_bigram
        result += ' '
    if flag == True:
        result = result.rstrip()
    
    return result

def get_feature_packet(label_pcap):
        
    if os.path.getsize(label_pcap) == 0:
        print("Current File Size = 0 !")
        return -1
    
    feature_data = []
    pcap_reader = PcapReader(label_pcap)
    packet_data_string = ''
    flow_data_string = ''
    
    num_packet = 0
    for packet in pcap_reader:
        
        if 'Ethernet' in packet:
            packet['Ethernet'].src = "00:00:00:00:00:00"
            packet['Ethernet'].det = "00:00:00:00:00:00"
        if 'IP' in packet:
            packet['IP'].src = "0.0.0.0"
            packet['IP'].dst = "0.0.0.0"
        if 'TCP' in packet: 
            packet['TCP'].sport = 0
            packet['TCP'].dport = 0
        
        packet_data = packet
        data = (binascii.hexlify(bytes(packet_data)))
        packet_string = data.decode()
        new_packet_string = packet_string[0:]
        
        packet_data_string = bigram_generation(new_packet_string, packet_len=128, flag = True, num_interval = 2)
        
        flow_data_string += packet_data_string
        flow_data_string += " "
        
        num_packet += 1
        if num_packet >= 32:
            break

    flow_data_string = flow_data_string.rstrip()

    return flow_data_string

def enhancement_input_generation(cluster_tsv, output_tsv):
    df = pd.read_csv(cluster_tsv, sep='\t')
    df['text_a'] = df['filename'].apply(get_feature_packet)
    df = df[['text_a', 'cluster']]
    df.to_csv(output_tsv, sep='\t', index=False)
