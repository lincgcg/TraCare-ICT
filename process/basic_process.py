#!/usr/bin/python3
#-*- coding:utf-8 -*-

import os
import sys
import copy
import tqdm
import scapy.all as scapy
from scapy.all import wrpcap
from datetime import datetime
from scapy.utils import PcapReader


## pcapng 2 pcap
def pcapng2pcap(Raw_path, pcapng2pcap_path):
    
    print("Begin to convert pcapng to pcap.")

    for _parent,_dirs,_files in os.walk(Raw_path):
        for _dir in _dirs:
            print("currently processing %s" % _dir)
            current_path = os.path.join(_parent, _dir)
            target_path = os.path.join(pcapng2pcap_path, _dir)
            
            if not os.path.exists(target_path):
                print("[pcapng2pcap] : Creating target dir %s" % target_path)
                os.makedirs(target_path)
            
            for parent,dirs,files in os.walk(current_path):
                for file in files:
                    pcapng_file = os.path.join(current_path, file)
                    pcap_file = os.path.join(target_path, file)
                    pcap_file = pcap_file.replace('.pcapng','.pcap')
                    cmd = "tshark -r %s -w %s -F libpcap"
                    command = cmd%(pcapng_file, pcap_file)
                    os.system(command)

    print("Finish convert pcapng to pcap")


## split pcap by timestamp
def temporal_split(Raw_path, sliced_path_before, sliced_path_after, timestamp):
    
    print("Begin to split pcap as session flows.") 
    
    for _parent,_dirs,_files in os.walk(Raw_path):
        for _dir in _dirs:
            print("currently processing %s" % _dir)
            current_path = os.path.join(_parent, _dir)
            target_path_before = os.path.join(sliced_path_before, _dir)
            target_path_after = os.path.join(sliced_path_after, _dir)
            
            if not os.path.exists(target_path_before):
                print("[sliced] : Creating target dir %s" % target_path_before)
                os.makedirs(target_path_before)
            
            if not os.path.exists(target_path_after):
                print("[sliced] : Creating target dir %s" % target_path_after)
                os.makedirs(target_path_after)

            for parent,dirs,files in os.walk(current_path):
                for file in files:
                    
                    split_time = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
                    
                    pcap_file = os.path.join(current_path, file)
                    packets = PcapReader(pcap_file)
                    
                    before_packets = []
                    after_packets = []
                    
                    for packet in packets:
                        packet_time = datetime.fromtimestamp(packet.time)
                        
                        if packet_time < split_time:
                            before_packets.append(packet)
                        else:
                            after_packets.append(packet)
                    
                    before_pcap =  os.path.join(target_path_before, file.replace('.pcap','_before.pcap'))
                    after_pcap =  os.path.join(target_path_after, file.replace('.pcap','_after.pcap'))

                    wrpcap(before_pcap, before_packets)
                    wrpcap(after_pcap, after_packets)

    print("Finish split pcap by timestamp")

## split pcap by 5-tuple
def split_pcap(Raw_path, sliced_path):
    
    print("Begin to split pcap as session flows.") 
    
    for _parent,_dirs,_files in os.walk(Raw_path):
        for _dir in _dirs:
            print("currently processing %s" % _dir)
            current_path = os.path.join(_parent, _dir)
            target_path = os.path.join(sliced_path, _dir)
            
            if not os.path.exists(target_path):
                print("[sliced] : Creating target dir %s" % target_path)
                os.makedirs(target_path)

            for parent,dirs,files in os.walk(current_path):
                for file in files:
                    pcap_file = os.path.join(current_path, file)
                    cmd = "mono ./process/SplitCap.exe -r %s -s session -o " + target_path
                    command = cmd%pcap_file
                    os.system(command)

    print("Finish split pcap as session flows")


