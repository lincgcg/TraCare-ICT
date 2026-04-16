#!/usr/bin/python3
#-*- coding:utf-8 -*-

import os
import sys
import copy
import tqdm
import scapy.all as scapy
import argparse

def traffic_filter(Raw_path, filter_path):
    
    for _parent,_dirs,_files in os.walk(Raw_path):
        for _dir in _dirs:
            print("currently processing %s" % _dir)
            current_path = os.path.join(_parent, _dir)
            target_path = os.path.join(filter_path, _dir)
            
            if not os.path.exists(target_path):
                print("[traffic filtering] : Creating target dir %s" % target_path)
                os.makedirs(target_path)
            
            for parent,dirs,files in os.walk(current_path):
                for file in files:
                    pcap_file = os.path.join(current_path, file)
                    target_file = os.path.join(target_path, file)

                    filtering_strategy = '"not arp and not dns and not stun and not dhcpv6 and not icmpv6 and not icmp and not dhcp and not llmnr and not nbns and not ntp and not igmp and frame.len > 80"'

                    cmd = "tshark -F pcap -r %s -Y %s -w %s"
                    command = cmd % (pcap_file, filtering_strategy, target_file)
                    os.system(command)
    
    return 0


if __name__ == '__main__':
    
    sliced_path = "Path_to_sliced"
    filter_path = "Path_to_filter"
    
    if not os.path.exists(filter_path):
        print("[filter_path] : Creating target dir %s" % filter_path)
        os.makedirs(filter_path)
        traffic_filter(sliced_path, filter_path)
    