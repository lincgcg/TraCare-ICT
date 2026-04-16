import random

input_file_1 = './traffic_burst_1.txt'
input_file_2 = './traffic_burst_2.txt'
output_file = './traffic_burst_combine.txt'

with open(input_file_1, 'r', encoding='utf-8') as f1, open(input_file_2, 'r', encoding='utf-8') as f2:
    content_1 = f1.read()
    content_2 = f2.read()

data_blocks = content_1.strip().split('\n\n') + content_2.strip().split('\n\n')

with open(output_file, 'w', encoding='utf-8') as f:
    f.write('\n\n'.join(data_blocks))