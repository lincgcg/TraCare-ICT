
# Outline

<!-- TOC -->

- 1. Measurement Study
    - 1.1. Methodology
    - 1.2. Traffic Filtering
- 2. General Traffic Corpus
    - 2.1. For the three Public Datasets
        - 2.1.1. Convert pcapng to pcap
        - 2.1.2. Split pcap by timestamp
        - 2.1.3. Generate pre-training corpus (for each dataset)
    - 2.2. For the proposed PrivII Dataset
    - 2.3. Merge different corpus
- 3. Filtering-Free Framework
    - 3.1. Pre-training
        - 3.1.1. Pre-train Input Generation
        - 3.1.2. Model Pre-training
    - 3.2. Enhancement
        - 3.2.1. Clustering
        - 3.2.2. Enhancement Input Generation
        - 3.2.3. Model Enhancement
    - 3.3. Fine-tuning
        - 3.3.1. Split pcap by 5-tuple
        - 3.3.2. Fine-tune Input Generation
        - 3.3.3. Model Fine-tuning

<!-- /TOC -->

## 1. Measurement Study

### 1.1. Methodology

We comprehensively reveal the impact of traffic filtering for encrypted traffic classification from three aspects:

- **Phase-level Impact**: What impact does traffic filtering at different model phases have on final classification performance?
- **Category-level Impact**: What impact does traffic filtering have on the classification performance of the model on different traffic categories?
- **Strategy-level Impact**: What impact do different traffic filtering strategies have on model performance?

### 1.2. Traffic Filtering

The codes are in process/traffic_filtering.py
- ``sliced_path`` is a path containing multiple dir, each of which contains multiple pcap files.
- ``filter_path`` is the output path, its structure is the same as ``sliced_path``.
- ``filtering_strategy`` is the specific traffic filtering strategy adopted.

Taking ET-BERT's traffic filtering strategy as a example, they remove network packets from 11 specific protocols ,and remove packets with the packet length less than 80.

```
# The traffic filtering strategy of ET-BERT. 

filtering_strategy = '"not arp and not dns and not stun and not dhcpv6 and not icmpv6 and not icmp and not dhcp and not llmnr and not nbns and not ntp and not igmp and frame.len > 80"'
```

For the traffic filtering strategy used in the paper, we can implement it through "and".

For example, if we want to remove DNS protocol data and packets with a length less than 90, we can do so by modifying filtering_strategy as follows:

```
filtering_strategy = '"not dns and frame.len > 90"'
```


## 2. General Traffic Corpus

We build the general traffic corpus based on three public datasets (i.e., ISCX-VPN, ISCX-Tor, and USTC-TFC) and one self-built dataset (i.e., PrivII). The statistical information of the dataset is shown in the following table.

| Dataset |  # Flow   | # Packet |
| :-----: | :-------: | -------: |
| ISCX-VPN|  292,922  |22,349,910|
| ISCX-Tor|  55,523   |19,652,483|
| USTC-TFC|  489,140  |5,787,440 |
| CIC-IoT |  36,926   |38,250,867|


### 2.1. For the three Public Datasets

We can directly download the original pcap and pcapng files of the three public datasets:
- [ISCX-VPN](https://www.unb.ca/cic/datasets/vpn.html)
- [ISCX-Tor](https://www.unb.ca/cic/datasets/tor.html)
- [USTC-TFC](https://github.com/davidyslu/USTC-TFC2016)

#### 2.1.1. Convert pcapng to pcap

The codes are in process/basic_process.py

```
pcapng2pcap(Raw_path, pcapng2pcap_path)
```

* ``Raw_path`` is a path containing multiple dir, each of which contains multiple pcapng files.
* ``pcapng2pcap_path`` is the output path, its structure is the same as ``Raw_path``.


#### 2.1.2. Split pcap by timestamp

The codes are in process/basic_process.py

```
temporal_split(Raw_path, sliced_path_before, sliced_path_after, timestamp)
```

* ``Raw_path`` is a path containing multiple dir, each of which contains multiple pcap files.
* ``timestamp`` is a predefined timestamp, such as "2016-01-01 12:00:00".
* ``sliced_path_before`` is a path to saved pcap files before the predefined timestamp.
* ``sliced_path_after`` is a path to saved pcap files after the predefined timestamp.


Note that the input is the complete dataset (``Raw_path``), the output consists of two sub-datasets: one (``sliced_path_before``) contains the data earlier than ``timestamp`` in the original dataset , and the other (``sliced_path_after``) contains the data later than ``timestamp`` in the original dataset.

#### 2.1.3. Generate pre-training corpus (for each dataset)

The codes are in process/corpus_generation.py

Note that we only use the data in ``sliced_path_before`` obtained in 2.1.2. Split pcap by timestamp for model pre-training.

```
preprocess(pcap_dir)
```

* ``pcap_dir`` is a path containing multiple dir, each of which contains multiple pcap files.

After finishing the generation of pre-training corpus, we will get a ``traffic_corpus.txt`` file.


### 2.2. For the proposed PrivII Dataset

We can directly download the corpus file based on the [PrivII](https://zenodo.org/records/16927108) dataset.


### 2.3. Merge different corpus

The codes are in process/combine_corpus.py

Note that we need to manually specify the input file (``input_file``) and output file (``output_file``) at the beginning of the py file.

After finishing the merge, we will get a ``traffic_corpus_all.txt`` file.


## 3. Filtering-Free Framework


### 3.1. Pre-training

We can directly download and use two publicly available pre-trained encrypted traffic classification models (i.e., ET-BERT and YaTC), or we can use the six pre-trained models we have anonymously released (i.e., LSTM-P, GRU-P, ELMo, GPT2, BART, and BERT*).
- [ET-BERT](https://github.com/linwhitehat/ET-BERT) (existing work)
- [YaTC](https://github.com/NSSL-SJTU/YaTC) (existing work)
- [LSTM-P](https://zenodo.org/records/16927108)
- [GRU-P](https://zenodo.org/records/16927108)
- [ELMo](https://zenodo.org/records/16927108)
- [GPT2](https://zenodo.org/records/16927108)
- [BART](https://zenodo.org/records/16927108)
- [BERT*](https://zenodo.org/records/16927108)

#### 3.1.1. Pre-train Input Generation

```
python3 preprocess.py   --corpus_path corpora/traffic_corpus_all.txt \
                        --vocab_path models/encryptd_vocab.txt \
                        --dataset_path dataset.pt \
                        --processes_num 176 \
                        --data_processor bert
```

After finishing the generation of pre-train input, we will get a ``dataset.pt`` file.

#### 3.1.2. Model Pre-training

```
python3 pretrain.py   --dataset_path dataset.pt \
                      --vocab_path models/encryptd_vocab.txt \
                      --config_path models/bert/base_config.json \
                      --output_model_path pretrained_model.bin \
                      --world_size 8 \
                      --gpu_ranks 0 1 2 3 4 5 6 7 \
                      --batch_size 32 \
                      --total_steps 5000000 \
                      --save_checkpoint_steps 100000 \
                      --embedding word pos seg \
                      --encoder transformer \
                      --mask fully_visible
```

After finishing model pre-training, we will get a ``pretrained_model.bin`` file.


### 3.2. Enhancement

#### 3.2.1. Clustering

Note that ``linkage`` and ``cluster_num`` need to be determined by Grid search. ``base_dir`` is the dir of dataset.

```
python3 process/clustering.py       --base_dir data \
                                    --linkage average \
                                    --cluster_num 60
```

After finishing the clustering, we will get a ``cluster_tsv`` file.


#### 3.2.2. Enhancement Input Generation

The codes are in process/enhancement_input_generation.py

```
enhancement_input_generation(cluster_tsv, output_tsv)
```

* ``cluster_tsv`` is the output file obtained from the above clustering.
* ``output_tsv``is the model input file used for enhancement.

After finishing the generation of enhancement input, we will get an ``enhancement_dataset.tsv`` file for model enhancement.

#### 3.2.3. Model Enhancement

Note that ``batch_size``, ``learning_rate``, ``temperature`` need to be determined by Grid search.

```
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 enhancement.py \ 
                                                --pretrained_model_path pretrained_model.bin \
                                                --output_model_path enhancement_model.bin \
                                                --vocab_path models/encryptd_vocab.txt \
                                                --config_path models/bert/base_config.json \
                                                --train_path finetune_dataset/enhancement_dataset.tsv \
                                                --epochs_num 100 \
                                                --batch_size 3840 \
                                                --learning_rate 0.00002 \
                                                --temperature 0.1
```

After finishing the model enhancement, we will get an ``enhancement_model.bin`` file for model fine-tuning.


### 3.3. Fine-tuning

#### 3.3.1. Split pcap by 5-tuple

The codes are in process/basic_process.py

```
split_pcap(Raw_path, sliced_path)
```

* ``Raw_path`` is a path containing multiple dir, each of which contains multiple pcap files.
* ``sliced_path`` is the output path, its structure is the same as ``Raw_path``.

#### 3.3.2. Fine-tune Input Generation

The codes are in process/finetune_input_generation.py

```
dataset_extract(random_seed, pcap_path, samples, dataset_save_path, class_num)
```

Note that we first need to set the global variable ``dataset_dir`` at the beginning of the py file.

* ``dataset_dir`` is a path used to save the final output fine-tuning dataset, including train_dataset.tsv, valid_dataset.tsv, test_dataset.tsv, and nolabel_test_dataset.tsv.
* ``random_seed`` is used to perform statistical analyses (by setting different random seeds).
* ``pcap_path`` is a path containing multiple dir, each of which contains multiple pcap files.
* ``samples`` sets the amount of data sampling. The default is [5000] * ``class_num``, which means 5000 samples are sampled for each category
* ``dataset_save_path`` is a path used to save intermediate files.
* ``class_num`` sets the number of categories.

After finishing the generation of fine-tune input, we will get the fine-tuning dataset, including ``train_dataset.tsv``, ``valid_dataset.tsv``, and ``test_dataset.tsv``.


#### 3.3.3. Model Fine-tuning

Note that ``labels_num`` needs to be set according to the specific traffic classification task.

```
CUDA_VISIBLE_DEVICES=0 python3 finetune.py      --pretrained_model_path enhancement_model.bin \
                                                --output_model_path finetuned_model.bin \
                                                --vocab_path models/encryptd_vocab.txt \
                                                --config_path models/bert/base_config.json \
                                                --train_path finetune_dataset/train_dataset.tsv \
                                                --dev_path finetune_dataset/valid_dataset.tsv \
                                                --test_path finetune_dataset/test_dataset.tsv \
                                                --epochs_num 10 \
                                                --batch_size 32 \
                                                --embedding word pos seg \
                                                --encoder transformer \
                                                --mask fully_visible \
                                                --labels_num X 
```

## Citation

If you are using the work in TraCare for academic work, please cite the paper:

```
@article{lin2026data,
  title={Is the Data Really Noisy? Rethinking Traffic Filtering for Encrypted Traffic Classification},
  author={Lin, Chungang and Zhang, Weiyao and Shen, Meng and Jiang, Yilong and Zuo, Tianyu and Luo, Haitong and Wang, Yequan and Meng, Xuying and Zhang, Yujun},
  journal={IEEE Transactions on Dependable and Secure Computing},
  year={2026},
  publisher={IEEE}
}
```
