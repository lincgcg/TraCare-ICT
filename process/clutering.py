
import os
import numpy as np
import pickle
import argparse
from sklearn.cluster import AgglomerativeClustering
from scapy.all import *


class data(object):
    def __init__(self):
        self.certs = []
        self.urls = []
        self.fns = []
        self.ips = []
        self.labels = []
        # self.static_feature = []
        # self.time = []
        # self.seq = []

def preprocess(args):
    
    print(args.base_dir)
    
    class_path=[]
    for p in os.listdir(args.base_dir):
        if os.path.isdir(os.path.join(args.base_dir,p)):
            class_path.append(p)
    for c in class_path:
        print('processing '+c)
        per_class_data=data()
        for f in os.listdir(os.path.join(args.base_dir,c)):
            # IP, port, tcp option  
            per_class_data.fns.append(os.path.join(c,f))
            session_pcap=rdpcap(os.path.join(args.base_dir,c,f))
            per_ips=[]
            per_certs=[] # record options
            per_urls=[] # record ports
            for pkt in session_pcap:
                if 'IP' not in pkt:
                    continue
                if 'TCP' in pkt:
                    if pkt['TCP'].flags.S and pkt['TCP'].flags.A:
                        per_ips.append(pkt['IP'].src)
                    per_certs.extend(pkt['TCP'].options)
                    per_urls.extend([pkt['TCP'].sport,pkt['TCP'].dport])
                elif 'UDP' in  pkt:
                    if len(per_ips)==0:
                        per_ips.append(pkt['IP'].dst)
                    per_urls.extend([pkt['UDP'].sport,pkt['UDP'].dport])
            per_class_data.ips.append(per_ips)
            per_class_data.certs.append(list(set(per_certs)))
            per_class_data.urls.append(list(set(per_urls)))
        if not os.path.exists('./data'):
            os.path.makedirs('./data')
        pkl_name=os.path.join("./data",c+".pkl")
        with open(pkl_name,'wb') as save_data:
            pickle.dump(per_class_data,save_data)

class cert_cluster(object):
    def __init__(self):
        self.IPs = []
        self.urls = {} # {urls:number}
        self.url_number = [] # sorted (url:number)
        self.url_weight = {} # {url:weight}
        self.url_unique = []
        self.certs = [] 
        self.sessions = []
        self.static_features = []
        self.fn = []

        self.label = -1
        self.tag = -1
        self.time_slides = []
        
        self.sim_list = []
        self.url_all = []
        
        self.ip_weight = {}
        self.cert_weight = {}
        
    # file name
    def fn_cal(self):
        self.fn = [ss['fn'] for ss in self.sessions] 

    # all urls
    def all_url_cal(self):
        for session in self.sessions:
            urls = session['urls']
            for url in urls:
                if url not in self.url_all:
                    self.url_all.append(url)

    
    def urls_cal(self):
        for item in self.sessions:
            urls = item['urls']
            for url in urls:
                if url not in list(self.urls.keys()):
                    self.urls[url] = 1
                else:
                    self.urls[url] += 1
        #sorted
        self.url_number = sorted(self.urls.items(),key=lambda item:item[1],reverse=True)
    
    def urls_weight(self):
        total = np.array([item[1] for item in self.url_number]).sum()*1.0
        for item in self.url_number:
            self.url_weight[item[0]] = item[1]*1.0/total

        # self.url_weight = [(item[0],item[1]*1.0/total) for item in self.url_number]
        self.url_unique = [item[0] for item in self.url_number]
        
    # IP
    def ips_cal(self):
        for item in self.sessions:
            if item['IP'] not in self.IPs:
                self.IPs.append(item['IP'])
    
    # cert
    def cert_cal(self):
        self.certs=[]
        for item in self.sessions:
            self.certs.extend(item['cert'])
    
    # clean urls
    def url_clean(self):
        if len(self.url_number) <=5:
            return
        self.url_number = self.url_number[:5]
        self.url_unique = [item[0] for item in self.url_number]
        self.url_weight = {}
        self.urls_weight()
        
    # ip_weigth
    def ip_weight_cal(self):
        self.ip_weight = {}
        for session in self.sessions:
            if session['IP'] not in list(self.ip_weight.keys()):
                self.ip_weight[session['IP']] = 1.0/(len(self.sessions)*1.0)
            else:
                self.ip_weight[session['IP']] += 1.0/(len(self.sessions)*1.0)

    # cert_weigth
    def cert_weight_cal(self):
        self.cert_weight = {}
        count = 0
        for item in self.certs:
            if item not in list(self.cert_weight.keys()):
                self.cert_weight[item] = 1
                count +=1
            elif item in list(self.cert_weight.keys()):
                self.cert_weight[item] += 1
                count +=1
        if count != 0:
            for key in list(self.cert_weight.keys()):
                self.cert_weight[key] = self.cert_weight[key]/(count*1.0)

    def update(self):
        self.urls_cal()
        self.urls_weight()
        self.ips_cal()
        self.cert_cal()
        # self.label_cal()
        # self.tag_cal()
        # self.static_cal()
        self.url_clean()
        self.all_url_cal()
        self.fn_cal()
        
        self.cert_weight_cal()
        self.ip_weight_cal()

def data_init(args):
    data_list = []

    for pklfile in os.listdir('./data/'):
        if args.used_class[0] != "ALL":
            if pklfile.split('.')[0] not in args.used_class:
                continue
        if pklfile.endswith(".pkl"):
            with open(os.path.join('./data',pklfile),'rb') as file:
                dataT  = pickle.loads(file.read())

            for i in range(len(dataT.ips)):
                if len(dataT.ips[i])==0:
                    print(dataT.fns[i]+" has no IP!")
                    continue
                tmp = {}
                tmp['IP'] = dataT.ips[i][0]
                if len(dataT.certs[i]) == 0:
                    tmp['cert'] = []
                else:
                    tmp['cert'] = dataT.certs[i]
                tmp['urls'] = [item for item in dataT.urls[i] if item != '0']


                tmp['fn'] = dataT.fns[i]
                tmp['tag'] = 1

                data_list.append(tmp)
    print("{} sessions loaded from dataset.".format(len(data_list)))

    IP_clusters = []
    used_sessions = []

    #inital IP clusters
    for i in range(len(data_list)):
        session = data_list[i]
        IP = session['IP']
        if len(IP_clusters) == 0:
            used_sessions.append(i)
            clt = cert_cluster()
            clt.sessions.append(session)
            clt.update()
            IP_clusters.append(clt)
        else:
            d = 0
            for j in range(len(IP_clusters)):
                if IP in IP_clusters[j].IPs:
                    IP_clusters[j].sessions.append(session)
                    IP_clusters[j].update()
                    used_sessions.append(i)
                    d = 1
                    break

            if d == 0:
                used_sessions.append(i)
                clt = cert_cluster()
                clt.sessions.append(session)
                clt.update()
                IP_clusters.append(clt)

    return IP_clusters

def adj_matrix_gen(clusters):
    def cert_sim(clt1,clt2):
        if len(list(clt1.cert_weight.keys())) == 0 or len(list(clt2.cert_weight.keys())) == 0:
            return 0
        cross_keys = list(set(list(clt1.cert_weight.keys()))&set(list(clt2.cert_weight.keys())))
        score = 0.0
        for key in cross_keys:
            score += clt1.cert_weight[key]*clt2.cert_weight[key]
        return score
    def ip_sim(clt1,clt2):
        if len(list(clt1.ip_weight.keys())) == 0 or len(list(clt2.ip_weight.keys())) == 0:
            return 0
        cross_keys = list(set(list(clt1.ip_weight.keys()))&set(list(clt2.ip_weight.keys())))
        score = 0.0
        for key in cross_keys:
            score += clt1.ip_weight[key]*clt2.ip_weight[key]
        return score    
    def url_sim(clt1,clt2):
        if len(clt1.url_unique) == 0 or len(clt2.url_unique) == 0:
            return 0
        
        overlaps = list(set(clt1.url_unique)&set(clt2.url_unique))
        if len(overlaps) == 0:
            return 0
        res =  np.array([clt1.url_weight[key]*clt2.url_weight[key] for key in overlaps]).sum() / len(overlaps)
        if res < 0.3:
            res = 0
        return res

    # def time_sim(clt1,clt2):
    #     clt1_time = [Interval(item[0],item[1],lower_closed=True, upper_closed=True) for item in clt1.time_slides]
    #     clt2_time = [Interval(item[0],item[1],lower_closed=True, upper_closed=True) for item in clt2.time_slides]
    #     count = 0
    #     for clt1_t in clt1_time:
    #         for clt2_t in clt2_time:
    #             if clt1_t.overlaps(clt2_t):
    #                 count+=1
    #         if count <=7:
    #             count = 0
    #     return count
    
    mat = np.zeros((len(clusters),len(clusters)))
    for i in range(len(clusters)):
        for j in range(i,len(clusters)):
            if i==j:
                continue
            mat[i][j] = url_sim(clusters[i],clusters[j]) + cert_sim(clusters[i],clusters[j]) + ip_sim(clusters[i],clusters[j]) #+ time_sim(clusters[i],clusters[j])
            if i!=j:
                mat[j][i] = mat[i][j]
    return mat

def process(args):
    # Initialize training set and testing set ->IP_clusters
    IP_clusters = data_init(args)
    
    # adj_matrix initialization
    if os.path.isfile("./data/adj_matrix.npy"):
        print("adj_matrix.npy already exists")
        adj_matrix = np.load("./data/adj_matrix.npy")
    else:
        adj_matrix = adj_matrix_gen(IP_clusters)
        np.save("./data/adj_matrix.npy",adj_matrix)

    adj_matrix = (np.ones_like(adj_matrix)-np.diag(np.ones(adj_matrix.shape[0])))*20 - adj_matrix

    # You may need to change "affinity='precomputed'" to "metric='precomputed'", depending on the version of scikit-learn.
    model = AgglomerativeClustering(n_clusters=args.cluster_num, metric='precomputed', linkage=args.linkage)
    clustering = model.fit(adj_matrix)

    # print("The cluster to which each data point belongs:", clustering.labels_)
    predited_labels = clustering.labels_

    result_file=open(args.output_path,'w+')
    result_file.write("filename" + "\t" + "cluster" +'\n')
    for i in range(len(predited_labels)):
        for j in range(len(IP_clusters[i].fn)):
            result_file.write(IP_clusters[i].fn[j]+"\t"+str(predited_labels[i])+'\n')
    result_file.close()

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description='Clustering Part')
    parser.add_argument("--base_dir", type=str,
                        help='''the dir of dataset")''')
    parser.add_argument("--cluster_num", type=int, default = 60, 
                        help='''cluster number (e.g., 50)''')
    parser.add_argument('--used_class', nargs='+', default = ['ALL'],
                        help='Used Class for clustering')
    parser.add_argument("--output_path", type=str, default = './result.tsv', 
                        help='''the output file path''')
    parser.add_argument("--linkage", type=str, default = 'average', choices=['average', 'complete', 'single'],
                        help='''select which linkage criterion sklearn to use''')
    args = parser.parse_args()

    process(args)
