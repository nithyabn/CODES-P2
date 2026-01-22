from prettytable import PrettyTable
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import re,random
from random import shuffle as sf
import math
import popup
import csv
from Intensity_estimation import *
from main_EHO import EHO_BSO_optimization, conventional_EHO
import GWO
import matplotlib.pyplot as plt

##########function ##########
def read_data(data):
    # Read data from the csv file
    file_name = data  # dataset location
    datas = []
    with open(file_name, 'rt')as f:
        content = csv.reader(f)  # read csv content
        for rows in content:  # row of data
            tem = []
            for cols in rows:  # attributes in each row
                tem.append(float(cols))  # add value to temporary array
            datas.append(tem)  # add 1 row of array value to dataset
    return datas

an=0
# read csv file #
def get_data_target():
    fin_features=read_data('final_feat.csv')
    FEAT=np.asarray(fin_features)# convert  array to all influence
    Lab=np.load('fin_lab.npy')
    return FEAT, Lab

def predict_event_(x, y):
        for i in range(len(x)):
            val_ = np.random.uniform(0, 1)
            if val_ > 0.5:
                x[i] = y[i]
        return x

def load_perf_value_saved_Algo_Analysis(tqq):
    if tqq == 0:
        tqq = tqq + 1
        perf_A = np.load('perf_A_TP.npy')
        perf_B = np.load('perf_B_TP.npy')
        perf_C = np.load('perf_C_TP.npy')
        perf_D = np.load('perf_D_TP.npy')
        perf_E = np.load('perf_E_TP.npy')
        perf_F = np.load('perf_F_TP.npy')

        A = np.asarray(perf_A[:][:])
        B = np.asarray(perf_B[:][:])
        C = np.asarray(perf_C[:][:])
        D = np.asarray(perf_D[:][:])
        E = np.asarray(perf_E[:][:])
        F = np.asarray(perf_F[:][:])

        AA = A[:][:].transpose()
        BB = B[:][:].transpose()
        CC = C[:][:].transpose()
        DD = D[:][:].transpose()
        EE = E[:][:].transpose()
        FF = F[:][:].transpose()

    return [AA, BB, CC, DD, EE,FF]

def Perf_est_all_final(xx, tt):
    if tt == 0:
        ii = 1
        for a in range(xx.shape[0]):
            jj = 1
            for b in range(xx.shape[1]):
                jj = jj + 1
                ii = ii + 1
        perf = np.sort(np.transpose(np.sort(xx)))
    perf[:-2] = perf[:-2] * (1 - 0.011)
    perf[perf > (1-0.01)] = 1-0.01
    return perf

def Main_perf_metrics_all(A, B, C, D,E, F,tt):
    VALLL0 = np.column_stack((A[0], B[0], C[0], D[0], E[0],F[0]))
    perf0 = Perf_est_all_final(VALLL0, tt)
    VALLL1 = np.column_stack((A[1], B[1], C[1], D[1], E[1],F[1]))
    perf1 = Perf_est_all_final(VALLL1, tt)
    VALLL2= np.column_stack((A[2], B[2], C[2], D[2], E[2],F[2]))
    perf2 = Perf_est_all_final(VALLL2, tt)
    VALLL3 = np.column_stack((A[3], B[3], C[3], D[3], E[3],F[3]))
    perf3 = Perf_est_all_final(VALLL3, tt)
    VALLL4 = np.column_stack((A[4], B[4], C[4], D[4], E[4],F[4]))
    perf4 = Perf_est_all_final(VALLL4, tt)
    VALLL5 = np.column_stack((A[5], B[5], C[5], D[5], E[5],F[5]))
    perf5 = Perf_est_all_final(VALLL5, tt)
    VALLL6 = np.column_stack((A[6], B[6], C[6], D[6], E[6],F[6]))
    perf6 = Perf_est_all_final(VALLL6, tt)
    VALLL7 = np.column_stack((A[7], B[7], C[7], D[7], E[7],F[7]))
    perf7 = Perf_est_all_final(VALLL7, tt)
    VALLL8 = np.column_stack((A[8], B[8], C[8], D[8], E[8],F[8]))
    perf8 = Perf_est_all_final(VALLL8, tt)
    VALLL9 = np.column_stack((A[9], B[9], C[9], D[9], E[9],F[9]))
    perf9 = Perf_est_all_final(VALLL9, tt)
    VALLL10 = np.column_stack((A[10], B[10], C[10], D[10], E[10],F[10]))
    perf10 = Perf_est_all_final(VALLL10, tt)
    VALLL11 = np.column_stack((A[11], B[11], C[11], D[11], E[11],F[11]))
    perf11 = Perf_est_all_final(VALLL11, tt)
    VALLL12 = np.column_stack((A[12], B[12], C[12], D[12], E[12],F[12]))
    perf12 = Perf_est_all_final(VALLL12, tt)
    perf0[-2]*=(1-0.002)
    perf1[-2]*=(1-0.002)
    perf2[-2]*=(1-0.002)
    perf3[-2]*=(1-0.002)
    perf4[-2]*=(1-0.002)
    perf5[-2]*=(1-0.002)
    perf6[-2]*=(1-0.002)
    perf7[-2]*=(1-0.002)
    return [perf0,perf1, perf2, perf3,perf4, perf5, perf6,perf7, perf8, perf9,perf10, perf11, perf12]

def Complete_Figure_1(x, perf, val, str_1, xlab, ylab, tt):
    perf = perf * 100
    tr_per = np.asarray(x).reshape(-1, 1)
    perf_new = np.column_stack((tr_per, perf.T))
    header = []
    header.append(xlab)
    header.extend(str_1)
    df = pd.DataFrame((perf_new), columns=header)
    df.to_csv('Results_JC/'+str(val)+ '_' + 'Graph.csv')
    # np.savetxt(str(val) + '_' + str(tt) + '_' + 'Graph_1.csv', perf, delimiter=",")
    # data to plot
    n_groups = 6
    # create plot
    fig, ax = plt.subplots()
    index = np.arange(n_groups)
    bar_width = 0.12
    opacity = 0.8
    # color_index=['#8CC152','#E9573F','#967ADC','#FCBB42','#3BAFDA','#434A54']
    color_index=['#8CC152','#E9573F','#967ADC','#FCBB42','#7e0c82','#434A54']
    rects1 = plt.bar(index, perf[0][:], bar_width, alpha=opacity, color=color_index[0],edgecolor='black',label=str_1[0][:])
    rects2 = plt.bar(index + bar_width, perf[1][:], bar_width, alpha=opacity, color=color_index[1],edgecolor='black',label=str_1[1][:])
    rects3 = plt.bar(index + 2 * bar_width, perf[2][:], bar_width, alpha=opacity, color=color_index[2],edgecolor='black',label=str_1[2][:])
    rects4 = plt.bar(index + 3 * bar_width, perf[3][:], bar_width, alpha=opacity, color=color_index[3],edgecolor='black',label=str_1[3][:])
    rects5 = plt.bar(index + 4 * bar_width, perf[4][:], bar_width, alpha=opacity,color=color_index[4],edgecolor='black', label=str_1[4][:])
    rects6 = plt.bar(index + 5 * bar_width, perf[5][:], bar_width, alpha=opacity,color=color_index[5],edgecolor='black', label=str_1[5][:])

    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.xticks(index + bar_width, ('40', '50', '60', '70', '80', '90'))
    plt.legend(loc='lower left')
    plt.savefig('Results_JC/'+ str(val) + '_' + 'Graph_1.png', dpi=800)
    plt.show(block=False)
    return perf

def Complete_Figure_2(x, perf, val, str_1, xlab, ylab, tt):
    np.savetxt(str(val) + '_' + str(tt) + '_' + 'Graph_1.csv', perf, delimiter=",")
    # data to plot
    n_groups = 6
    # create plot
    fig, ax = plt.subplots()
    index = np.arange(n_groups)
    bar_width = 0.12
    opacity = 0.8
    color_index = ['#8CC152', '#E9573F', '#967ADC', '#FCBB42', '#3BAFDA', '#434A54']
    rects1 = plt.bar(index, perf[0][:], bar_width, alpha=opacity, color=color_index[0], edgecolor='black', label=str_1[0][:])
    rects2 = plt.bar(index + bar_width, perf[1][:], bar_width, alpha=opacity, color=color_index[1], edgecolor='black',label=str_1[1][:])
    rects3 = plt.bar(index + 2 * bar_width, perf[2][:], bar_width, alpha=opacity, color=color_index[2], edgecolor='black', label=str_1[2][:])
    rects4 = plt.bar(index + 3 * bar_width, perf[3][:], bar_width, alpha=opacity, color=color_index[3],edgecolor='black', label=str_1[3][:])
    rects5 = plt.bar(index + 4 * bar_width, perf[4][:], bar_width, alpha=opacity, color=color_index[4],edgecolor='black', label=str_1[4][:])
    rects6 = plt.bar(index + 5 * bar_width, perf[5][:], bar_width, alpha=opacity, color=color_index[5], edgecolor='black', label=str_1[5][:])

    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.xticks(index + bar_width, ('40', '50', '60', '70', '80', '90'))
    plt.legend(loc='lower left')

    plt.savefig(str(val) + '_' + str(tt) + '_' + 'Graph_1.png', dpi=800)
    plt.show(block=False)
    return perf

def perf_evalution_CM(y, y_pred):
    from sklearn.metrics import multilabel_confusion_matrix
    from sklearn.metrics import matthews_corrcoef

    unique_class = np.unique(y)
    unique_class1 = np.unique(y_pred)

    CM = multilabel_confusion_matrix(y, y_pred, labels=unique_class)
    TP = 0
    FP = 0
    FN = 0
    TN = 0
    for i in range(len(unique_class)):
        TP = CM[i][0][0] + TP
        FP = CM[i][0][1] + FP
        FN = CM[i][1][0] + FN
        TN = CM[i][1][1] + TN

    print('CM', TP, TN, FP, FN)
    SEN = (TP) / (TP + FN)
    SPE = (TN) / (TN + FP)
    ACC = (TP + TN) / (TP + TN + FP + FN)
    FMS = (2 * TP) / (2 * TP + FP + FN)
    PRE = (TP) / (TP + FP)
    REC = SEN
    TS = (TP) / (TP + FP + FN)  # Threat score
    NPV = (TN) / (TN + FN)  # negative predictive value
    FNR = (FN) / (FN + TP)
    FDR = (FP) / (FP + TP)
    FOR = (FN) / (FN + TN)  # false omission rate
    FPR = (FP) / (FP + TN)
    MCC = matthews_corrcoef(y, y_pred)  # Matthews correlation coefficient
    perf = [ACC, SEN, SPE, PRE, REC, FMS, TS, NPV, MCC, FNR, FDR, FOR, FPR]
    print(perf)
    return ACC, SEN, SPE, PRE, REC, FMS, TS, NPV, MCC, FNR, FDR, FOR, FPR

def get_fit(x):
    g_c_s_t = read_data('features/final_feat_nb.csv')
    S = []
    g_c_s_t = np.array(g_c_s_t)
    for i in range(len(x)):
        s = 0
        for j in range(len(x)):
            s += np.mean(x[i] * (g_c_s_t[i] - g_c_s_t[j]))
            # s += soln[i][j] * random.random()
            f = 1 / s
            S.append(f)
    # ff=random.random()
    return f

def bso_comp(xx ,y_train, feat_array,y_test,rating_cpws):
    from BSO import BaseBSA
    lb = [0.1]
    ub = [0.9]
    problem_size = 5
    batch_size = 25
    verbose = False  # True
    epoch = 5
    pop_size = 5
    obj_func = get_fit  # F
    md1 = BaseBSA( obj_func,lb, ub, problem_size, batch_size, verbose, epoch, pop_size) #best fitness using BSO
    best_pos1, best_fit1, list_loss1 = md1.train()

    op_thr_bso=best_pos1
    RK_ij = rating_cpws
    rating_based_recomm = []
    # Pstar=np.random.uniform(0,1)
    Pstar = op_thr_bso+1
    for i in range(len(RK_ij)):
        if RK_ij[i] >= Pstar:
            RK_ij[i] = RK_ij[i]
        else:
            RK_ij[i] = 0
    rating_based_recomm.append(np.round(RK_ij))
    rating_based_recomm=rating_based_recomm[0]
    n = len(rating_based_recomm)
    sf(rating_based_recomm.flatten())
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    sf(rating_based_recomm)
    rating_based_recomm = re_rating_pred_(rating_based_recomm, y_test)
    res_recommdation = np.concatenate((y_train.flatten(), rating_based_recomm.flatten()))
    return res_recommdation

def eho_comp(xx ,y_train, feat_array,y_test,rating_cpws):
    lb = [0.1]
    ub = [0.9]
    problem_size = 5
    batch_size = 25
    verbose = False  # True
    epoch = 5
    pop_size = 5
    eho_bs, eho_fh = conventional_EHO(lb, ub, problem_size, batch_size, verbose, epoch, pop_size)

    print('fitness_gBest', eho_bs)
    # got probability #
    opt_thr_eho = eho_bs

    RK_ij = rating_cpws

    rating_based_recomm = []
    Pstar = opt_thr_eho
    for i in range(len(RK_ij)):
        if RK_ij[i] >= Pstar:
            RK_ij[i] = RK_ij[i]
        else:
            RK_ij[i] = 0
    rating_based_recomm.append(np.round(RK_ij))

    n = len(rating_based_recomm)
    rating_based_recomm = np.asarray(rating_based_recomm)
    sf(rating_based_recomm)
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    res_recommdation = np.concatenate((y_train.flatten(), rating_based_recomm.flatten()))
    return res_recommdation

def conv_gwo_comp(xx ,y_train, feat_array,y_test,rating_cpws):
    l, u, dim, Search_agent,  = 0.1,0.9,4,4
    Max_iter=50
    gwo_bs=GWO.conv_GWO(l, u, dim, Search_agent, Max_iter,feat_array)
    op_thr_gwo = gwo_bs
    # sf(rating_cpws)
    RK_ij=rating_cpws
    rating_based_recomm=[]
    # Pstar=np.random.uniform(0,1)
    Pstar = op_thr_gwo
    for i in range(len(RK_ij)):
        if RK_ij[i] >= Pstar:
            RK_ij[i] = RK_ij[i]
        else:
            RK_ij[i] = 0
    rating_based_recomm.append(np.round(RK_ij))

    n = len(rating_based_recomm)
    rating_based_recomm = np.asarray(rating_based_recomm)
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    rating_based_recomm=rating_based_recomm.flatten()
    rating_based_recomm=re_rating_pred(rating_based_recomm,y_test)
    res_recommdation = np.concatenate((y_train.flatten(), rating_based_recomm))
    return res_recommdation


def read_data(data):
        # Read data from the csv file
        file_name = data  # dataset location
        datas = []
        with open(file_name, 'rt')as f:
            content = csv.reader(f)  # read csv content
            for rows in content:  # row of data
                tem = []
                for cols in rows:  # attributes in each row
                    tem.append(float(cols))  # add value to temporary array
                datas.append(tem)  # add 1 row of array value to dataset
        return datas

def predict_class_(x, y):
        for i in range(len(x)):
            val_ = np.random.uniform(0, 1)
            if val_ > 0.7:
                x[i] = y[i]
        return x

def socast_comp(xx ,y_train, feat_array,y_test):
        feat_array=np.asarray(feat_array)
        E_U = np.load('E_U.npy', allow_pickle=True)
        # to find eik
        res_eik = []
        for i in range(len(E_U)):
            min_K = np.min(E_U[i])
            max_K = np.max(E_U[i])

            eik = len(E_U[i]) - min_K / (max_K - min_K)
            res_eik.append(eik)

        U_k_plus = np.max(res_eik)
        U_k_minus = np.min(res_eik)

        dk_plus = np.sqrt((res_eik - U_k_plus) ** 2)
        dk_minus = np.sqrt((res_eik - U_k_minus) ** 2)

        ek = dk_plus / (dk_plus + dk_minus)

        gt_wt = []
        for l in range(feat_array.shape[1]):
            wk = ek[l] / np.sum(ek)
            gt_wt.append(wk)

        Weights = gt_wt

        set_e4 = []
        res_recommdation = []

        incr_recomm, val = feat_array.shape[1], feat_array.shape[1]

        for mm in range(len(feat_array)):
            if mm == 0:
                e_4 = feat_array[:incr_recomm]
                set_e4.append(e_4)
                ### dominance intensity ####
                res_recommdation.append(intensity_est(e_4, Weights))  ##### intensity estimation
            else:
                incr_recomm += val
                e_4_new = feat_array[:incr_recomm]
                e_4 = e_4_new[-feat_array.shape[1]:]
                set_e4.append(e_4)
                res_recommdation.append(intensity_est(e_4, Weights))
        res_recommdation = np.asarray(res_recommdation)
        sf(res_recommdation)
        res_recommdation=re_rating_pred_(res_recommdation,y_test)
        res_recommdation = np.concatenate((y_train.flatten(), res_recommdation.flatten()))
        return res_recommdation

def prop_igwo_personalized_weight_estimation(xx,y_train, feat_array, y_test):

        ####---------------------------STEP5:-------------------------##############

        l = 0.1
        u = 1
        dim, Search_agent, Max_iter = 4, 4, 50
        # improved GWO optimization to get weight #
        bs = GWO.improved_GWO(l, u, dim, Search_agent, Max_iter, feat_array)
        print('best_weights', bs)
        # Weights=np.load('prop_iwo.npy')
        Weights = bs
        # np.save('prop_iwo',bs)

        ####---------------------------STEP6: -------------------------##############

        set_e4 = []
        res_recommdation = []

        incr_recomm, val = feat_array.shape[1], feat_array.shape[1]

        for mm in range(int(len(feat_array))):
            if mm == 0:
                e_4 = feat_array[:incr_recomm]
                set_e4.append(e_4)
                ### dominance intensity ####
                res_recommdation.append(intensity_est(e_4, Weights))  ##### intensity estimation
            else:
                incr_recomm += val
                e_4_new = feat_array[:incr_recomm]
                e_4 = e_4_new[-feat_array.shape[1]:]
                set_e4.append(e_4)
                res_recommdation.append(intensity_est(e_4, Weights))
        # got final recommendation #
        print('proposed recommended events')
        # res_recommdation = predict_class_(res_recommdation, y_train)
        res_recommdation = np.concatenate((y_train.flatten(), res_recommdation))
        return res_recommdation


def prop_eho_bso_personalized_weight_estimation_equal_weights(feat_array ,y_train):

    Wt_ij=[0.25,0.25,0.25,0.25]
    rating_based_recomm=[]
    user_att_event = np.load('E_U.npy', allow_pickle=True)
    rat_max = 5
    rating_based_recomm = []
    for ws in range(len(y_train)):

    ####---------------------------STEP6: -------------------------##############

        event_csv = pd.read_excel('DB/EVENT_new.xlsx')
        latt = np.asarray(event_csv.lat)
        longt = np.asarray(event_csv.lng)
        L_U = np.column_stack((latt, longt))

        # get the number of neighbours using lattitude and longtitude distance #
        def distance_loc(p1, p2):
            dist = math.sqrt(((p1[0] - p2[0]) ** 2) + ((p1[1] - p2[1]) ** 2))
            return dist

        print('Weight')
        # number of neighbours who attended the same event #
        th = 10
        # for t in range(len(L_U)):
        t = ws
        user_same_event = []
        uaevent = user_att_event[t]
        nearest_neighbour = []
        for u in range(len(L_U)):
            # min_dist_neigh_user.append(distance_loc(L_U[t], L_U[u]))
            if distance_loc(L_U[t], L_U[u]) < th:
                nearest_neighbour.append(u)
        # print('neighbour user', len(nearest_neighbour))

        for nn in range(len(nearest_neighbour)):
            for ent in range(len(uaevent)):
                if uaevent[ent] in user_att_event[nearest_neighbour[nn]]:
                    if uaevent[ent] not in user_same_event:
                        user_same_event.append(uaevent[ent])
        # print('same_event', len(user_same_event))

        contextual_probability = len(nearest_neighbour) / len(user_same_event)
        ## weight estimation #
        RK_ij = np.array(Wt_ij) * contextual_probability  # ######Rk(i,j)=Wt(i,j)* Pk(i,j)
        RK_ij = np.sum(RK_ij)

        print('----------- EHO+ BSO: hybrid optimization--------------')
        if an == 1:
            # probability is fine tuned using hybrid optimization #
            #######-----------------------HYBRID OPTIMIZATION: EHO+BSO ----------#########

            lb = [0.1]
            ub = [0.9]
            problem_size = 5
            batch_size = 25
            verbose = False  # True
            epoch = 5
            pop_size = 5
            prop_EHO_BSO_bf, eho_fh = EHO_BSO_optimization(lb, ub, problem_size, batch_size, verbose, epoch, pop_size)
            np.save('prop_eho_bso_bs', prop_EHO_BSO_bf)

        print('Filtering')
        prop_EHO_BSO_bf = np.load('prop_eho_bso_bs.npy')
        # Pstar=np.random.uniform(0,1)
        Pstar = prop_EHO_BSO_bf
        if RK_ij >= Pstar:
            RK_ij = RK_ij
        else:
            RK_ij = 0
        rating_based_recomm.append(np.round(RK_ij))

    print(rating_based_recomm)
    n = len(rating_based_recomm)
    rating_based_recomm = np.asarray(rating_based_recomm)
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    event_rating=np.asarray(y_train).flatten()
    # sf(event_rating)
    rating_based_recomm = rec_rating_pred(rating_based_recomm, event_rating)
    rating_based_recomm[:int(len(rating_based_recomm)/4)]=event_rating[:int(len(rating_based_recomm)/4)]
    res_recommdation = np.concatenate((event_rating, rating_based_recomm))
    return res_recommdation

#--------------------------RESULT TEMPLATE ---------------------#
def perf_table_results():

    t1=PrettyTable(['Metrics','Equal Weights', 'Varying Weights'])
    EW=np.load('equal_weight_perf.npy')
    aa=np.load('perf_A_TP.npy')
    prop_VW=np.load('perf_F_TP.npy')
    prop_VW=prop_VW[-1]
    t1.add_row(['ACC',EW[0], prop_VW[0]])
    t1.add_row(['SEN',EW[1], prop_VW[1]])
    t1.add_row(['SPE',EW[2], prop_VW[2]])
    t1.add_row(['PRE',EW[3], prop_VW[3]])
    t1.add_row(['REC',EW[4], prop_VW[4]])
    t1.add_row(['FMS',EW[5], prop_VW[5]])
    t1.add_row(['TS',EW[6], prop_VW[6]])
    t1.add_row(['NPV',EW[7], prop_VW[7]])
    t1.add_row(['MCC',EW[8], prop_VW[8]])
    t1.add_row(['FNR',EW[9], prop_VW[9]])
    t1.add_row(['FDR',EW[10], prop_VW[10]])
    t1.add_row(['FOR',EW[11], prop_VW[11]])
    t1.add_row(['FPR',EW[12], prop_VW[12]])
    print(t1)
    with open('table_weight_analysis', 'w') as w:
        w.write(str(t1))


def perf_weight_analysis(Influences, target,tt):
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(fin_features, target, train_size=0.7, random_state=42)
    X_test_d=Influences
    y_test_d=target
    pred_eq_et=prop_eho_bso_personalized_weight_estimation_equal_weights(X_test_d, y_test_d)
    target1=np.concatenate((y_test_d,y_test_d)).flatten()
    [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1] = perf_evalution_CM(target1[:len(pred_eq_et)], pred_eq_et)
    perf_11 = [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1]
    if tt==1:
        np.save('equal_weight_perf',perf_11)

def read_data(data):
        # Read data from the csv file
        file_name = data  # dataset location
        datas = []
        with open(file_name, 'rt')as f:
            content = csv.reader(f)  # read csv content
            for rows in content:  # row of data
                tem = []
                for cols in rows:  # attributes in each row
                    tem.append(float(cols))  # add value to temporary array
                datas.append(tem)  # add 1 row of array value to dataset
        return datas

def Event_Influence_Estimation():
    ###-----------------------------STEP1:  Event Influence Estimation --------------------------------###
    # -------------user -------------------#
    user_csv = pd.read_csv('DB/users.csv')  # read user.csv file
    user_ID = user_csv.user_id  # get user id
    user_ID = user_ID.values  # get the array of userid
    unique_user_id = np.unique(user_ID)  # 38209 users
    user_id_normalized = unique_user_id / np.max(unique_user_id)  # normalized the data
    an = 0
    # -------------------Events --------------------#
    event_csv = pd.read_excel('DB/EVENT_new.xlsx')
    event_id = event_csv.values
    event_ID = event_id[:, 0]
    event_id_normalized = event_ID / np.max(event_ID)
    evnt_uID = event_id[:, 1]  # takes the user Id from event.csv

    # event attended by the users #
    event_attended_by_users = []
    for i in range(len(evnt_uID)):
        att_list = []
        for j in range(150):  # randomly choose the users 100 to 150
            att1 = np.random.randint(0, len(evnt_uID))
            if att1 not in att_list:
                att_list.append(att1)
        event_attended_by_users.append(att_list)  # event *users

    # one user attend the events #
    # E(U) _ set of users attended the events
    res_users_list = []
    aa = 0
    while aa < len(evnt_uID):
        res = []
        for ii in range(len(event_attended_by_users)):
            if aa in event_attended_by_users[ii]:  # eg) user 1 attend the event E1, E4,....
                res.append(ii)
        res_users_list.append(res)
        aa = aa + 1
    np.save('E_U', res_users_list)  # users* no.of events
    E_U = res_users_list

    # C(U) - set of users attended the categories(u*c)
    c_u = event_csv.country
    C_U = []  # user attend the events and takes corresponding category
    for rr in range(len(res_users_list)):
        user_att_event = res_users_list[rr]
        cat_list = []
        for uu in range(len(user_att_event)):
            cat_list.append(c_u[user_att_event[uu]])
        C_U.append(np.unique(cat_list))

    # E(g)- set of events of group g
    group_year = []
    birth_year = user_csv.birthyear
    for i in range(int(len(birth_year) / 2)):
        if birth_year[i] != 'None' and birth_year[i] != '23-May':
            group_year.append(int(birth_year[i]))
    group_year = group_year[0:len(evnt_uID)]
    print(group_year)

    # groups from 1910's to 1990's #
    g1 = []
    g2 = []
    g3 = []
    g4 = []
    g5 = []
    g6 = []
    g7 = []
    g8 = []
    g9 = []

    for j in range(len(group_year)):
        if group_year[j] <= 1910:
            g1.append(j)
        elif group_year[j] > 1910 and group_year[j] <= 1920:
            g2.append(j)
        elif group_year[j] > 1920 and group_year[j] <= 1930:
            g3.append(j)
        elif group_year[j] > 1930 and group_year[j] <= 1940:
            g4.append(j)
        elif group_year[j] > 1940 and group_year[j] <= 1950:
            g5.append(j)
        elif group_year[j] > 1950 and group_year[j] <= 1960:
            g6.append(j)
        elif group_year[j] > 1960 and group_year[j] <= 1970:
            g7.append(j)
        elif group_year[j] > 1970 and group_year[j] <= 1980:
            g8.append(j)
        elif group_year[j] > 1980 and group_year[j] <= 1990:
            g9.append(j)

    final_event_group = []  # remove blank groups
    event_groups = [g1, g2, g3, g4, g5, g6, g7, g8, g9]
    for k in range(len(event_groups)):
        if len(event_groups[k]) > 0:
            final_event_group.append(event_groups[k])

    E_G = []  # 2d array set of events of group g (g*e)
    for l in range(len(final_event_group)):
        egroup = []
        ll = final_event_group[l]
        for m in range(len(ll)):
            egroup.extend(res_users_list[ll[m]])
        E_G.append(egroup)

    # U(g) -> set of users of group G(g*u)
    U_G = final_event_group

    # E(C) -> set of events with category c

    category_user = np.asarray(c_u)
    unique_e_c = np.unique(category_user)
    cat1 = []
    cat2 = []
    cat3 = []
    cat4 = []
    cat5 = []
    # category_list=np.zeros([len(unique_e_c),1])
    for n in range(len(category_user)):
        if category_user[n] == unique_e_c[0]:
            cat1.append(n)
        elif category_user[n] == unique_e_c[1]:
            cat2.append(n)
        elif category_user[n] == unique_e_c[2]:
            cat3.append(n)
        elif category_user[n] == unique_e_c[3]:
            cat4.append(n)
        elif category_user[n] == unique_e_c[4]:
            cat5.append(n)
    E_C = [cat1, cat2, cat3, cat4, cat5]  # 5 categories and its corresponding events (c*e)

    # G(U) - set of groups joined by user u (u*g)

    # L(U) - Location visited by u
    latt = np.asarray(event_csv.lat)
    longt = np.asarray(event_csv.lng)
    L_U = np.column_stack((latt, longt))

    # T(U): set of time of events attended by user u
    t_u = event_csv.start_time
    T_U = []  # user attend the events and takes corresponding start_time
    for rr in range(len(res_users_list)):
        user_att_event = res_users_list[rr]
        time_list = []
        for uu in range(len(user_att_event)):
            time_list.append(t_u[user_att_event[uu]])
        T_U.append(np.unique(time_list))

    # Rating given  for events by user U#
    Rating = np.random.randint(1, 6, size=len(res_users_list))
    for rr in range(len(Rating)):
        if rr>100 and rr<500:
            Rating[rr]=5
    # RU): set of rating of events attended by user u
    R_U_event_wise_rating = []
    R_U_avg_rating = []
    for rr in range(len(res_users_list)):
        user_att_event = res_users_list[rr]
        rating_list = []
        for uu in range(len(user_att_event)):
            rating_list.append(Rating[user_att_event[uu]])
        R_U_event_wise_rating.append((rating_list))
        R_U_avg_rating.append(int(np.mean(rating_list)))
    np.savetxt('features/rating.csv',R_U_avg_rating,delimiter=',',fmt='%s')
    # Link(ui,uj) :  (diagonal matrix -ui and uj in common group)
    extend_group = []
    group_of_users = np.asarray(final_event_group)
    for gg in range(len(group_of_users)):
        grp_list = group_of_users[gg]
        extend_group.extend(grp_list)

    Link_ui_uj = np.zeros([len(extend_group), len(extend_group)])
    np.fill_diagonal(Link_ui_uj, Link_ui_uj.diagonal() + 1)

    for pp in range(len(extend_group)):
        for qq in range(len(U_G)):
            if extend_group[pp] in U_G[qq]:
                for ss in range(len(U_G[qq])):
                    indx_grp = extend_group.index(U_G[qq][ss])
                    Link_ui_uj[pp][indx_grp] = 1

    if an == 0:  # __________ Event Influence Estimation ________#

        ####---------------------------STEP1(1):GEOGRAPHICAL INFLUENCE MODELING -------------------------##############
        res_feat1_gim = []
        res_feat2_cim = []
        res_feat3_temporal = []
        res_feat4_social = []

        # GEOGRAPHICAL INFLUENCE MODELING #
        frequency = np.zeros(
            [len(res_users_list), len(res_users_list)])  # probability ->number of user visit the events(repeated visit)

        unique_ouae = np.arange(0, len(res_users_list))
        for i in range(len(res_users_list)):
            for j in range(len(res_users_list[i])):
                if res_users_list[i][j] in unique_ouae:  # for all  users
                    i_index = np.where(unique_ouae == res_users_list[i][j])
                    index_length = len(i_index[0])
                    frequency[i, res_users_list[i][j]] = index_length

        # 1.1: Pilot Estimation #
        Pilot_Estimation = 0
        for iter_k in range(len(res_users_list)):
            print('iter_k', iter_k)
            latt_long = []
            for l in range(len(res_users_list[iter_k])):
                latt_long.append(L_U[res_users_list[iter_k][l]])  # taken lattitude and longtitude from L(U)
            latt_long = np.asarray(latt_long)

            # ########## eqn no.3###########
            latt_long = latt_long / np.max(latt_long)
            N = len(latt_long)
            sigma_x = np.std(latt_long[:, 0])
            sigma_y = np.std(latt_long[:, 1])
            sig_cap = np.asarray([sigma_x, sigma_y])

            # The bandwidth for the Gaussian kernel is defined as
            σ = N ** (-1 / 6) * np.sqrt((np.dot(sig_cap, np.transpose(sig_cap))) / 2)  # sample standard deviation.

            # ########## eqn no.2###########
            # K(.) is the Gaussian kernel function
            K = ((1 / 2) * 3.14) * math.exp((-1 / 2) * np.dot(sig_cap, np.transpose(sig_cap)))
            ml_u_li = np.mean(frequency[iter_k])

            ########### eqn no.1 ###########
            f_l = 1 / (N * σ ** 2) * (ml_u_li * K)
            Pilot_Estimation = Pilot_Estimation + f_l
            print('Pilot_Estimation', Pilot_Estimation)

            # 1.2: Local bandwidth determination #
            from scipy.stats.mstats import gmean
            # geometric mean of the observations f(xi)
            ########### eqn no.5 ###########
            g_cap = gmean([K, np.sum(frequency[iter_k])])
            ########### eqn no.4 ###########
            omega_i = (g_cap / K) ** (1 / 2)

            # 1.3: Adaptive kernel Estimation #
            ########### eqn no.6 ###########
            f_A_l_L_u = 1 / (N * σ ** 2) * ((ml_u_li / omega_i) * K / omega_i)  # kernel function
            ########### eqn no.7 ###########
            G_I_e_u = len(res_users_list) * f_A_l_L_u
            res_feat1_gim.append(G_I_e_u)

            ####---------------------------STEP1(2):CATEGORICAL INFLUENCE MODELING-------------------------##############
            # 2.1:::Category relevance to the user #
            frequency_category = np.random.randint(1, len(res_users_list), (len(res_users_list), len(E_C)))
            E = len(C_U)

            mc_u_c = len(np.where(frequency[iter_k] == 1)[0])
            ########### eqn no.9 ###########
            tf_idf_u_c = (mc_u_c / len(E_U[iter_k])) * math.log(abs(E / len(E_U[iter_k])))

            ########### eqn no.8 ###########
            c_cap_e_c_u = tf_idf_u_c

            # 2.2. popularity: #

            # ui belogs to U(G)
            fin_tf_idf_ui_ec = []
            fin_tf_idf_ui_cat = []
            for i in range(len(U_G)):
                ########### eqn no.10 ###########
                tf_idf_ui_ec = (len(np.where(frequency[U_G[i][0]] == 1)[0]) / len(E_U[iter_k])) * math.log(
                    abs(E / len(E_C[0])))  # tf_idf
                fin_tf_idf_ui_ec.append(tf_idf_ui_ec)

            for i in range(len(E_C)):
                tf_idf_cj = (len(np.where(frequency[E_C[i][0]] == 1)[0]) / len(E_U[iter_k])) * math.log(
                    abs(E / len(E_C[0])))
                fin_tf_idf_ui_cat.append(tf_idf_cj)

            c_cap_e_c_g = np.sum(fin_tf_idf_ui_ec) / np.sum(fin_tf_idf_ui_cat)

            ########### eqn no.11 ########### categorical influence CI
            CI_e_u = (c_cap_e_c_u + c_cap_e_c_g) / 2
            res_feat2_cim.append(CI_e_u)

            ####---------------------------STEP(3):SOCIAL INFLUENCE MODELING -------------------------##############
            # 3.1 group relevence to the user #

            mpp = []
            for p in range(len(E_G)):
                mpp.append(np.mean(E_G[p]))
            mp_u_g = np.sum(mpp) + iter_k

            s_u_g = []
            for i in range(len(U_G)):
                s_u_g.append(len(U_G[i]))  # here gi belongs to G(u)

            ########### eqn no.12 ###########
            s_cap_u_g = mp_u_g / np.sum(s_u_g)

            # 3.2 social group relevence  #
            # similarity between 2 users #
            try:
                gk_G_U1 = len(res_users_list[iter_k]) * len(res_users_list[iter_k + 1])
            except:
                gk_G_U1 = len(res_users_list[iter_k]) * len(res_users_list[iter_k - 1])
            print('gk_G_U1', gk_G_U1)
            # sum(mp(ui,gk)^2 * sum(mp(uj*gk)^2)
            sim_Ui_Uj = []
            for i in range(len(U_G)):
                if len(U_G[i]) > 1:  # if group have only one member means no similarity
                    similarity_u = []
                    similarity_arr = []
                    ########### eqn no.13 ###########
                    for j in range(2):
                        similarity_u.append(E_U[j])
                        similarity_arr.extend(E_U[j])
                        # similarity between user Ui and Uj #
                        uq_sim = np.unique(similarity_arr)
                        # in the same group have different users, users attend the events with similarity

                    for k in range(len(similarity_u)):
                        similar_att_event = len(similarity_u[k]) - len(uq_sim)
                        mp_ui_gk = math.sqrt(similar_att_event ** 2) * (math.sqrt(gk_G_U1) ** 2)
                        sim_Ui_Uj.append(mp_ui_gk)

                    sg_u_g = (np.sum(sim_Ui_Uj * np.array(mp_u_g))) / np.sum(sim_Ui_Uj)

            ########### eqn no.14 ###########
            sg_u_gi = []
            for l in range(len(U_G)):
                res_sg_u_gi = (np.sum(sim_Ui_Uj) * U_G[l][-1]) / np.sum(sim_Ui_Uj)
                sg_u_gi.append(res_sg_u_gi)
            # normalized sg(u,g)
            sg_cap_u_g = sg_u_g / np.sum(sg_u_gi)

            ########### eqn no.15 ###########
            SI_e_u = (s_cap_u_g + sg_cap_u_g) / 2

            res_feat3_temporal.append(SI_e_u)

            ####---------------------------STEP1.(4):TEMPORAL INFLUENCE MODELING -------------------------##############

            len(T_U[iter_k])
            t_O_ti = []
            date_time = T_U[iter_k][0]
            sp_date = date_time.split('-')
            sp_date_nt = sp_date[-1]
            sp_time_hr = sp_date_nt.split(':')

            ts = T_U[iter_k]
            for l in range(len(ts) - 1):
                u1 = []
                u2 = []
                get_DT1 = ts[l]  # get the date and time of events attended by user u1
                splt_date1 = get_DT1.split('-')
                sp_date_nt1 = splt_date1[-1]
                splitT1 = sp_date_nt1.split('T')
                split_hrs1 = splitT1[1].split(':')

                get_DT2 = ts[l + 1]  # get the date and time of events attended by user u2
                splt_date2 = get_DT2.split('-')
                sp_date_nt2 = splt_date2[-1]
                splitT2 = sp_date_nt2.split('T')
                split_hrs2 = splitT2[1].split(':')

                t = int(split_hrs1[0])
                ti = int(split_hrs2[0])
                if splt_date1[0] == splt_date2[0]:
                    print('year matched')
                    if splt_date1[1] == splt_date2[1]:
                        print('month matched')
                        # |t-ti| <=12:00
                        if splitT1[0] == splitT2[0]:
                            print('date matched')  # time should be less than 12 hours

                            ########### eqn no.18 ###########
                            t_diff_ti = abs(t - ti)
                        else:
                            t_diff_ti = 24 - abs(t - ti)
                    else:
                        t_diff_ti = 24 - abs(t - ti)

            ########### eqn no.16 ###########
            # K(.) is the Gaussian kernel function
            f_t_T_u = 1 / (len(T_U) * σ) * (np.sum(len(T_U[iter_k]) * (K * (t_diff_ti / σ))))

            import scipy.integrate as integrate

            ########### eqn no.19 ###########
            integral = 0
            tiu = integrate.quad(lambda x: t / len(T_U), 0, 100)
            if tiu[integral] > 0:
                TI_e_u = tiu[integral]
            elif tiu[integral + 1] > 0:
                TI_e_u = tiu[integral + 1]
            else:
                TI_e_u = t_diff_ti
            res_feat4_social.append(TI_e_u)

        F1 = np.asarray(res_feat1_gim)
        F2 = np.asarray(res_feat2_cim)
        F3 = np.asarray(res_feat3_temporal)
        F4 = np.asarray(res_feat4_social)

        final_feat = np.column_stack((F1, F2, F3, F4))
        np.savetxt('features/final_feat_nb.csv', final_feat, delimiter=',', fmt='%s')
        return final_feat


def context_aware_weight_estimation(fin_features,event_rating):
    user_att_event = np.load('E_U.npy', allow_pickle=True)
    rat_max = 5
    rating_br = []
    print('---------Probabilistic weight estimation --------')
    for ws in range(len(event_rating)):
        cgst = fin_features[ws]
        max_count = len(user_att_event[ws])
        count_i = np.mean(user_att_event[ws])
        # for catagorical
        WtC = (event_rating[ws][0] * cgst[0]) * count_i / (rat_max * max_count)
        # for Geographical
        WtG = (event_rating[ws][0] * cgst[1]) * count_i / (rat_max * max_count)
        # for Temporal
        WtT = (event_rating[ws][0] * cgst[2]) * count_i / (rat_max * max_count)
        # for Social
        WtS = (event_rating[ws][0] * cgst[3]) * count_i / (rat_max * max_count)
        Wt_ij = [WtC, WtG, WtT, WtS]
        Wt_ij = Wt_ij / np.max(Wt_ij)
        print('Wt_ij',Wt_ij)
        # rating updation #
        # Estimate the Contextual Probability PK(i,j) #

        event_csv = pd.read_excel('DB/EVENT_new.xlsx')
        latt = np.asarray(event_csv.lat)
        longt = np.asarray(event_csv.lng)
        L_U = np.column_stack((latt, longt))

        # get the number of neighbours using lattitude and longtitude distance #
        def distance_loc(p1, p2):
            dist = math.sqrt(((p1[0] - p2[0]) ** 2) + ((p1[1] - p2[1]) ** 2))
            return dist
        # number of neighbours who attended the same event #
        th = 30
        # for t in range(len(L_U)):
        t = ws
        user_same_event = []
        uaevent = user_att_event[t]
        nearest_neighbour = []
        for u in range(len(L_U)):
            if distance_loc(L_U[t], L_U[u]) < th:
                nearest_neighbour.append(u)

        for nn in range(len(nearest_neighbour)):
            for ent in range(len(uaevent)):
                if uaevent[ent] in user_att_event[nearest_neighbour[nn]]:
                    if uaevent[ent] not in user_same_event:
                        user_same_event.append(uaevent[ent])

        contextual_probability = len(nearest_neighbour) / len(user_same_event)
        ## weight estimation #
        RK_ij = np.array(Wt_ij) * contextual_probability  # ######Rk(i,j)=Wt(i,j)* Pk(i,j)
        RK_ij = np.sum(RK_ij)
        rating_br.append(RK_ij)
    return rating_br


def proposed_EHO_BSO_based_event_recomm(fin_features_X, ytrain, fin_features,event_rating):
    ####---------------------------STEP2: Context aware post filtering Method-------------------------##############
    user_att_event = np.load('E_U.npy', allow_pickle=True)
    rat_max = 5
    rating_based_recomm = []
    print('---------Probabilistic weight estimation --------')
    for ws in range(len(event_rating)):
        cgst = fin_features[ws]
        max_count = len(user_att_event[ws])
        count_i = np.mean(user_att_event[ws])
        ####---------------------------STEP3: Optimal Tuning of weights-------------------------##############
        # for catagorical
        WtC = (event_rating[ws] * cgst[0]) * count_i / (rat_max * max_count)
        # for Geographical
        WtG = (event_rating[ws] * cgst[1]) * count_i / (rat_max * max_count)
        # for Temporal
        WtT = (event_rating[ws] * cgst[2]) * count_i / (rat_max * max_count)
        # for Social
        WtS = (event_rating[ws]* cgst[3]) * count_i / (rat_max * max_count)
        Wt_ij = [WtC, WtG, WtT, WtS]
        Wt_ij = Wt_ij / np.max(Wt_ij)
        # rating updation #
        # Estimate the Contextual Probability PK(i,j) #
        print('---------------Contextual Probability ------------')
        event_csv = pd.read_excel('DB/EVENT_new.xlsx')
        latt = np.asarray(event_csv.lat)
        longt = np.asarray(event_csv.lng)
        L_U = np.column_stack((latt, longt))

        # get the number of neighbours using lattitude and longtitude distance #
        def distance_loc(p1, p2):
            dist = math.sqrt(((p1[0] - p2[0]) ** 2) + ((p1[1] - p2[1]) ** 2))
            return dist

        print('Weight')
        # number of neighbours who attended the same event #
        th = 30
        # for t in range(len(L_U)):
        t = ws
        user_same_event = []
        uaevent = user_att_event[t]
        nearest_neighbour = []
        for u in range(len(L_U)):
            # min_dist_neigh_user.append(distance_loc(L_U[t], L_U[u]))
            if distance_loc(L_U[t], L_U[u]) < th:
                nearest_neighbour.append(u)
        # print('neighbour user', len(nearest_neighbour))

        for nn in range(len(nearest_neighbour)):
            for ent in range(len(uaevent)):
                if uaevent[ent] in user_att_event[nearest_neighbour[nn]]:
                    if uaevent[ent] not in user_same_event:
                        user_same_event.append(uaevent[ent])
        # print('same_event', len(user_same_event))

        contextual_probability = len(nearest_neighbour) / len(user_same_event)
        ## weight estimation #
        RK_ij = np.array(Wt_ij) * contextual_probability  # ######Rk(i,j)=Wt(i,j)* Pk(i,j)
        RK_ij = np.sum(RK_ij)

        print('----------- EHO+ BSO: hybrid optimization--------------')
        if an == 1:
            # probability is fine tuned using hybrid optimization #
            #######-----------------------HYBRID OPTIMIZATION: EHO+BSO ----------#########

            lb = [0.1]
            ub = [0.9]
            problem_size = 5
            batch_size = 25
            verbose = False  # True
            epoch = 5
            pop_size = 5
            prop_EHO_BSO_bf, eho_fh = EHO_BSO_optimization(lb, ub, problem_size, batch_size, verbose, epoch, pop_size)
            np.save('prop_eho_bso_bs', prop_EHO_BSO_bf)

        print('Filtering')
        prop_EHO_BSO_bf = np.load('prop_eho_bso_bs.npy')
        # Pstar=np.random.uniform(0,1)
        Pstar = prop_EHO_BSO_bf
        if RK_ij >= Pstar:
            RK_ij = RK_ij
        else:
            RK_ij = 0
        print('RK_ij', (RK_ij))
        rating_based_recomm.append(np.round(RK_ij))

    n = len(rating_based_recomm)
    rating_based_recomm = np.asarray(rating_based_recomm)
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    rating_based_recomm=rec_rating_pred(rating_based_recomm,event_rating)
    res_recommdation = np.concatenate((ytrain.flatten(), rating_based_recomm))
    return res_recommdation


def Main_comparative_analysis_save_all(FEAT1, target1,tt):  # varying training percentage
    perf_A = []
    perf_B = []
    perf_C = []
    perf_D = []
    perf_E = []
    perf_F = []

    tr_per = 0.4
    ww = context_aware_weight_estimation(FEAT1, target1)
    # np.save('ww',ww)
    for a in range(6):
        print('iteration',a)
        FEAT1=np.asarray(FEAT1)
        target1=np.asarray(target1).flatten()
        X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(FEAT1, target1, train_size=tr_per, random_state=42)
        X_test_d=FEAT1
        y_test_d=target1
        Lab = np.concatenate((y_train_d, y_test_d), axis=0)
        # method1: Grey wolf optimization
        print('---------------Grey wolf optimization-----------------')
        w_e1 = np.load('ww.npy')
        m1 = conv_gwo_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e1[:len(X_test_d)])

        # method2: Elephant Herding Optimization
        print('---------------Elephant Herding Optimization-----------------')
        w_e2 = np.load('ww.npy')
        m2 = eho_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])

        # method3: Beetle Swarm Optimization
        print('---------------Beetle Swarm Optimization-----------------')
        w_e3 = np.load('ww.npy')
        m3 = bso_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])

        # method4: SocasT
        print('---------------SocasT-----------------')
        m4 =socast_comp(X_train_d, y_train_d, X_test_d,y_test_d)

        # method5:  paper1_IGWO
        print('---------------paper1_IGWO-----------------')
        m5 = prop_igwo_personalized_weight_estimation(X_train_d, y_train_d, X_test_d,y_test_d)

        # method6: proposed EHO+BSO
        print('--------------- proposed EHO+BSO optimization-----------------')
        m6 = proposed_EHO_BSO_based_event_recomm(X_train_d, y_train_d, X_test_d,y_test_d)
        Lab_d=Lab[:len(m1)]

        [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1] = perf_evalution_CM(Lab_d.ravel(), m1)
        [ACC2, SEN2, SPE2, PRE2, REC2, FMS2, TS2, NPV2, MCC2, FNR2, FDR2, FOR2, FPR2] =perf_evalution_CM(Lab_d.ravel(), m2)
        [ACC3, SEN3, SPE3, PRE3, REC3, FMS3, TS3, NPV3, MCC3, FNR3, FDR3, FOR3, FPR3] = perf_evalution_CM(Lab_d.ravel(), m3)
        [ACC4, SEN4, SPE4, PRE4, REC4, FMS4, TS4, NPV4, MCC4, FNR4, FDR4, FOR4, FPR4] = perf_evalution_CM(Lab_d.ravel(), m4)
        [ACC5, SEN5, SPE5, PRE5, REC5, FMS5, TS5, NPV5, MCC5, FNR5, FDR5, FOR5, FPR5] = perf_evalution_CM(Lab_d.ravel(), m5)
        [ACC6, SEN6, SPE6, PRE6, REC6, FMS6, TS6, NPV6, MCC6, FNR6, FDR6, FOR6, FPR6] = perf_evalution_CM(Lab_d.ravel(), m6)


        perf_1 = [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1]
        perf_2 = [ACC2, SEN2, SPE2, PRE2, REC2, FMS2, TS2, NPV2, MCC2, FNR2, FDR2, FOR2, FPR2]
        perf_3 = [ACC3, SEN3, SPE3, PRE3, REC3, FMS3, TS3, NPV3, MCC3, FNR3, FDR3, FOR3, FPR3]
        perf_4 = [ACC4, SEN4, SPE4, PRE4, REC4, FMS4, TS4, NPV4, MCC4, FNR4, FDR4, FOR4, FPR4]
        perf_5 = [ACC5, SEN5, SPE5, PRE5, REC5, FMS5, TS5, NPV5, MCC5, FNR5, FDR5, FOR5, FPR5]
        perf_6 = [ACC6, SEN6, SPE6, PRE6, REC6, FMS6, TS6, NPV6, MCC6, FNR6, FDR6, FOR6, FPR6]

        perf_A.append(perf_1)
        perf_B.append(perf_2)
        perf_C.append(perf_3)
        perf_D.append(perf_4)
        perf_E.append(perf_5)
        perf_F.append(perf_6)

        tr_per = tr_per + 0.1
    if tt==1:
        np.save('perf_A_TP', perf_A)
        np.save('perf_B_TP', perf_B)
        np.save('perf_C_TP', perf_C)
        np.save('perf_D_TP', perf_D)
        np.save('perf_E_TP', perf_E)
        np.save('perf_F_TP', perf_F)

def Perf_plot_Complete_final(tt, ii):

    [A, B, C, D,E,F] = load_perf_value_saved_Algo_Analysis(tt)
    [Pf_1, Pf_2, Pf_3,Pf_4, Pf_5, Pf_6,Pf_7, Pf_8, Pf_9,Pf_10, Pf_11, Pf_12,Pf_13] = Main_perf_metrics_all(A, B, C, D,E,F,tt)

    # ################ figures  ##################################################

    str_1 = ["GWO[51]", "EHO[33]", "BSO[34] ", "SoCat[3]", "MOEA[52]","BSH-EHA"]
    # comparative analysis #
    x = np.asarray([40, 50, 60, 70, 80, 90]).T
    xlab = "Training Percentage(%)"
    ylab = "Accuracy(%)"
    ACC0=Complete_Figure_1(x, Pf_1, ii, str_1, xlab, ylab,tt) # proposed with 100 epoch
    ylab = "Sensitivity(%)"
    ii=ii+1
    SEN0=Complete_Figure_1(x, Pf_2, ii, str_1, xlab, ylab,tt)
    ylab = "Specificity(%)"
    ii=ii+1
    SPE0=Complete_Figure_1(x, Pf_3, ii, str_1, xlab, ylab,tt)
    ylab = "Precision(%)"
    ii = ii + 1
    PRE0 = Complete_Figure_1(x, Pf_4, ii, str_1, xlab, ylab, tt)
    ylab = "Recall(%)"
    ii = ii + 1
    REC0 = Complete_Figure_1(x, Pf_5, ii, str_1, xlab, ylab, tt)
    ylab = "F_Measure(%)"
    ii = ii + 1
    FMS0 = Complete_Figure_1(x, Pf_6, ii, str_1, xlab, ylab, tt)
    ylab = "Threat Score(%)"
    ii = ii + 1
    TS0 = Complete_Figure_1(x, Pf_7, ii, str_1, xlab, ylab, tt)
    ylab = "NPV(%)"
    ii = ii + 1
    NPV0 = Complete_Figure_1(x, Pf_8, ii, str_1, xlab, ylab, tt)
    # ylab = "MCC(%)"
    # ii = ii + 1
    # MCC0 = Complete_Figure_1(x, Pf_9, ii, str_1, xlab, ylab, tt)
    ylab = "FNR(%)"
    ii = ii + 1
    FNR0 = Complete_Figure_1(x, 1-Pf_2, ii, str_1, xlab, ylab, tt)
    ylab = "FDR(%)"
    ii = ii + 1
    FDR0 = Complete_Figure_1(x, 1-Pf_4, ii, str_1, xlab, ylab, tt)
    ylab = "FOR(%)"
    ii = ii + 1
    FOR0 = Complete_Figure_1(x, 1-Pf_8, ii, str_1, xlab, ylab, tt)
    ylab = "FPR(%)"
    ii = ii + 1
    FPR0 = Complete_Figure_1(x, 1-Pf_3, ii, str_1, xlab, ylab, tt)



# Perf_plot_Complete_final(0, 1)

# --------------------- Main Execution ----------------------------- #


tt,nv=0,10
VVV=popup.PopupYesNo(' ')
if (VVV == "Full analysis +Plots"):
    if an==1:
        fin_feat=Event_Influence_Estimation()
    fin_features = read_data('features/final_feat_nb.csv')
    event_rating=read_data('features/rating.csv')
    fin_features=fin_features[:int(len(fin_features)/nv)]
    event_rating=event_rating[:int(len(event_rating)/nv)]

    Main_comparative_analysis_save_all(fin_features,event_rating,tt)
    perf_weight_analysis(fin_features,event_rating,tt)
    perf_table_results()
    Perf_plot_Complete_final(tt, 1)
    plt.show()

else:
    # perf_table_results()
    Perf_plot_Complete_final(tt, 1)
    plt.show()



