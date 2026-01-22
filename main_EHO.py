import random, numpy as np,csv
from numpy.random import uniform
from EHO import BaseEHO, Improved_BaseEHO
from opfunu.type_based.uni_modal import Functions
from opfunu.cec_basic.cec2014_nobias import *
ff = Functions()


PF15 = {
    "domain_range": [-5.12, 5.12],
    "obj_func": ff._step_2__
}
func_paras = [PF15]
func_names = ["F15"]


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
def EHO_BSO_optimization(lb,ub,problem_size,batch_size, verbose, epoch,pop_size):
    obj_func = get_fit
    md1 = Improved_BaseEHO(obj_func, lb, ub, problem_size, batch_size, verbose, epoch, pop_size)
    fh_ieho, best_pos, best_fit, list_loss = md1.train()
    best_pos=np.min(best_pos)
    print(fh_ieho )        # best position
    print('best_pos',best_pos)        # best fitness
    return best_pos, fh_ieho

def conventional_EHO(lb,ub,problem_size,batch_size, verbose, epoch,pop_size):
    obj_func = get_fit  # F15

    md1 = BaseEHO(obj_func, lb, ub, problem_size, batch_size, verbose, epoch, pop_size)
    fh_eho, best_pos, best_fit, list_loss = md1.train()
    best_pos = np.mean(best_pos)
    print(best_pos)        # best position
    print(best_fit)        # best fitness
    return best_pos,fh_eho



from numpy.random import uniform, normal
from numpy import array
from copy import deepcopy
from mealpy.root import Root
import numpy as np

class BaseHBMOEA(Root):
    """
    The original version of: Elephant Herding Optimization (Elephant)
        (Elephant Herding Optimization )
    Link:
        https://doi.org/10.1109/ISCBI.2015.8
    """

    def __init__(self, obj_func=None, lb=None, ub=None, problem_size=50, batch_size=10, verbose=True,
                 epoch=700, pop_size=50, alpha=0.5, beta=0.5, n_clans=5):
        Root.__init__(self, obj_func, lb, ub, problem_size, batch_size, verbose)
        self.epoch = epoch
        self.pop_size = pop_size
        self.alpha = alpha              # a factor that determines the influence of the best in each clan
        self.beta = beta                # a factor that determines the influence of the x_center
        self.n_clans = n_clans
        self.n_individuals = int(self.pop_size / self.n_clans)

    def _creat_population__(self):
        pop = []
        for i in range(0, self.n_clans):
            group = [self.create_solution() for _ in range(0, self.n_individuals)]
            pop.append(group)
        return pop

    def _sort_clan_and_find_center__(self, pop=None):
        centers = []
        for i in range(0, self.n_clans):
            pop[i] = sorted(pop[i], key=lambda item: item[self.ID_FIT])
            center = np.mean(array([item[self.ID_POS] for item in pop[i]]), axis=0)
            centers.append(deepcopy(center))
        return pop, centers

    def train(self):
        pop = self._creat_population__()
        pop, centers = self._sort_clan_and_find_center__(pop)
        pop_best = [item[0] for item in pop]
        g_best = self.get_global_best_solution(pop_best, self.ID_FIT, self.ID_MIN_PROB)
        fh=[]
        for epoch in range(self.epoch):

            # Clan updating operator
            for i in range(0, self.pop_size):
                clan_idx = int(i / self.n_individuals)
                pos_clan_idx = int(i % self.n_individuals)

                if pos_clan_idx == 0:       # The best in clan, because all clans are sorted based on fitness
                    pos_new = self.beta * centers[clan_idx]
                else:
                    pos_new = pop[clan_idx][pos_clan_idx][self.ID_POS] + self.alpha * uniform() * \
                                    (pop[clan_idx][0][self.ID_POS] - pop[clan_idx][pos_clan_idx][ self.ID_POS])
                pos_new = self.amend_position_faster(pos_new)
                fit = self.get_fitness_position(pos_new) ###############fit
                if fit < pop[clan_idx][pos_clan_idx][self.ID_FIT]:
                    pop[clan_idx][pos_clan_idx] = [pos_new, fit]

            # Separating operator
            for i in range(0, self.n_clans):
                pop[i] = sorted(pop[i], key=lambda item: item[self.ID_FIT])
                sol_new = self.create_solution()
                pop[i][-1] = sol_new

            if fit < pop[clan_idx][pos_clan_idx][self.ID_FIT]:
                fh.append(fit)
            else:
                fh.append(pop[clan_idx][pos_clan_idx][self.ID_FIT])

            ## Update the global best
            pop, centers = self._sort_clan_and_find_center__(pop)
            pop_best = [item[0] for item in pop]
            g_best = self.update_global_best_solution(pop_best, self.ID_MIN_PROB, g_best)

            self.loss_train.append(g_best[self.ID_FIT])

            if self.verbose:
                print("> Epoch: {}, Best fit: {}".format(epoch + 1, g_best[self.ID_FIT]))
        self.solution = g_best
        FIT_hist  = np.asarray(fh)
        FIT_hist.sort()
        FIT_hist = FIT_hist[::-1]
        # print(len(fh))
        return FIT_hist,  g_best[self.ID_POS], g_best[self.ID_FIT], self.loss_train


def HB_MOEA(lb,ub,problem_size,batch_size, verbose, epoch,pop_size):
    obj_func = get_fit  # F15
    md1 = BaseHBMOEA(obj_func, lb, ub, problem_size, batch_size, verbose, epoch, pop_size)
    fh_eho, best_pos, best_fit, list_loss = md1.train()
    best_pos = np.mean(best_pos)
    print(best_pos)        # best position
    print(best_fit)        # best fitness
    return best_pos,fh_eho



lb = [0.1]
ub = [0.9]
problem_size = 5
batch_size = 25
verbose = False  # True
epoch = 5
pop_size = 5
eho_bs, eho_fh = HB_MOEA(lb, ub, problem_size, batch_size, verbose, epoch, pop_size)



# lb = [0]
# ub= [1]
# problem_size = 5
# batch_size = 25
# verbose = False     # True
# epoch = 50
# pop_size = 5