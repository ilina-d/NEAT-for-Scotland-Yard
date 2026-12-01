import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # FORCES CPU USAGE!
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = 'hide'

from multiprocessing import freeze_support
from utils.game import Game
from utils.simulator import Simulator

from utils.players import \
    RandomPlayer, UserPlayer, ExplorerPlayer, GreedyPlayer, \
    XNetPlayer, XNetSemiRandomPlayer, TrainingXNetPlayer, \
    DNetPlayer, TrainingDNetPlayer, FFNPlayer

from utils.neural_nets.trainers import MrXTrainer, DetectiveTrainer

from utils.neural_nets.detective_nets import DNet3L, DNet5L, DNet5LW, DNet5LRes
from utils.neural_nets.mrx_nets import XNet3L, XNet5LRes, XNet5L, XNet5LW

from utils.neat import Genome, NeuronGene, LinkGene, FeedForwardNet

from utils.neat.population import Population


def main():

    pop = Population('pop_1', 'X', population_size=1000, elites_per_species=2, eval_opp='best_gnn',
                     eval_num_sims=500, eval_num_workers=10, print_logs=True, print_gen_progress=True)

    pop.run_generations(10)

    pop.save_population()


if __name__ == '__main__':
    freeze_support()
    main()
    input('... preventing program from closing by waiting for input ...')
