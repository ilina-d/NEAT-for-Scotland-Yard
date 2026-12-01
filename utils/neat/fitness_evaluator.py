from .genome import Genome
from .feed_forward_network import FeedForwardNet
from utils.players import RandomPlayer, GreedyPlayer, FFNPlayer, XNetPlayer, DNetPlayer
from utils.neural_nets.mrx_nets import XNet3L
from utils.neural_nets.detective_nets import DNet5LW
from utils.simulator import Simulator


class FitnessEvaluator:
    """ Evaluator to estimate the fitness of an individual or genome. """

    PLAYER_MAPS = {
        'random': RandomPlayer,
        'greedy': GreedyPlayer,
        'ffn': FFNPlayer,
        'best_x_gnn': XNetPlayer,
        'best_d_gnn': DNetPlayer
    }

    _gnn_cache = {}

    @classmethod
    def _get_cached_gnn_opponent(cls, kind: str) -> XNet3L | DNet5LW:
        """ When running generations, use a cached GNN opponent to avoid reload time. """

        if kind not in cls._gnn_cache:
            if kind == 'd':
                net = DNet5LW()
                net.load_weights('5LW_BestTrained')
            else:
                net = XNet3L()
                net.load_weights('3L_BestTrained')

            cls._gnn_cache[kind] = net

        return cls._gnn_cache[kind]


    @classmethod
    def evaluate(cls, genome: Genome, opponent: str = 'random', num_sims = 1_000, num_workers = 4,
                 print_out: bool = False, keep_alive = False) -> float:
        """
        Give the Genome a fitness score, calculated by its win rate.

        Arguments:
            genome: The genome that need to be evaluated.
            opponent: The opponent it will face in the Simulations.
                      (could be one of the following: "random", "greedy", "best_gnn")
            num_sims: How many games to simulate against the opponent.
            num_workers: How many workers to use when simulating.
            print_out: Whether to print the simulation progress and results.
            keep_alive: Whether to keep processes alive in the simulator between evaluations.

        Returns:
            The win rate of the Genome.
        """

        x_player = opponent
        d_player = opponent

        x_args = {'name': 'x'}
        d_args = {}

        if genome.genome_type == "X":
            x_player = 'ffn'
            x_args['ffn'] = FeedForwardNet(genome)

            if opponent == "best_gnn":
                d_player = 'best_d_gnn'
                d_args['net'] = cls._get_cached_gnn_opponent('d')
        else:
            d_player = 'ffn'
            d_args['ffn'] = FeedForwardNet(genome)

            if opponent == "best_gnn":
                x_player = 'best_x_gnn'
                x_args = {'net': cls._get_cached_gnn_opponent('x')}

        x_player = cls.PLAYER_MAPS[x_player]
        d_player = cls.PLAYER_MAPS[d_player]

        sim = Simulator(
            detective_r = d_player(name = 'r', **d_args),
            detective_g = d_player(name = 'g', **d_args),
            detective_b = d_player(name = 'b', **d_args),
            detective_o = d_player(name = 'o', **d_args),
            detective_p = d_player(name = 'p', **d_args),
            mr_x = x_player(**x_args),
            num_sims = num_sims,
            measure_performance = False,
            num_workers = num_workers,
            print_out = print_out,
            keep_alive= keep_alive
        )
        sim.start()

        if genome.genome_type == "X":
            wr = sim.x_wr
        else:
            wr = sim.d_wr

        genome.fitness = wr
        return wr


__all__ = ["FitnessEvaluator"]