import json
import os
import random
import statistics
from . import Genome
from .offspring_generator import OffspringGenerator
from .fitness_evaluator import FitnessEvaluator


class Population:
    """ A set of individuals grouped in species. """

    c1 = 1.0
    c2 = 1.0
    c3 = 0.4
    compatability_thr = 6.0
    nudge_thr_pos = 0.3
    nudge_thr_neg = 0.1
    thr_min_val = 2.0
    thr_max_val = 9.0

    target_num_spec = 15
    singleton_die_out = 5

    dropoff_age = 15
    stagnation_penalty = 0.01
    min_offspring_for_elites = 5

    len_eq = 110
    len_mi = len_eq - 4
    bar = 70

    def __init__(self, name: str, genome_type: str, population_size: int = None, elites_per_species: int = 0,
                 mating_pool_perc: float = 0.2, generations_until_repop: int = 20, print_logs: bool = False,
                 eval_num_workers: int = 8, eval_opp: str = 'random', eval_num_sims: int = 1000,
                 print_gen_progress: bool = False) -> None:
        """
        Load or create a population of individuals.

        Arguments:
            name: The name of the population.
            genome_type: The type of the Genomes in the population (can be 'X' or 'D').
            population_size: The size of the population, only passed when creating a fresh population.
            elites_per_species: The number of elites per species. These are the best individuals of a group and
                                are copied over to the new generation unchanged.
            mating_pool_perc: The percent of the species that is taken (after being ranked) to make up the mating pool.
            generations_until_repop: If the population does not see improvement in this number of generations,
                                     only the top 2 species will be allowed to reproduce.
            print_logs: Whether to print the logs.
            eval_num_workers: Number of workers to use when evaluating fitness.
            eval_opp: Opponent type when evaluating fitness.
            eval_num_sims: Number of games to play when evaluating fitness.
            print_gen_progress: Whether to print a progress bar for each generation.
        """

        self.genome_type = genome_type
        self.name = name
        start = 'mrx' if genome_type == 'X' else 'detective'
        self.path = 'populations/' + start + '_populations/' + name

        self.size = population_size

        self.genomes = {}
        self.species = {}
        self.mean_fitness = {}
        self.generation = 0
        self.last_species_id = 0
        self.gen_pop_improved = 0
        self.best_pop_mean = -1
        self.mean_fitness_per_gen = []

        self.max_genome_id = -1

        self.best_indiv = None
        self.best_fitness = -1
        self.gen_found = -1
        self.creation_log = {}

        self.elites_per_spec = elites_per_species
        self.gens_until_repop = generations_until_repop

        self.mating_pool_perc = mating_pool_perc
        self.singleton_life_spans = {}
        self.spec_best_fitness = {}
        self.spec_last_improved = {}
        self.games_played = {}

        self.logs = ''
        self.print_logs = print_logs
        self.eval_num_workers = eval_num_workers
        self.eval_opp = eval_opp
        self.eval_num_sims = eval_num_sims
        self.print_gen_progress = print_gen_progress

        self.offspring_gen = OffspringGenerator(self.path, self.genome_type)

        if os.path.isdir(self.path + '/genomes'):
            self._load_from_path()
        else:
            self._initialize_population()


    def run_generations(self, num_generations: int) -> None:
        """ Run generations on the population. """

        self._log(f"\n\n! Running {num_generations} generations...")
        self._log(f"| Number of games simulated per evaluation: {self.eval_num_sims}")
        self._log(f"| Opponent in evaluation sims: {self.eval_opp}")

        for _ in range(num_generations):
            self.run_generation()


    def _load_from_path(self) -> None:
        """ Load a saved population. """

        files = [os.path.splitext(f)[0] for f in os.listdir(self.path + '/genomes') if os.path.isfile(os.path.join(self.path + '/genomes', f))]
        files.remove('best_individual')

        for f in files:
            genome = Genome.load_from_file(f"{self.path}/genomes/{f}")
            self.genomes[genome.genome_id] = genome

            if genome.species_id not in self.species:
                self.species[genome.species_id] = []

            self.species[genome.species_id].append(genome.genome_id)

            if genome.species_id not in self.mean_fitness:
                self.mean_fitness[genome.species_id] = 0

            self.mean_fitness[genome.species_id] += genome.fitness

        for spec in self.mean_fitness:
            self.mean_fitness[spec] = self.mean_fitness[spec] / len(self.species[spec])

        self.max_genome_id = max(self.genomes)

        with open(f'{self.path}/data.json', 'r') as file:
            data = json.load(file)

        self.creation_log = {int(key): val for key, val in data['creation_log'].items()}
        self.size = data['size']
        self.best_fitness = data['best_fitness']
        self.gen_found = data['gen_found']
        self.best_indiv = Genome.load_from_file(f"{self.path}/genomes/best_individual")
        self.last_species_id = data['last_spec_id']
        self.generation = data['generation']
        self.best_pop_mean = data['best_pop_mean']
        self.gen_pop_improved = data['gen_pop_improved']
        self.mean_fitness_per_gen = data['mean_fitness_per_gen']
        self.compatability_thr = data.get('current_compatability_thr', Population.compatability_thr)
        self.singleton_life_spans = {int(s): n for s, n in data['singleton_life_spans'].items()}
        self.spec_best_fitness = {int(s): v for s, v in data['spec_best_fitness'].items()}
        self.spec_last_improved = {int(s): v for s, v in data['spec_last_improved'].items()}
        if not self.spec_best_fitness:
            self._update_species_stagnation()
        self.games_played = {int(g): n for g, n in data['games_played'].items()}


    def _initialize_population(self) -> None:
        """ Create a new fresh population. """

        rates = self.offspring_gen.get_mutation_rates()

        self._log(f"Evolutionary Parameters:")
        self._log(f"C1: {self.c1}, C2: {self.c2}, C3: {self.c3}, Compatability Threshold: {self.compatability_thr}")
        self._log(f"Number of individuals: {self.size}")
        self._log(f"Number of elites per species: {self.elites_per_spec}")
        self._log(f"Mating pool composition: Top {self.mating_pool_perc * 100:.2f}% of individuals per species")
        self._log(f"Number of generations without improvement until pool is cut to top 2 species: {self.gens_until_repop}")
        self._log(f"\nMutation Rates:")
        for mutation, chance in rates:
            self._log(f"{mutation}: {chance}")
        self._log(f"\nNumber of games simulated per initial evaluation: {self.eval_num_sims}")
        self._log(f"Opponent in initial evaluation sims: {self.eval_opp}")

        self._log(f"\nGENERATION: 0 " + ("=" * self.len_eq))

        for i in range(1, self.size + 1):
            genome = Genome(self.genome_type, genome_id = i)
            self.genomes[i] = genome

        self.species[0] = [i for i in range(1, self.size + 1)]

        total_fitness = 0

        for g_id in self.genomes:
            genome = self.genomes[g_id]
            total_fitness += FitnessEvaluator.evaluate(genome, num_workers=self.eval_num_workers,
                                                       opponent=self.eval_opp, num_sims=self.eval_num_sims,
                                                       print_out=False, keep_alive=True)
            if self.print_gen_progress:
                self._print_bar(percent_done = g_id / self.size)

            if genome.fitness > self.best_fitness:
                self.best_indiv = genome
                self.best_fitness = genome.fitness

            self.games_played[g_id] = self.eval_num_sims

        self.gen_found = 0
        self.creation_log[0] = 0

        self.mean_fitness[0] = total_fitness / self.size

        self.max_genome_id = self.size
        self.best_pop_mean = self.mean_fitness[0]
        self.gen_pop_improved = 0
        self.mean_fitness_per_gen.append(self.mean_fitness[0])

        self._update_species_stagnation()

        self._log_gen()


    def save_population(self) -> None:
        """ Save the population and all of its individuals. """

        os.makedirs(self.path + '/genomes', exist_ok=True)

        for file in os.listdir(self.path + '/genomes'):
            os.remove(f'{self.path}/genomes/{file}')

        for g_id in self.genomes:
            Genome.save_to_file(self.genomes[g_id], file_name=str(g_id), path=self.path + '/genomes')

        Genome.save_to_file(self.best_indiv, file_name="best_individual", path=self.path + '/genomes')

        data = {
            'best_pop_mean': self.best_pop_mean,
            'gen_pop_improved': self.gen_pop_improved,
            'best_fitness': self.best_fitness,
            'gen_found': self.gen_found,
            'size': self.size,
            'creation_log': self.creation_log,
            'last_spec_id': self.last_species_id,
            'generation': self.generation,
            'mean_fitness_per_gen': self.mean_fitness_per_gen,
            'current_compatability_thr': self.compatability_thr,
            'singleton_life_spans': self.singleton_life_spans,
            'spec_best_fitness': self.spec_best_fitness,
            'spec_last_improved': self.spec_last_improved,
            'games_played': self.games_played
        }

        with open(f'{self.path}/data.json', 'w') as file:
            json.dump(data, file)

        with open(f'{self.path}/logs.txt', 'a+') as file:
            file.write(self.logs)

        self.logs = ''

        self.offspring_gen.save_id_dict()


    def _print_bar(self, percent_done: float) -> None:
        """ Helper for showing generation progress. """

        print(
            f'\r\033[K'
            f'Generation Progress: Creating offspring... '
            f'{str(round(percent_done * 100, 2)) + "%":<6} '
            f'[{"=" * int(self.bar * percent_done)}{"-" * int(self.bar - int(self.bar * percent_done))}] '
            , end=''
        )
        if percent_done == 1.0:
            print()


    def _log(self, text: str) -> None:
        """ Update the logs with new data. """

        self.logs += f'{text}\n'
        if self.print_logs:
            print(text)


    def _log_gen(self) -> None:
        """ Update the logs with stats from the current generation. """

        fitness = {}
        total_fitness = []
        neurons = {}
        total_neurons = []
        links = {}
        total_links = []
        for spec_id in self.species:
            fitness[spec_id] = [self.genomes[g_id].fitness for g_id in self.species[spec_id]]
            total_fitness.extend(fitness[spec_id])

            neurons[spec_id] = [len(self.genomes[g_id].neuron_genes) for g_id in self.species[spec_id]]
            total_neurons.extend(neurons[spec_id])

            links[spec_id] = [len(self.genomes[g_id].link_genes) for g_id in self.species[spec_id]]
            total_links.extend(links[spec_id])

        total_fitness.sort()
        total_neurons.sort()
        total_links.sort()

        self._log(f"Generation Stats: " + (self.len_mi * "-"))
        self._log(f"\nPOPULATION SIZE: {self.size}")
        self._log(f"GENS SINCE POPULATION MEAN IMPROVED: {self.generation - self.gen_pop_improved}")
        self._log(f"FITNESS | Best: {total_fitness[-1]:.2f}, Mean: {statistics.mean(total_fitness):.2f}, Median: {statistics.median(total_fitness):.2f}, Worst: {total_fitness[0]:.2f}, Std: {statistics.pstdev(total_fitness):.2f}, "
                  f"Best ever: {self.best_fitness:.2f} - found on generation: {self.gen_found}")
        self._log(f"HIDDEN NEURON COUNTS | Mean: {statistics.mean(total_neurons):.2f}, Max: {total_neurons[-1]}, Best ever individual: {len(self.best_indiv.neuron_genes)}")
        self._log(f"LINK COUNTS | Mean: {statistics.mean(total_links):.2f}, Max: {total_links[-1]}, Best ever individual: {len(self.best_indiv.link_genes)}")

        self._log(f"\nSpecies Stats: " + ((self.len_mi + 3) * "-"))
        self._log(f"CURRENT COUNT: {len(self.species)} (target {self.target_num_spec})")
        self._log(f"COMPATABILITY_THR: {self.compatability_thr:.2f}")
        self._log(f"SINGLETON COUNT: {sum(len(s) == 1 for s in self.species.values())}")
        for spec_id in self.species:
            sf = sorted(fitness[spec_id])
            sn = sorted(neurons[spec_id])
            sl = sorted(links[spec_id])

            self._log(f"\nSpecies {spec_id}:")
            self._log(f"\tSIZE: {len(self.species[spec_id])}")
            self._log(f"\tGEN CREATED: {self.creation_log[spec_id]}")
            self._log(f"\tFITNESS | Best: {sf[-1]:.2f}, Mean: {statistics.mean(sf):.2f}, Median: {statistics.median(sf):.2f}, Worst: {sf[0]:.2f}, Std: {statistics.pstdev(sf):.2f}")
            self._log(f"\tHIDDEN NEURON COUNTS | Mean: {statistics.mean(sn):.2f}, Max: {sn[-1]}")
            self._log(f"\tLINK COUNTS | Mean: {statistics.mean(sl):.2f}, Max: {sl[-1]}")


    def run_generation(self) -> None:
        """ Move from this generation onto the next. """

        self.generation += 1
        self._log(f"\n\nGENERATION: {self.generation} " + ("=" * (self.len_eq - len(str(self.generation)) + 1)))

        singletons = [s for s in self.species if len(self.species[s]) == 1]

        for s in singletons:
            if self.singleton_life_spans.get(s, 0) >= self.singleton_die_out and len(self.species) > 1:
                self._log(f"! Species {s} has been a singleton for {self.singleton_die_out} generations, it dies out.")
                self.genomes.pop(self.species[s][0])
                self.species.pop(s)
                self.mean_fitness.pop(s)
                self.creation_log.pop(s, None)
                self.singleton_life_spans.pop(s)

        mating_spec = [s for s in self.species if len(self.species[s]) >= 2]

        if self.generation - self.gen_pop_improved > self.gens_until_repop and len(mating_spec) > 2:
            self._log(f"! Population mean fitness has not improved in {self.gens_until_repop} generations, "
                      f"only the top 2 species will reproduce.")

            mating_spec.sort(key=lambda s: self.mean_fitness[s], reverse=True)
            for spec_id in mating_spec[2:]:
                for g_id in self.species[spec_id]:
                    self.genomes.pop(g_id)

                self.mean_fitness.pop(spec_id)
                self.species.pop(spec_id)

        mating_spec = [s for s in self.species if len(self.species[s]) >= 2]

        carried = {s : 1 for s in self.species if len(self.species[s]) == 1}
        offspring_counts = self._allot_offspring(mating_spec, sum(carried.values()))

        for spec_id in mating_spec:
            if offspring_counts[spec_id] >= self.min_offspring_for_elites:
                num_elites = min(self.elites_per_spec, offspring_counts[spec_id], len(self.species[spec_id]))
                carried[spec_id] = num_elites
                offspring_counts[spec_id] -= num_elites

        total_offspring = sum(offspring_counts.values())
        i = 0

        new_species = {s: [] for s in self.species}
        new_mean_fitness = {s: 0.0 for s in self.species}
        new_genomes = {}

        for spec_id in self.species:
            s_gens = sorted([self.genomes[g_id] for g_id in self.species[spec_id]],
                             key = lambda x : x.fitness, reverse = True)

            for e in s_gens[:carried.get(spec_id, 0)]:
                self._rescore(e)
                new_species[spec_id].append(e.genome_id)
                new_genomes[e.genome_id] = e
                new_mean_fitness[spec_id] += e.fitness

            if spec_id not in mating_spec:
                continue

            pool_size = min(len(s_gens), max(2, round(self.mating_pool_perc * len(s_gens))))
            mating_pool = s_gens[:pool_size]

            for _ in range(offspring_counts[spec_id]):
                parent_1, parent_2 = random.sample(mating_pool, 2)
                offspring = self.offspring_gen.cross_parents(parent_1, parent_2)

                self.max_genome_id += 1
                offspring.genome_id = self.max_genome_id

                offspring_spec = self._get_offspring_species(offspring, new_species, new_genomes)
                offspring.species_id = offspring_spec

                if offspring_spec not in new_species:
                    new_species[offspring_spec] = []
                    new_mean_fitness[offspring_spec] = 0.0
                    self.creation_log[offspring_spec] = self.generation

                new_species[offspring_spec].append(offspring.genome_id)
                new_genomes[offspring.genome_id] = offspring

                fitness = FitnessEvaluator.evaluate(offspring, num_workers=self.eval_num_workers,
                                                    opponent=self.eval_opp, num_sims=self.eval_num_sims,
                                                    print_out=False, keep_alive=True)

                new_mean_fitness[offspring_spec] += fitness
                self.games_played[offspring.genome_id] = self.eval_num_sims

                if self.print_gen_progress:
                    i += 1
                    self._print_bar(percent_done = i / total_offspring)

                if fitness > self.best_fitness:
                    self.best_indiv = offspring
                    self.best_fitness = fitness
                    self.gen_found = self.generation

        if self.elites_per_spec == 0:
            self._rescore(self.best_indiv)

        for spec_id in [s for s in new_species if not new_species[s]]:
            self._log(f"! Species {spec_id} received no individuals this generation, it dies out.")
            new_species.pop(spec_id)
            new_mean_fitness.pop(spec_id)
            self.creation_log.pop(spec_id, None)

        for spec_id in new_mean_fitness:
            new_mean_fitness[spec_id] = new_mean_fitness[spec_id] / len(new_species[spec_id])

        self.species = new_species
        self.genomes = new_genomes
        self.mean_fitness = new_mean_fitness

        for s in self.species:
            if len(self.species[s]) == 1:
                self.singleton_life_spans[s] = self.singleton_life_spans.get(s, 0) + 1

        # forget species that died or gained members
        self.singleton_life_spans = {s: n for s, n in self.singleton_life_spans.items() if s in self.species and len(self.species[s]) == 1}

        self.games_played = {g: n for g, n in self.games_played.items() if g in self.genomes}
        self._update_species_stagnation()

        pop_mean = sum(g.fitness for g in self.genomes.values()) / len(self.genomes)
        if pop_mean > self.best_pop_mean:
            self.best_pop_mean = pop_mean
            self.gen_pop_improved = self.generation

        self.mean_fitness_per_gen.append(pop_mean)

        num_spec = len(self.species)
        if num_spec > self.target_num_spec:
            self.compatability_thr += self.nudge_thr_pos
        elif num_spec < self.target_num_spec:
            self.compatability_thr -= self.nudge_thr_neg

        self.compatability_thr = min(self.thr_max_val, max(self.thr_min_val, self.compatability_thr))

        self._log_gen()


    def _allot_offspring(self, species_ids: list[int], carried_over_total: int) -> dict[int, int]:
        """ Split the free spots of the next generation between the given species, proportionally to their mean fitness. """

        free = self.size - carried_over_total
        if free <= 0 or not species_ids:
            return {s: 0 for s in species_ids}

        protected = max(species_ids, key=lambda s: self.spec_best_fitness.get(s, 0))

        fitness = {}
        for s in species_ids:
            fitness[s] = self.mean_fitness[s]
            if s != protected and self.generation - self.spec_last_improved.get(s, self.generation) >= self.dropoff_age:
                fitness[s] *= self.stagnation_penalty
                self._log(f"! Species {s} has not improved in {self.dropoff_age}+ generations, "
                          f"fitness * {self.stagnation_penalty} for offspring allotment.")

        total_mean = sum(fitness.values())
        if total_mean == 0:
            shares = {s: free / len(species_ids) for s in species_ids}
        else:
            shares = {s: free * fitness[s] / total_mean for s in species_ids}

        counts = {s: int(shares[s]) for s in species_ids}
        missing = free - sum(counts.values())
        by_remainder = sorted(species_ids, key=lambda s: shares[s] - counts[s], reverse=True)
        for s in by_remainder[:missing]:
            counts[s] += 1

        return counts


    def _get_offspring_species(self, offspring: Genome, new_species: dict[int, list[int]],
                               new_genomes: dict[int, Genome]) -> int:
        """ Identify what species the offspring belongs in. """

        for spec_id in self.species:
            ind_id = random.choice(self.species[spec_id])
            individual = self.genomes[ind_id]

            if self.genomes_are_similar(individual, offspring):
                return spec_id

        new_spec_ids = [s_id for s_id in new_species if s_id not in self.species]
        for spec_id in new_spec_ids:
            ind_id = random.choice(new_species[spec_id])
            individual = new_genomes[ind_id]

            if self.genomes_are_similar(individual, offspring):
                return spec_id

        self.last_species_id += 1

        return self.last_species_id


    def genomes_are_similar(self, g1: Genome, g2: Genome) -> bool:
        """ Check whether the two individuals are topologically similar. """

        matching, D, E = Population.get_matching_disjoint_excess(g1, g2)

        if matching:
            W = [abs(g1.lid_dict[m_id].weight - g2.lid_dict[m_id].weight) for m_id in matching]
            W = sum(W) / len(W)
        else:
            W = 0

        distance = (self.c1 * E) + (self.c2 * D) + (self.c3 * W)

        return distance < self.compatability_thr


    @staticmethod
    def get_matching_disjoint_excess(g1: Genome, g2: Genome) -> (list[tuple[int, int]], int, int):
        """ Get the list of matching and the number of disjoint and excess link genes in the two individuals: """

        all_links = set(g1.lid_dict)
        all_links.update(set(g2.lid_dict))

        # looking at disjointness as an absolute (ignoring size)
        # N = max((len(g1.lid_dict) + len(g1.nid_dict)), (len(g2.lid_dict) + len(g2.nid_dict)))

        matching = []
        D = 0
        E = 0

        for link in all_links:
            if link in g1.lid_dict and link in g2.lid_dict:
                matching.append(link)
            elif (link in g1.lid_dict and link[0] in g2.nid_dict and link[1] in g2.nid_dict) \
                    or (link in g2.lid_dict and link[0] in g1.nid_dict and link[1] in g1.nid_dict):
                D += 1
            else:
                E += 1

        # return matching, D, E, N
        return matching, D, E


    def _update_species_stagnation(self) -> None:
        """ Track each species' best fitness ever and when it last improved. """

        for s in self.species:
            best = max(self.genomes[g_id].fitness for g_id in self.species[s])
            if s not in self.spec_best_fitness or best > self.spec_best_fitness[s]:
                self.spec_best_fitness[s] = best
                self.spec_last_improved[s] = self.generation

        self.spec_best_fitness = {s: v for s, v in self.spec_best_fitness.items() if s in self.species}
        self.spec_last_improved = {s: v for s, v in self.spec_last_improved.items() if s in self.species}


    def _rescore(self, genome: Genome) -> None:
        """ Play another round of games with a surviving genome and average them into its fitness. """

        old_fitness = genome.fitness
        old_games = self.games_played.get(genome.genome_id, self.eval_num_sims)

        new_fitness = FitnessEvaluator.evaluate(genome, num_workers=self.eval_num_workers,
                                                opponent=self.eval_opp, num_sims=self.eval_num_sims,
                                                print_out=False, keep_alive=True)

        total_games = old_games + self.eval_num_sims
        genome.fitness = (old_fitness * old_games + new_fitness * self.eval_num_sims) / total_games
        self.games_played[genome.genome_id] = total_games

        if genome.genome_id == self.best_indiv.genome_id:
            self.best_indiv = genome
            self.best_fitness = genome.fitness
        elif genome.fitness > self.best_fitness:
            self.best_indiv = genome
            self.best_fitness = genome.fitness
            self.gen_found = self.generation


__all__ = ["Population"]

