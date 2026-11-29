
import random
import math
import statistics
import matplotlib.pyplot as plt

# PARAMETERS
POP_SIZE = 100
GENERATIONS = 100

HEAD = 6
TAIL = HEAD + 1
LENGTH = HEAD + TAIL

MIN_REGEN = 0.05
MAX_REGEN = 0.30

MIN_MUTATION = 0.01
MAX_MUTATION = 0.15
MUTATION_STEP = 0.02

random.seed(10)

FUNCTIONS = ["+", "-", "*", "/", "sin", "cos"]
TERMINALS = ["x", "1", "2", "-1", "0"]

ARITY = {
    "+": 2, "-": 2, "*": 2, "/": 2,
    "sin": 1, "cos": 1
}

# TARGET FUNCTION: y = x^2 + x + 1

def target(x):
    return x*x + x + 1

X_VALUES = [i / 4 for i in range(-12, 13)]
Y_VALUES = [target(x) for x in X_VALUES]


# CREATE GEP CHROMOSOME

def create_chromosome():

    head = [
        random.choice(FUNCTIONS + TERMINALS)
        for _ in range(HEAD)
    ]

    tail = [
        random.choice(TERMINALS)
        for _ in range(TAIL)
    ]

    return head + tail


# DECODE CHROMOSOME

def decode(chromosome):

    position = [0]

    def build():

        if position[0] >= LENGTH:
            return "1"

        symbol = chromosome[position[0]]
        position[0] += 1

        if symbol in TERMINALS:
            return symbol

        if symbol in ARITY:
            children = [
                build() for _ in range(ARITY[symbol])
            ]
            return (symbol, children)

        return "1"

    return build()


# EVALUATE EXPRESSION

def evaluate_tree(tree, x):

    if isinstance(tree, str):

        if tree == "x":
            return x

        return float(tree)

    operator, children = tree

    values = [
        evaluate_tree(child, x)
        for child in children
    ]

    a = values[0]

    if operator == "+":
        return a + values[1]

    if operator == "-":
        return a - values[1]

    if operator == "*":
        return a * values[1]

    if operator == "/":
        if abs(values[1]) < 0.000001:
            return a
        return a / values[1]

    if operator == "sin":
        return math.sin(a)

    if operator == "cos":
        return math.cos(a)


# DISPLAY EXPRESSION

def expression_string(tree):

    if isinstance(tree, str):
        return tree

    operator, children = tree

    if len(children) == 1:
        return operator + "(" + expression_string(children[0]) + ")"

    return "(" + expression_string(children[0]) + " " + operator + " " + expression_string(children[1]) + ")"


# FITNESS FUNCTION

def fitness(chromosome):

    try:
        tree = decode(chromosome)
        error = 0

        for x, actual in zip(X_VALUES, Y_VALUES):

            predicted = evaluate_tree(tree, x)

            if not math.isfinite(predicted) or abs(predicted) > 1e10:
                return 0

            error += (actual - predicted) ** 2

        mse = error / len(X_VALUES)

        return 1 / (1 + mse)

    except (ValueError, OverflowError, ZeroDivisionError):
        return 0


# FITNESS COEFFICIENT

def fitness_coefficient(population):

    scores = [fitness(c) for c in population]

    return (
        statistics.mean(scores)
        + max(scores)
        + min(scores)
    ) / 3


# DGEP-R: ADAPTIVE REGENERATION

def regeneration(population, generation, stagnation):

    rate = MAX_REGEN - (
        (MAX_REGEN - MIN_REGEN)
        * generation / GENERATIONS
    )

    if stagnation >= 5:
        rate = MAX_REGEN

    new_count = int(POP_SIZE * rate)

    population.sort(key=fitness, reverse=True)

    selected = population[:POP_SIZE - new_count]

    new_individuals = [
        create_chromosome()
        for _ in range(new_count)
    ]

    return selected + new_individuals


# DGEP-M: DYNAMIC MUTATION RATE

def dynamic_mutation_rate(current, previous, rate):

    if previous is None:
        return rate

    if current > previous + 0.000001:
        return MIN_MUTATION

    elif current < previous - 0.000001:
        return min(MAX_MUTATION, rate + MUTATION_STEP)

    return rate


# MUTATION

def mutation(chromosome, mutation_rate):

    child = chromosome.copy()

    for i in range(LENGTH):

        if random.random() < mutation_rate:

            if i < HEAD:
                child[i] = random.choice(FUNCTIONS + TERMINALS)
            else:
                child[i] = random.choice(TERMINALS)

    return child


# TRANSPOSITION

def transposition(chromosome):

    child = chromosome.copy()

    start = random.randrange(HEAD)
    end = random.randrange(start + 1, HEAD + 1)

    segment = child[start:end]

    position = random.randrange(HEAD)

    new_head = child[:HEAD]

    new_head = (
        new_head[:position] + segment
        + new_head[position:]
    )[:HEAD]

    child[:HEAD] = new_head

    return child


# RECOMBINATION

def recombination(parent1, parent2):

    point = random.randint(1, LENGTH - 1)

    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]

    return child1, child2


# COMPLETE DGEP ALGORITHM

def DGEP():

    population = [
        create_chromosome()
        for _ in range(POP_SIZE)
    ]

    best_chromosome = None
    best_fitness = -1

    previous_coefficient = None
    mutation_rate = 0.05
    stagnation = 0

    # GRAPH DATA
    best_history = []
    mean_history = []
    mutation_history = []
    diversity_history = []

    for generation in range(GENERATIONS):

        scores = [fitness(c) for c in population]

        current_best = max(scores)
        best_index = scores.index(current_best)

        if current_best > best_fitness:
            best_fitness = current_best
            best_chromosome = population[best_index].copy()
            stagnation = 0
        else:
            stagnation += 1

        current_mean = statistics.mean(scores)

        # Calculate fitness coefficient
        current_coefficient = fitness_coefficient(population)

        # DGEP-R
        population = regeneration(
            population, generation, stagnation
        )

        # DGEP-M
        mutation_rate = dynamic_mutation_rate(
            current_coefficient,
            previous_coefficient,
            mutation_rate
        )

        previous_coefficient = current_coefficient

        # Record graph values
        best_history.append(best_fitness)
        mean_history.append(current_mean)
        mutation_history.append(mutation_rate)

        diversity = len({
            tuple(c) for c in population
        }) / POP_SIZE

        diversity_history.append(diversity)

        # Genetic operations
        children = []

        while len(children) < POP_SIZE:

            parent1 = random.choice(population)
            parent2 = random.choice(population)

            child1 = mutation(parent1, mutation_rate)
            child2 = mutation(parent2, mutation_rate)

            child1 = transposition(child1)
            child2 = transposition(child2)

            child1, child2 = recombination(child1, child2)

            children.extend([child1, child2])

        population = children[:POP_SIZE]

        print(
            "Generation:", generation + 1,
            "| Best Fitness:", round(best_fitness, 5),
            "| Mutation:", round(mutation_rate, 4),
            "| Diversity:", round(diversity, 3)
        )

    # FINAL RESULT

    best_tree = decode(best_chromosome)

    print("\n--------- FINAL RESULT ---------")
    print("Best Expression:", expression_string(best_tree))
    print("Best Fitness:", round(best_fitness, 6))

    # ACTUAL AND PREDICTED VALUES

    predicted_values = [
        evaluate_tree(best_tree, x)
        for x in X_VALUES
    ]

    print("\nActual and Predicted Values:")

    for x, actual, predicted in zip(
        X_VALUES, Y_VALUES, predicted_values
    ):
        print(
            "x:", x,
            "Actual:", actual,
            "Predicted:", round(predicted, 4)
        )

    # ---------------- GRAPHS ----------------

    generations = range(1, GENERATIONS + 1)

    plt.figure(figsize=(12, 8))

    # Graph 1: Fitness
    plt.subplot(2, 2, 1)
    plt.plot(generations, best_history, label="Best Fitness")
    plt.plot(generations, mean_history, label="Mean Fitness")
    plt.title("Fitness vs Generations")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid(True)

    # Graph 2: Mutation Rate
    plt.subplot(2, 2, 2)
    plt.plot(generations, mutation_history)
    plt.title("Dynamic Mutation Rate")
    plt.xlabel("Generation")
    plt.ylabel("Mutation Rate")
    plt.grid(True)

    # Graph 3: Population Diversity
    plt.subplot(2, 2, 3)
    plt.plot(generations, diversity_history)
    plt.title("Population Diversity")
    plt.xlabel("Generation")
    plt.ylabel("Diversity")
    plt.grid(True)

    # Graph 4: Actual vs Predicted
    plt.subplot(2, 2, 4)
    plt.plot(X_VALUES, Y_VALUES, label="Actual")
    plt.plot(X_VALUES, predicted_values, "o--", label="Predicted")
    plt.title("Actual vs Predicted Values")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# RUN DGEP

DGEP()
