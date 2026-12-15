"""A histogram gradient-boosted tree ensemble on the same matrices."""

from itertools import product

from sklearn.ensemble import HistGradientBoostingClassifier


def candidates(config):
    return [{"max_leaf_nodes": leaves, "min_samples_leaf": minimum}
            for leaves, minimum in product(config["tree_leaf_nodes"], config["tree_min_samples_leaf"])]


def build(parameters, seed, config):
    return HistGradientBoostingClassifier(**parameters, max_iter=config["tree_iterations"],
        learning_rate=0.1, l2_regularization=1.0, class_weight="balanced",
        early_stopping=False, random_state=seed)
