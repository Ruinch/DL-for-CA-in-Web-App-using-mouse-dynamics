"""A weighted linear decision boundary on the shared scaled flow statistics."""

from sklearn.linear_model import LogisticRegression


def candidates(config):
    return [{"C": value} for value in config["logistic_c"]]


def build(parameters, seed, config):
    return LogisticRegression(C=parameters["C"], class_weight="balanced",
                              solver="lbfgs", max_iter=2000, random_state=seed)
