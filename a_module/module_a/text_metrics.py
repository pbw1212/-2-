"""Shared character-error and key-phrase normalization for A evaluations."""


def normalize(text: str) -> str:
    return "".join(char.lower() for char in text if char.isalnum())


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for index, a in enumerate(left, 1):
        current = [index]
        for column, b in enumerate(right, 1):
            substitution = previous[column - 1] + (a != b)
            current.append(min(previous[column] + 1, current[-1] + 1, substitution))
        previous = current
    return previous[-1]
