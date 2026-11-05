"""Optional ROUGE integration for dialogue-summary experiments."""


def rouge_l(reference: str, prediction: str) -> float:
    a, b = reference.split(), prediction.split()
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, left in enumerate(a, 1):
        for j, right in enumerate(b, 1):
            table[i][j] = table[i - 1][j - 1] + 1 if left == right else max(table[i - 1][j], table[i][j - 1])
    lcs = table[-1][-1]
    return 2 * lcs / (len(a) + len(b)) if a or b else 1.0
