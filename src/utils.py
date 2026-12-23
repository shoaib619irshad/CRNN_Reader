import torch


def greedy_decode(logits, idx_to_char, blank=0):
    """
    logits: [B, T, C]
    returns a list of decoded strings.
    """
    indices = logits.argmax(dim=2)
    results = []

    for row in indices:
        previous = blank
        chars = []

        for idx in row.tolist():
            if idx != blank and idx != previous:
                chars.append(idx_to_char.get(idx, ""))

            previous = idx

        results.append("".join(chars))

    return results


def exact_accuracy(predictions, targets):
    if not targets:
        return 0.0
    return sum(p == t for p, t in zip(predictions, targets)) / len(targets)
