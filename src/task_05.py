import numpy as np
import matplotlib.pyplot as plt
from itertools import product
from matplotlib.patches import Rectangle
from .common import output, report, table


def run():
    p = output(5)
    probs = np.array([0.87, 0.80, 0.95, 0.97, 0.93])
    states = np.array(list(product([0, 1], repeat=5)))
    weights = []
    good = []
    for state in states:
        x1, x2, x3, x4, x5 = state
        working = bool(x2 or (x1 and x3 and x4 and x5))
        probability = 1.0
        for i in range(5):
            if state[i] == 1:
                probability *= probs[i]
            else:
                probability *= 1 - probs[i]
        good.append(working)
        weights.append(probability)
    weights = np.array(weights)
    good = np.array(good)
    p_enumeration = np.sum(weights[good])

    p1, p2, p3, p4, p5 = probs
    upper = p1 * p3 * p4 * p5
    folded = 1 - (1 - upper) * (1 - p2)
    assert np.isclose(p_enumeration, folded)
    assert np.isclose(np.sum(weights), 1)
    table(p, 'states.csv', x1=states[:, 0], x2=states[:, 1],
          x3=states[:, 2], x4=states[:, 3], x5=states[:, 4],
          working=good.astype(int), probability=weights)
    report(p, states=len(states), working=good.sum(), failed=(~good).sum(),
           upper=upper, P_enumeration=p_enumeration, P_reduction=folded,
           Q=1 - folded, total_probability=weights.sum())

    fig, ax = plt.subplots(figsize=(8, 2.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis('off')
    ax.plot([0.2, 1, 1, 1.5], [1.5, 1.5, 2.3, 2.3], 'k')
    ax.plot([1, 1, 1.5], [1.5, 0.7, 0.7], 'k')
    ax.plot([8.5, 9, 9, 9.8], [2.3, 2.3, 1.5, 1.5], 'k')
    ax.plot([3, 9, 9], [0.7, 0.7, 1.5], 'k')
    for j, i in enumerate([0, 2, 3, 4]):
        xx = 1.5 + 1.85 * j
        ax.add_patch(Rectangle((xx, 2), 1.45, 0.6, fill=False))
        ax.text(xx + 0.725, 2.3, f'{i + 1}', ha='center', va='center')
        ax.plot([xx + 1.45, xx + 1.85 if j < 3 else 8.5], [2.3, 2.3], 'k')
        ax.text(xx + 0.725, 1.8, f'p{i + 1} = {probs[i]:.2f}'.replace('.', ','), ha='center', va='top')
    ax.add_patch(Rectangle((1.5, 0.4), 1.5, 0.6, fill=False))
    ax.text(2.25, 0.7, '2', ha='center', va='center')
    ax.text(2.25, 0.2, 'p2 = 0,80', ha='center', va='top')
    fig.savefig(p / 'scheme.png', dpi=180, bbox_inches='tight')
    plt.close()
