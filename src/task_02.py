import numpy as np
import matplotlib.pyplot as plt
from .common import output, report, save, grouped

def run():
    p = output(2)
    n = 1190
    counts = np.array([69, 45, 33, 29, 27, 28, 29, 34, 42, 52])
    edges = np.arange(11) * 1000
    P, f, h = grouped(p, edges, counts, n)
    total_failures = np.sum(counts)
    survivors = n - total_failures
    report(p, failures=total_failures, survivors=survivors, P=P[-1], Q=1 - P[-1],
        hazard_min=h.min(), hazard_max=h.max())
    plt.figure(figsize=(7, 3.15))
    plt.plot(edges / 1000, np.r_[1, P], 'ko-', label='P*(t)')
    plt.plot(edges / 1000, np.r_[0, 1 - P], 's--', color='dimgray', label='Q*(t)')
    plt.xticks(edges / 1000)
    plt.xlim(0, 10)
    plt.legend()
    save(p, 'probabilities.png', xlabel='Наработка t, тыс. ч', ylabel='Вероятность')
    mid = (edges[:-1] + edges[1:]) / 2000
    plt.figure(figsize=(7, 3.15))
    plt.plot(mid, f * 100000.0, 'ko-', label='f*(t)')
    plt.plot(mid, h * 100000.0, 's--', color='dimgray', label='λ*(t)')
    plt.xticks(edges / 1000)
    plt.xlim(0, 10)
    plt.legend()
    save(p, 'density_hazard.png', xlabel='Наработка t, тыс. ч', ylabel='Значение × 10⁵, ч⁻¹')
