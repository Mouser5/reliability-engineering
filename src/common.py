from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]

def output(task):
    p = ROOT / 'results' / f'task_{task:02d}'
    p.mkdir(parents=True, exist_ok=True)
    return p

def report(p, **values):
    text = '\n'.join((f'{k}: {v:.10g}' if isinstance(v, (float, np.floating)) else f'{k}: {v}' for k, v in values.items()))
    (p / 'results.txt').write_text(text + '\n', encoding='utf-8')
    print(text)

def table(p, name, **cols):
    pd.DataFrame(cols).to_csv(p / name, index=False, encoding='utf-8-sig', float_format='%.12g')

def save(p, name, xlabel='t, ч', ylabel=''):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(p / name, dpi=180)
    plt.close()

def sample(name):
    import re
    text = (ROOT / 'data' / name).read_text(encoding='utf-8-sig')
    section = text.split('Требуется:')[0].split('вариационный ряд')[-1]
    return np.array([float(v.replace(',', '.')) for v in re.findall('\\d+,\\d+', section)])

def grouped(p, edges, counts, n):
    # Число исправных элементов в конце и начале каждого интервала.
    end = n - np.cumsum(counts)
    start = end + counts
    dt = np.diff(edges)
    mid = (edges[:-1] + edges[1:]) / 2
    # Плотность: число отказов / (начальное число элементов * ширина).
    f = counts / (n * dt)
    # Вероятность безотказной работы и вероятность отказа.
    P = end / n
    Q = 1 - P
    # Интенсивность: число отказов / (среднее число исправных * ширина).
    mean_survivors = (start + end) / 2
    hazard = counts / (dt * mean_survivors)
    table(p, 'intervals.csv', left=edges[:-1], right=edges[1:], failures=counts, start=start,
        end=end, P=P, Q=Q, f=f, hazard=hazard)
    table(p, 'interval_details.csv', left=edges[:-1], right=edges[1:], mid=mid, dt=dt,
        failures=counts, start=start, end=end, N_mean=mean_survivors, P=P, Q=Q, f=f,
        hazard=hazard, f_times_1e5=f * 100000.0, hazard_times_1e5=hazard * 100000.0,
        area=f * dt)
    return (P, f, hazard)
