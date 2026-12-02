"""Задание 1. Выборочные характеристики и зависимые отказы."""

import numpy as np
import matplotlib.pyplot as plt
from .common import output, report, table, save


def run():
    folder = output(1)
    x = np.array([1.2, 2.5, 3.1, 3.8, 4.4, 5.0, 5.3, 6.1, 6.6, 7.0,
                  7.4, 8.2, 8.9, 9.5, 10.3, 11.6, 12.8, 14.0, 16.5, 19.8])
    n = len(x)
    total_time = np.sum(x)
    mean_time = total_time / n
    squared_deviations = (x - mean_time)**2
    sum_squared_deviations = np.sum(squared_deviations)
    variance = sum_squared_deviations / n
    std = np.sqrt(variance)
    cv = std / mean_time
    median = (x[n // 2 - 1] + x[n // 2]) / 2

    count4 = np.sum(x <= 4)
    count8 = np.sum(x <= 8)
    count12 = np.sum(x <= 12)
    count_above10 = np.sum(x > 10)
    q4 = count4 / n
    q8 = count8 / n
    q12 = count12 / n
    p10 = count_above10 / n

    dt = 4
    edges = np.arange(0, 21, dt)
    counts, _ = np.histogram(x, bins=edges)
    density = counts / (n * dt)
    area = np.sum(density * dt)
    assert np.isclose(area, 1)
    table(folder, 'histogram.csv', left=edges[:-1], right=edges[1:],
          count=counts, density=density)

    days = 400
    days_a = 20
    days_b = 16
    days_ab = 10
    p_a = days_a / days
    p_b = days_b / days
    p_ab = days_ab / days
    p_b_given_a = p_ab / p_a
    independent_product = p_a * p_b
    ratio = p_ab / independent_product
    report(folder, n=n, sum=total_time,
           sum_squared_deviations=sum_squared_deviations, mean=mean_time,
           variance=variance, std=std, cv=cv, count4=count4, count8=count8,
           count12=count12, count_above10=count_above10, Q4=q4, Q8=q8,
           Q12=q12, P10=p10, median=median, area=area, PA=p_a, PB=p_b,
           PAB=p_ab, PB_given_A=p_b_given_a,
           independent_product=independent_product, ratio=ratio)

    plt.figure(figsize=(7, 3.2))
    plt.bar(edges[:-1], density, width=dt, align='edge',
            edgecolor='black', color='#b0c4d6')
    plt.xticks(edges)
    plt.xlim(0, 20)
    plt.ylim(0, 0.1)
    save(folder, 'histogram.png', xlabel='Наработка t, тыс. ч',
         ylabel='f*(t), 1/тыс. ч')
