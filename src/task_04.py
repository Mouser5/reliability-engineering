import numpy as np
import matplotlib.pyplot as plt
from .common import output, report, table, save, sample
from scipy.special import gamma
from scipy.optimize import brentq
from scipy.stats import weibull_min


def run():
    p = output(4)
    names = ['Микросхемы', 'Стабилизаторы', 'Керамические конденсаторы',
             'Резисторы', 'Электролитические конденсаторы',
             'Кварцевые резонаторы', 'Реле']
    counts = np.array([11, 1, 128, 110, 8, 3, 5])
    rates = np.array([78, 41, 2.5, 0.9, 8.5, 22, 100])
    contributions = counts * rates
    fit = np.sum(contributions)
    lambda_c = fit * 1e-9
    percentages = contributions / fit * 100
    mean_module = 1 / lambda_c
    hours_per_year = 8760
    mean_years = mean_module / hours_per_year
    p_year = np.exp(-lambda_c * hours_per_year)
    t90 = -np.log(0.9) / lambda_c
    t90_years = t90 / hours_per_year
    table(p, 'module.csv', element=names, count=counts, FIT=rates,
          total_FIT=contributions, percent=percentages)

    x = sample('task_04_part2.txt')
    n = len(x)
    assert n == 25
    b = 2.06
    theta = 910
    g1 = gamma(1 + 1 / b)
    g2 = gamma(1 + 2 / b)
    mean = theta * g1
    variance = theta**2 * (g2 - g1**2)
    std = np.sqrt(variance)
    cv = std / mean

    log_times = np.log(x)
    mean_log = np.sum(log_times) / n

    def score(beta):
        powers = x**beta
        numerator = np.sum(powers * log_times)
        denominator = np.sum(powers)
        return numerator / denominator - mean_log - 1 / beta

    bh = brentq(score, 0.1, 10)
    th = (np.sum(x**bh) / n)**(1 / bh)
    beta_error = (bh - b) / b * 100
    theta_error = (th - theta) / theta * 100
    sample_mean = np.sum(x) / n
    fitted_mean = th * gamma(1 + 1 / bh)
    check_beta, _, check_theta = weibull_min.fit(x, floc=0)
    assert np.allclose([bh, th], [check_beta, check_theta], rtol=1e-5)
    report(p, FIT=fit, lambda_c=lambda_c, module_mean=mean_module,
           module_mean_years=mean_years, P_year=p_year, t90=t90,
           t90_years=t90_years, gamma1=g1, gamma2=g2,
           score_at_root=score(bh), mean=mean, variance=variance, std=std,
           cv=cv, beta_hat=bh, theta_hat=th, beta_error_percent=beta_error,
           theta_error_percent=theta_error, sample_mean=sample_mean,
           fitted_mean=fitted_mean)

    plt.figure(figsize=(7, 4))
    t = np.linspace(0, x.max() * 1.03, 500)
    plt.step(np.r_[0, x], np.arange(len(x) + 1) / len(x), where='post', label='Эмпирическая функция')
    plt.plot(t, 1 - np.exp(-(t / theta)**b), label='Заданные параметры')
    plt.plot(t, 1 - np.exp(-(t / th)**bh), '--', label='Оценки ММП')
    plt.legend()
    save(p, 'weibull_cdf.png', xlabel='Наработка t, ч', ylabel='F(t)')
