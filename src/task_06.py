import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from .common import output, report, table, save, sample, grouped


def ks_parts(x, theoretical_cdf):
    n = len(x)
    empirical_right = np.arange(1, n + 1) / n
    empirical_left = np.arange(n) / n
    d_plus = np.max(empirical_right - theoretical_cdf)
    d_minus = np.max(theoretical_cdf - empirical_left)
    return d_plus, d_minus


def run():
    p = output(6)
    x = np.sort(sample('task_06.txt'))
    n = len(x)
    assert n == 100

    edges = np.arange(1500, 5501, 500)
    counts, _ = np.histogram(x, edges)
    P, density, hazard = grouped(p, edges, counts, n)

    mu = np.sum(x) / n
    variance = np.sum((x - mu)**2) / n
    sigma = np.sqrt(variance)

    normal_parameters = (mu, sigma)
    exponential_parameters = stats.expon.fit(x, floc=0)
    weibull_parameters = stats.weibull_min.fit(x, floc=0)
    rayleigh_parameters = stats.rayleigh.fit(x, floc=0)
    gamma_parameters = stats.gamma.fit(x, floc=0)
    models = [
        ('normal', stats.norm, normal_parameters),
        ('exponential', stats.expon, exponential_parameters),
        ('weibull', stats.weibull_min, weibull_parameters),
        ('rayleigh', stats.rayleigh, rayleigh_parameters),
        ('gamma', stats.gamma, gamma_parameters),
    ]
    names = []
    parameters = []
    distances = []
    for name, distribution, args in models:
        theoretical_cdf = distribution.cdf(x, *args)
        d_plus, d_minus = ks_parts(x, theoretical_cdf)
        names.append(name)
        parameters.append(str(args))
        distances.append(max(d_plus, d_minus))
    table(p, 'models.csv', model=names, parameters=parameters, D=distances)

    positions = (np.arange(1, n + 1) - 0.5) / n
    z = stats.norm.ppf(positions)

    z_centered = z - np.mean(z)
    x_centered = x - mu
    slope = np.sum(z_centered * x_centered) / np.sum(z_centered**2)
    intercept = mu - slope * np.mean(z)
    fitted_times = intercept + slope * z
    residual_sum = np.sum((x - fitted_times)**2)
    r_squared = 1 - residual_sum / np.sum(x_centered**2)

    F = stats.norm.cdf(x, mu, sigma)
    dp, dm = ks_parts(x, F)
    D = max(dp, dm)

    rng = np.random.default_rng(49)
    simulation_count = 10000
    alpha = 0.05
    sims = np.sort(rng.normal(size=(simulation_count, n)), axis=1)
    simulated_means = np.mean(sims, axis=1, keepdims=True)
    simulated_std = np.std(sims, axis=1, keepdims=True)
    standardized = (sims - simulated_means) / simulated_std
    f = stats.norm.cdf(standardized)
    right = np.arange(1, n + 1) / n
    left = np.arange(n) / n
    simulated_d_plus = np.max(right - f, axis=1)
    simulated_d_minus = np.max(f - left, axis=1)
    ds = np.maximum(simulated_d_plus, simulated_d_minus)
    critical = np.quantile(ds, 1 - alpha)
    pv = (1 + np.sum(ds >= D)) / (simulation_count + 1)
    report(p, n=n, sum=x.sum(), minimum=x.min(), maximum=x.max(),
           mu=mu, sigma=sigma, skew=stats.skew(x), mu_graph=intercept,
           sigma_graph=slope, R2=r_squared, D_plus=dp, D_minus=dm, D=D,
           critical=critical, p_value=pv,
           negative_probability=stats.norm.cdf(0, mu, sigma),
           area=counts.sum() / n)

    t = np.linspace(1500, 5500, 500)
    mid = (edges[:-1] + edges[1:]) / 2
    pdf = stats.norm.pdf(t, mu, sigma)
    sf = stats.norm.sf(t, mu, sigma)
    table(p, 'probability_paper.csv', i=np.arange(1, n + 1), t=x,
        F=(np.arange(1, n + 1) - 0.5) / n, z=z, fitted_t=intercept + slope * z)
    F = stats.norm.cdf(x, mu, sigma)
    table(p, 'ks_details.csv', i=np.arange(1, n + 1), t=x, F=F,
        empirical_right=np.arange(1, n + 1) / n, empirical_left=np.arange(n) / n,
        D_plus=np.arange(1, n + 1) / n - F, D_minus=F - np.arange(n) / n)
    table(p, 'bootstrap.csv', D=ds)
    table(p, 'normal_curves.csv', t=t, f=pdf, P=sf, hazard=pdf / sf, F=1 - sf)
    plt.figure(figsize=(7, 2.4))
    plt.bar(edges[:-1], density, width=np.diff(edges), align='edge', alpha=0.5,
        edgecolor='gray', label='Статистическая оценка')
    plt.plot(t, pdf, label='Нормальная модель')
    plt.legend()
    save(p, 'density.png', ylabel='f(t), 1/ч')
    plt.figure(figsize=(7, 2.4))
    plt.step(edges, np.r_[1, P], where='post', label='Группированная оценка')
    plt.plot(t, sf, label='Нормальная модель')
    plt.legend()
    save(p, 'survival.png', ylabel='P(t)')
    plt.figure(figsize=(7, 2.4))
    plt.plot(mid, hazard, 'o-', label='Статистическая оценка')
    plt.plot(t, pdf / sf, label='Нормальная модель')
    plt.legend()
    save(p, 'hazard.png', ylabel='λ(t), 1/ч')
    plt.figure(figsize=(7, 3.8))
    plt.scatter(x, z, s=12, label='Наблюдения')
    line = np.array([1500, 5500])
    plt.plot(line, (line - intercept) / slope, label='Прямая МНК')
    levels = np.array([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    plt.yticks(stats.norm.ppf(levels), [f'{v:.0%}' for v in levels])
    plt.legend()
    save(p, 'probability_paper.png', xlabel='Наработка t, ч', ylabel='F(t), вероятностная шкала')
    plt.figure(figsize=(7, 3))
    plt.step(np.r_[1500, x, 5500], np.r_[0, np.arange(1, n + 1) / n, 1], where='post',
        label='Эмпирическая F*(t)')
    plt.plot(t, 1 - sf, label='Нормальная модель')
    plt.legend()
    save(p, 'cdf.png', ylabel='F(t)')
