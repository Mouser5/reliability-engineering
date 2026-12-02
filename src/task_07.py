import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from .common import output, report, table, save


def probability_single(t, rate):
    return np.exp(-rate * t)


def probability_majority(t, rate):
    p = probability_single(t, rate)
    return 3 * p**2 - 2 * p**3


def probability_hot(t, rate):
    p = probability_single(t, rate)
    return 1 - (1 - p)**2


def probability_warm(t, rate, k):
    p = probability_single(t, rate)
    return p * (1 + (1 - np.exp(-k * rate * t)) / k)


def probability_cold(t, rate):
    return np.exp(-rate * t) * (1 + rate * t)


def run():
    folder = output(7)

    lambda_1 = 4.25e-4
    lambda_2 = 2.55e-4
    lambda_3 = 3.20e-4
    lambda_4 = 1.45e-4
    lambda_5 = 1.05e-4
    rates = np.array([lambda_1, lambda_2, lambda_3, lambda_4, lambda_5])
    t0 = 500
    k = 0.5

    p1, p2, p3, p4, p5 = np.exp(-rates * t0)
    p_upper = p1 * p3 * p4 * p5
    p_original = 1 - (1 - p_upper) * (1 - p2)
    q_original = (1 - p_upper) * (1 - p2)
    mean_original = 1 / lambda_2

    # 1. Горячий резерв: хотя бы один из двух элементов исправен.
    p_hot = 1 - (1 - p2)**2
    mean_hot = 3 / (2 * lambda_2)

    # 2. Облегчённый резерв: после переключения интенсивность равна lambda_2.
    lambda_reserve = k * lambda_2
    p_warm = p2 * (1 + (1 - np.exp(-lambda_reserve * t0)) / k)
    mean_warm = 1 / lambda_2 + 1 / (lambda_2 + lambda_reserve)

    # 3. Холодный резерв: резервный элемент не отказывает в ожидании.
    p_cold = p2 * (1 + lambda_2 * t0)
    mean_cold = 2 / lambda_2

    # 4. Мажоритарная схема: исправны два или три элемента.
    p_majority = 3 * p2**2 * (1 - p2) + p2**3
    mean_majority = 5 / (6 * lambda_2)

    # 5. Подстановка вероятности участка в структурную функцию системы.
    methods = ['Без резерва', '2 из 3', 'Горячий', 'Облегчённый', 'Холодный']
    section_probabilities = np.array([p2, p_majority, p_hot, p_warm, p_cold])
    mean_times = np.array([mean_original, mean_majority, mean_hot, mean_warm, mean_cold])
    q_system = (1 - p_upper) * (1 - section_probabilities)
    p_system = 1 - q_system
    gain = q_original / q_system

    # 6. Независимая проверка средних наработок интегрированием P(t).
    def single_integrand(u):
        return probability_single(u / lambda_2, lambda_2)

    def majority_integrand(u):
        return probability_majority(u / lambda_2, lambda_2)

    def hot_integrand(u):
        return probability_hot(u / lambda_2, lambda_2)

    def warm_integrand(u):
        return probability_warm(u / lambda_2, lambda_2, k)

    def cold_integrand(u):
        return probability_cold(u / lambda_2, lambda_2)

    integrands = [single_integrand, majority_integrand, hot_integrand,
                  warm_integrand, cold_integrand]
    for index, integrand in enumerate(integrands):
        integral, _ = quad(integrand, 0, np.inf)
        assert np.isclose(integral / lambda_2, mean_times[index])

    table(folder, 'elements.csv', element=np.arange(1, 6),
          rate=rates, P=np.exp(-rates * t0))
    table(folder, 'comparison.csv', method=methods,
          P_section=section_probabilities, T_mean=mean_times,
          P_system=p_system, Q_system=q_system, gain=gain)
    report(folder, P_upper=p_upper, P_original=p_original,
           Q_original=q_original, majority_crossing=np.log(2) / lambda_2,
           best_P=p_system[-1], best_gain=gain[-1])
    for i, method in enumerate(methods):
        print(f'{method}: Pуч={section_probabilities[i]:.8f}, '
              f'Tср={mean_times[i]:.5f}, Pc={p_system[i]:.8f}, '
              f'Qc={q_system[i]:.8f}, выигрыш={gain[i]:.5f}')


    t = np.linspace(0, 12000, 600)
    single_curve = probability_single(t, lambda_2)
    majority_curve = probability_majority(t, lambda_2)
    hot_curve = probability_hot(t, lambda_2)
    warm_curve = probability_warm(t, lambda_2, k)
    cold_curve = probability_cold(t, lambda_2)
    plt.figure(figsize=(7, 3.8))
    plt.plot(t, single_curve, label='Без резерва')
    plt.plot(t, majority_curve, label='Мажоритарное')
    plt.plot(t, hot_curve, label='Горячий')
    plt.plot(t, warm_curve, label='Облегчённый')
    plt.plot(t, cold_curve, label='Холодный')
    plt.axvline(t0, ls=':', color='gray')
    plt.legend()
    save(folder, 'section.png', xlabel='Наработка, ч',
         ylabel='Вероятность безотказной работы участка')
    table(folder, 'section_curves.csv', t=t, **{
        'Без резерва': single_curve, '2 из 3': majority_curve,
        'Горячий': hot_curve, 'Облегчённый': warm_curve, 'Холодный': cold_curve,
    })
