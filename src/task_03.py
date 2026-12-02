import numpy as np
from .common import output, report


def run():
    folder = output(3)
    b = 9e-9
    t = 3000
    gamma = 0.9

    cumulative_hazard = b * t**2 / 2
    p_3000 = np.exp(-cumulative_hazard)

    mean_time = np.sqrt(np.pi / (2 * b))
    p_mean = np.exp(-b * mean_time**2 / 2)

    t90 = np.sqrt(-2 * np.log(gamma) / b)
    report(folder, P3000=p_3000, mean=mean_time, Pmean=p_mean, t90=t90)
