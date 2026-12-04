from clustpy.utils import plot_dip, dip_test_extended
import numpy as np
import matplotlib.pyplot as plt

def dip_plots():
    rng = np.random.RandomState(42)
    for side in ["left", "right"]:
        X1 = rng.normal(0, 1, size = 100)
        X2 = rng.normal(5, 1, size = 300 if side == "right" else 400)
        X3 = rng.normal(10, 1, size = 100)
        X4 = rng.normal(15, 1, size = 400 if side == "right" else 300)
        X5 = rng.normal(20, 1, size = 100)
        X = np.r_[X1, X2, X3, X4, X5]

        X = np.sort(X)

        dip_value, modal_interval, modal_triangle = dip_test_extended(X)

        plot_dip(X, True, modal_interval=modal_interval, modal_triangle=modal_triangle, show_plot=False, show_legend=False)
        plt.setp(plt.gcf().get_axes(), xticks=[], yticks=[])
        plt.savefig(f"dip_interval_{side}.pdf", bbox_inches='tight')
        plt.show()
