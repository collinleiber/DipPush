import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from clustpy.data import load_breast_cancer, load_bbcsport, load_optdigits, load_pendigits, load_soybean_large, load_mnist, load_bbcnews, load_usps, load_gtsrb, load_wine, load_symbols, load_har
from sklearn.utils import shuffle
from dip_push import DipPush
from baselines import MLP_SCE, MLP_GCE, MLP_CE, MLP_MAE, MLP_CoTeaching
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import argparse
from sklearn.model_selection import train_test_split


DATASETS = ["Wine", "Soybean", "Breast-cancer", "Symbols", "Optdigits", "BBCSport", "BBCNews", "Pendigits", "USPS", "MNIST", "GTSRB", "HAR"]
CLASSIFIERS = ["DipPush", "DipPush-KMeans", "DipPush-non-balanced", "DipPush-single", "MLP_CE", "MLP_MAE", "MLP_GCE", "MLP_SCE", "MLP_CoTeaching", "MLP_CE-non-balanced", "MLP_MAE-non-balanced", "MLP_GCE-non-balanced", "MLP_SCE-non-balanced", "MLP_CoTeaching-non-balanced", "LogisticRegression", "KNN", "RandomForest", "AdaBoost"]

BATCH_SIZE = 64
ITERATIONS = 1000
LEARNING_RATE = 0.001
TESTSET_RATIO = 0.2

N_DATA_REPETITIONS = 5
N_ALGO_REPETITIONS = 5

def _get_data(data):
    if data == "Optdigits":
        X, L = load_optdigits(return_X_y = True)
    elif data == "Breast-cancer":
        X, L = load_breast_cancer(return_X_y = True)
    elif data == "Wine":
        X, L = load_wine(return_X_y = True)
    elif data == "USPS":
        X, L = load_usps(return_X_y = True)
    elif data == "BBCNews":
        X, L = load_bbcnews(return_X_y = True)
    elif data == "BBCSport":
        X, L = load_bbcsport(return_X_y = True)
    elif data == "MNIST":
        X, L = load_mnist(return_X_y = True)
    elif data == "Pendigits":
        X, L = load_pendigits(return_X_y = True)
    elif data == "Soybean":
        X, L = load_soybean_large(return_X_y = True)
    elif data == "GTSRB":
        X, L = load_gtsrb(return_X_y = True)
    elif data == "HAR":
        X, L = load_har(return_X_y = True)
    elif data == "Symbols":
        X, L = load_symbols(return_X_y = True)
    else:
        raise ValueError("The data is unknown")
    sk = StandardScaler()
    X = sk.fit_transform(X)
    return X, L


def _get_classifier(classif):
    if classif == "DipPush":
        classif_obj = DipPush(balanced_classes=True, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "DipPush-KMeans":
        classif_obj = DipPush(balanced_classes=True, splitter="kmeans", batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "DipPush-non-balanced":
        classif_obj = DipPush(balanced_classes=False, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "DipPush-single":
        classif_obj = DipPush(balanced_classes=True, n_comparisons=1, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_CE-non-balanced":
        classif_obj = MLP_CE(balanced_classes=False, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_MAE-non-balanced":
        classif_obj = MLP_MAE(balanced_classes=False, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_GCE-non-balanced":
        classif_obj = MLP_GCE(balanced_classes=False, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_SCE-non-balanced":
        classif_obj = MLP_SCE(balanced_classes=False, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_CoTeaching-non-balanced":
        classif_obj = MLP_CoTeaching(balanced_classes=False, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_CE":
        classif_obj = MLP_CE(balanced_classes=True, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_MAE":
        classif_obj = MLP_MAE(balanced_classes=True, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_GCE":
        classif_obj = MLP_GCE(balanced_classes=True, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_SCE":
        classif_obj = MLP_SCE(balanced_classes=True, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "MLP_CoTeaching":
        classif_obj = MLP_CoTeaching(balanced_classes=True, batch_size=BATCH_SIZE, iterations=ITERATIONS, learning_rate=LEARNING_RATE)
    elif classif == "LogisticRegression":
        classif_obj = LogisticRegression(max_iter=1000)
    elif classif == "KNN":
        classif_obj = KNeighborsClassifier()
    elif classif == "NaiveBayes":
        classif_obj = GaussianNB()
    elif classif == "RandomForest":
        classif_obj = RandomForestClassifier()
    elif classif == "AdaBoost":
        classif_obj = AdaBoostClassifier()
    else:
        raise ValueError("The classifier is unknown")
    return classif_obj


def _add_symmetric_noise(labels, noise_level, n_classes, random_state):
    L_noisy = labels.copy()
    N_train = L_noisy.shape[0]
    n_flips = int(round(N_train * noise_level))
    if n_flips != 0:
        rand_sel = random_state.choice(N_train, size=n_flips, replace=False)
        rand_offset = random_state.randint(1, n_classes, size=n_flips)
        L_noisy[rand_sel] = (L_noisy[rand_sel] + rand_offset) % n_classes
    return L_noisy


def _add_asymmetric_noise(labels, noise_level, n_classes, random_state):
    L_noisy = labels.copy()
    N_train = L_noisy.shape[0]
    n_flips = int(round(N_train * noise_level))
    if n_flips != 0:
        idx = random_state.choice(N_train, size=n_flips, replace=False)
        L_noisy[idx] = (L_noisy[idx] + 1) % n_classes
    return L_noisy


def _run_experiments(noise_type = "symmetric", datasets = None, out_dir = "results"):
    assert noise_type in ["symmetric", "asymmetric"], "Currently only symmetric and asymmetric noise are supported"
    testset_ratio = TESTSET_RATIO
    n_data_repetitions = N_DATA_REPETITIONS
    n_algo_repetitions = N_ALGO_REPETITIONS
    if datasets is None:
        datasets = DATASETS
    elif isinstance(datasets, str):
        datasets = [datasets]
    for data in datasets:
        X, L = _get_data(data)
        N = X.shape[0]
        n_classes = np.unique(L).shape[0]
        results_list = []
        all_noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] if noise_type == "symmetric" else [0.0, 0.1, 0.2, 0.3, 0.4]
        for noise_level in all_noise_levels:
            for r_data in range(n_data_repetitions):
                random_state = np.random.RandomState(r_data * 10)
                X_train, X_test, L_train, L_test = train_test_split(X, L, test_size=testset_ratio, random_state=random_state)

                if noise_type == "symmetric":
                    L_noisy = _add_symmetric_noise(L_train, noise_level, n_classes, random_state)
                elif noise_type == "asymmetric":
                    L_noisy = _add_asymmetric_noise(L_train, noise_level, n_classes, random_state)

                for j, classif in enumerate(CLASSIFIERS):
                    for r_alg in range(n_algo_repetitions):
                        classifier_obj = _get_classifier(classif)
                        if hasattr(classifier_obj, "random_state"):
                            classifier_obj.random_state = r_alg * 10
                        if classif.endswith("-non-balanced") and hasattr(classifier_obj, "batch_size"):
                            classifier_obj.batch_size = BATCH_SIZE * n_classes
                        elif hasattr(classifier_obj, "batch_size"):
                            classifier_obj.batch_size = BATCH_SIZE
                        classifier_obj = classifier_obj.fit(X_train, L_noisy)
                        L_pred_train = classifier_obj.predict(X_train)
                        L_pred_test = classifier_obj.predict(X_test)
                        acc_train_clean = accuracy_score(L_train, L_pred_train)
                        acc_train_noisy = accuracy_score(L_noisy, L_pred_train)
                        acc_test = accuracy_score(L_test, L_pred_test)
                        f1_train_clean = f1_score(L_train, L_pred_train, average="macro")
                        f1_train_noisy = f1_score(L_noisy, L_pred_train, average="macro")
                        f1_test = f1_score(L_test, L_pred_test, average="macro")

                        print(f"{data} - noise {noise_level} - rep {r_data} - {classif} - rep {r_alg} - ACC (test) {acc_test} - F1 (test) {f1_test}")
                        results_dict = {
                            "noise_type": noise_type,
                            "data": data,
                            "noise_level": noise_level,
                            "rep_data": r_data,
                            "classifier": classif,
                            "rep_alg": r_alg,
                            "acc_test": acc_test,
                            "acc_train_clean": acc_train_clean,
                            "acc_train_noisy": acc_train_noisy,
                            "f1_train_clean": f1_train_clean,
                            "f1_train_noisy": f1_train_noisy,
                            "f1_test": f1_test
                        }
                        results_list.append(results_dict)
            df_data = pd.DataFrame(results_list)
            save_path = Path(f"{out_dir}/{noise_type}_noise_{data}.csv")
            save_path.parent.mkdir(parents=True, exist_ok=True)
            df_data.to_csv(save_path, mode="a", header = not save_path.is_file(), index=False)
            results_list = []


def run_symmetric_noise_experiments(out_dir = "results", datasets = None):
    _run_experiments(noise_type = "symmetric", datasets = datasets, out_dir = out_dir)


def run_asymmetric_noise_experiments(out_dir = "results", datasets = None):
    _run_experiments(noise_type = "asymmetric", datasets = datasets, out_dir = out_dir)


def unsupervised_experiment(X, X_test, L, L_test):
    from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari
    from sklearn.metrics import adjusted_rand_score as ari

    km = KMeans(10).fit(X)
    L_noisy = km.labels_
    for rep in range(1):
        classifier_obj = DipPush().fit(X, L_noisy)
        L_pred_train = classifier_obj.predict(X)
        L_pred_test = classifier_obj.predict(X_test)
        acc_train_clean = accuracy_score(L, L_pred_train)
        acc_train_noisy = accuracy_score(L_noisy, L_pred_train)
        acc_test = accuracy_score(L_test, L_pred_test)
        print("First round")
        print(f"Rep {rep} - ACC - train (clean) {acc_train_clean}, train (noisy) {acc_train_noisy}, test {acc_test}")
        print("NMI train", nmi(L, L_pred_train), "NMI test", nmi(L_test, L_pred_test), "/ ARI train", ari(L, L_pred_train), "ARI test", ari(L_test, L_pred_test))

        classifier_obj = DipPush().fit(X, L_pred_train)
        L_pred_train = classifier_obj.predict(X)
        L_pred_test = classifier_obj.predict(X_test)
        acc_train_clean = accuracy_score(L, L_pred_train)
        acc_train_noisy = accuracy_score(L_noisy, L_pred_train)
        acc_test = accuracy_score(L_test, L_pred_test)
        print("Second round")
        print(f"Rep {rep} - ACC - train (clean) {acc_train_clean}, train (noisy) {acc_train_noisy}, test {acc_test}")
        print("NMI train", nmi(L, L_pred_train), "NMI test", nmi(L_test, L_pred_test), "/ ARI train", ari(L, L_pred_train), "ARI test", ari(L_test, L_pred_test))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", type=str, default="results", help="Directory to save the results")
    parser.add_argument("-d","--datasets", type=int, nargs="+", default=None, help="Dataset ids to run the experiments on")
    parser.add_argument("-t","--type", type=str, default="symmetric", help="Type of experiments to run")
    args = parser.parse_args()

    datasets = args.datasets
    out_dir = args.output
    exp_type = args.type
    if datasets is not None:
        datasets = [DATASETS[i] for i in datasets]

    if "symmetric" == exp_type:
        run_symmetric_noise_experiments(out_dir = out_dir, datasets = datasets)
    elif "asymmetric" == exp_type:
        run_asymmetric_noise_experiments(out_dir = out_dir, datasets = datasets)
    else:
        raise ValueError("Unknown experiment type. Please choose either 'symmetric' or 'asymmetric'")