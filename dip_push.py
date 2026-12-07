import numpy as np
import torch
from clustpy.deep import detect_device, set_torch_seed, get_dataloader
from sklearn.utils import check_random_state
from sklearn.base import BaseEstimator, ClassifierMixin
from clustpy.deep.dipencoder import _Dip_Gradient
from sklearn.utils.validation import check_is_fitted
from sklearn.cluster import KMeans


def get_mlp(input_layer_size, hidden_layer_size, output_layer_size, device):
    mlp = torch.nn.Sequential(torch.nn.Linear(input_layer_size, hidden_layer_size), 
                              torch.nn.LeakyReLU(0.1),
                              torch.nn.Dropout(0.2),
                              torch.nn.Linear(hidden_layer_size, output_layer_size), 
                              torch.nn.BatchNorm1d(output_layer_size, affine=False)
                              ).to(device)
    return mlp


def get_data_batch(dataloaders, dataloaders_iter, device):
    chunks_data = []
    chunks_labels = []
    for i in range(len(dataloaders)):
        try:
            data_and_labels = next(dataloaders_iter[i])
        except StopIteration:
            dataloaders_iter[i] = iter(dataloaders[i])
            data_and_labels = next(dataloaders_iter[i])
        data = data_and_labels[1]
        labels = data_and_labels[2]
        chunks_data.append(data)
        chunks_labels.append(labels)
    data = torch.cat(chunks_data).to(device)
    labels = torch.cat(chunks_labels).to(device=device, dtype=torch.int64)
    return data, labels


class DipPush(BaseEstimator, ClassifierMixin):

    def __init__(self, activity_threshold = None, n_comparisons = 2, activity_loss_weight = 1., mode_loss_weight = 1., 
                 hidden_layer_size=100,learning_rate=0.001, batch_size = 64, iterations = 1000, balanced_classes = True,
                 splitter = "dip-adj", random_state=None):
        self.hidden_layer_size = hidden_layer_size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.iterations = iterations
        self.activity_threshold = activity_threshold
        self.n_comparisons = n_comparisons
        self.activity_loss_weight = activity_loss_weight
        self.mode_loss_weight = mode_loss_weight
        self.balanced_classes = balanced_classes
        self.splitter = splitter
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        random_state = check_random_state(self.random_state)
        set_torch_seed(random_state)

        classes, classes_sizes = np.unique(y, return_counts=True)
        n_classes = len(classes)
        assert n_classes > 1, "The input data must contain more than one class"

        device = detect_device()
        mlp = get_mlp(X.shape[1], self.hidden_layer_size, n_classes, device)
        optimizer = torch.optim.Adam(list(mlp.parameters()), lr=self.learning_rate)

        proj_axis = torch.ones(1, requires_grad=False).to(device)

        if self.balanced_classes:
            batch_size = int(min(self.batch_size, classes_sizes.min() - 1))
            dataloaders = [get_dataloader(X[y==c], additional_inputs=y[y==c], batch_size=batch_size, shuffle=True, drop_last=True) for i, c in enumerate(classes)]
        else:
            batch_size = int(min(self.batch_size, X.shape[0] - 1))
            dataloaders = [get_dataloader(X, additional_inputs=y, batch_size=batch_size, shuffle=True, drop_last=True)]
        dataloaders_iter = [iter(dl) for dl in dataloaders]

        n_other_classes = min(self.n_comparisons, n_classes - 1)

        if self.activity_threshold is None:
            activity_threshold = np.sqrt(n_classes - 1)
        else:
            activity_threshold = self.activity_threshold

        last_dips = torch.eye(n_classes).to(device)

        for iteration in range(self.iterations):
            all_data_orig, labels = get_data_batch(dataloaders, dataloaders_iter, device)
            all_data = mlp(all_data_orig)

            if self.balanced_classes:
                assert all_data.shape[0] == n_classes * batch_size, "split would misalign classes"
                data = list(torch.split(all_data, batch_size))
            else:
                data = [all_data[labels == c] for c in classes]

            mode_distances = torch.zeros((n_classes, n_other_classes)).to(device)

            first_comparison_factor = iteration % (n_classes - 1) + 1
            argsorted_last_dips = torch.argsort(last_dips, dim=1)

            for i in range(n_classes):
                if len(data[i]) < 10:
                    continue
                X_class = data[i][:, i].reshape((-1, 1))

                first_comparison = (i + first_comparison_factor) % n_classes
                all_comparisons = [first_comparison]
                comparison_i = 0

                while len(all_comparisons) != n_other_classes:
                    potential_comparison = int(argsorted_last_dips[i][comparison_i])
                    if potential_comparison != first_comparison:
                        all_comparisons.append(potential_comparison)
                    comparison_i += 1

                for j_idx, j in enumerate(all_comparisons):
                    assert i != j
                    if len(data[j]) < 10:
                        continue
                    X_other_class = data[j][:, i].reshape((-1,1))

                    both_data = torch.cat((X_other_class, X_class))
                    if self.splitter == "dip-mid" or self.splitter == "dip-adj":
                        inter_dip, inter_modal_interval, inter_modal_triangle = _Dip_Gradient.apply(both_data, proj_axis)
                        last_dips[i, j] = inter_dip.detach()

                        if both_data[inter_modal_triangle[1]] >= both_data[inter_modal_interval[1]]:
                            # interval is left
                            right_mode = (both_data[inter_modal_triangle[1]], both_data[inter_modal_triangle[2]])
                            left_mode = (both_data[inter_modal_interval[0]], both_data[inter_modal_interval[1]])
                        else:
                            # interval is right
                            right_mode = (both_data[inter_modal_interval[0]], both_data[inter_modal_interval[1]])
                            left_mode = (both_data[inter_modal_triangle[0]], both_data[inter_modal_triangle[1]])
                        #assert left_mode[0] <= left_mode[1] <= right_mode[0] <= right_mode[1], f"left {left_mode}, right {right_mode}, interval {inter_modal_interval}, triangle {inter_modal_triangle}"
                        if not (left_mode[0] <= left_mode[1] <= right_mode[0] <= right_mode[1]):
                            print(f"WARNING: Modes are not ordered correctly for dataset of size {both_data.shape[0]} ({X_class.shape[0]} + {X_other_class.shape[0]}). left {left_mode}, right {right_mode}; interval ids {inter_modal_interval}, coordinates {[both_data[i] for i in inter_modal_interval]}; triangle ids {inter_modal_triangle}, coordinates {[both_data[i] for i in inter_modal_triangle]}")
                        if self.splitter == "dip-mid":
                            center = (left_mode[1] + right_mode[0]) / 2
                        else:
                            center = left_mode[1] + (right_mode[0] - left_mode[1]) * (left_mode[1] - left_mode[0]) / ((left_mode[1] - left_mode[0]) + (right_mode[1] - right_mode[0]))
                    elif self.splitter == "kmeans":
                        km = KMeans(2, random_state=random_state).fit(both_data.detach().cpu().numpy())
                        center = (km.cluster_centers_[0,0] + km.cluster_centers_[1,0]) / 2
                    else:
                        raise ValueError("splitter has to be 'dip' or 'kmeans'.")

                    other_in_left =  X_other_class < center
                    other_in_right =  X_other_class >= center
                    class_in_left = X_class < center
                    class_in_right = X_class >= center
                    if class_in_right.sum() / other_in_right.sum() > class_in_left.sum() / other_in_left.sum():
                        correct_mode_points = X_class[class_in_right]
                    else:
                        correct_mode_points = X_class[class_in_left]
                    if correct_mode_points.shape[0] > 0:
                        mode_distances[i, j_idx] = torch.clamp(activity_threshold - correct_mode_points, min=0).mean()
            
            w = torch.softmax(all_data, dim=1)
            soft_max = (w * all_data).sum(1)
            activity = torch.clamp(activity_threshold - soft_max, min=0)

            loss = self.mode_loss_weight * mode_distances.mean() + self.activity_loss_weight * activity.mean()

            # Optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self.split_positions_ = activity_threshold
        self.mlp_ = mlp
        self.classes_ = classes

        self.mlp_.eval()

        return self

    def transform(self, X: np.ndarray):
        check_is_fitted(self, "classes_")
        device = detect_device()
        X_torch = torch.from_numpy(X).float().to(device)
        with torch.no_grad():
            X_trans = self.mlp_(X_torch).detach().cpu().numpy()
        return X_trans

    def predict(self, X: np.ndarray):
        X_trans = self.transform(X)
        best_matches = np.argmax(X_trans, 1)
        labels = self.classes_[best_matches]
        return labels


if __name__ == "__main__":
    from sklearn.svm import LinearSVC
    from sklearn.linear_model import SGDClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from clustpy.data import load_reuters21578, load_symbols, load_newsgroups, load_fmnist, load_breast_cancer, load_bbcsport, load_optdigits, load_banknotes, load_diatom_size_reduction, load_pendigits, load_letterrecognition, load_soybean_large, load_ecoli, load_mnist, load_bbcnews, load_usps, load_gtsrb, load_wine, load_har
    from sklearn.utils import shuffle
    from clustpy.utils import plot_2d_data
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari
    from baselines import MLP_SCE, MLP_GCE, MLP_CE, MLP_MAE, MLP_CoTeaching
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt

    random_state = np.random.RandomState(1)
    n_classes = 7
    c_size = 500
    n_uniform_samples = 1000
    cov = np.array([[0.5,0],[0,0.5]])
    X1 = random_state.multivariate_normal([0,0], cov, size=c_size)
    X2 = random_state.multivariate_normal([10,0], cov, size=c_size)
    X3 = random_state.multivariate_normal([0,5], cov, size=c_size)
    X4 = random_state.multivariate_normal([10,5], cov, size=c_size)
    X5 = random_state.multivariate_normal([15,2.5], cov, size=c_size)
    X6 = random_state.random((c_size, 2)) * 2 - np.array([5,-1])
    X7 = random_state.random((c_size, 2)) * 2 - np.array([9,-1])
    X = np.r_[X1, X2, X3, X4, X5, X6, X7]
    noise = random_state.multivariate_normal(np.zeros(5), np.eye(5), size=X.shape[0])
    #X = np.c_[X, noise]
    L = np.repeat(np.arange(n_classes), c_size)
    assert X.shape[0] == L.shape[0]

    X, L = load_usps(return_X_y=True)

    sk = StandardScaler()
    X = sk.fit_transform(X)

    #for i in range(X.shape[1]):
    #    plot_histogram(X[:, i], L, density=False)

    testset_size = int(0.2 * X.shape[0])

    X, L = shuffle(X, L, random_state=random_state)

    X_test = X[:testset_size]
    L_test = L[:testset_size]
    X = X[testset_size:]
    L = L[testset_size:]

    #X_uniform = random_state.rand(n_uniform_samples, X.shape[1]) * (X.max(0)-X.min(0)) + X.min(0)
    #X = np.r_[X, X_uniform]
    #L = np.r_[L, random_state.randint(0, n_classes, n_uniform_samples)]

    #X, L = load_optdigits(subset="train", return_X_y=True)
    #X_test, L_test = load_optdigits(subset="test", return_X_y=True)

    #X_max = max(np.max(X), np.max(X_test))
    #X = X/X_max
    #X_test = X_test / X_max

    print(X.shape)

    #plot_2d_data(X[:, :2], L)

    n_classes = np.unique(L).shape[0]

    N = X.shape[0]

    n_repetitions = 5

    classifiers = [DipPush(random_state=42, balanced_classes=True, batch_size=64),
                   DipPush(random_state=42, balanced_classes=False, batch_size=64*n_classes),
                   #DipPush(random_state=42, balanced_classes=True, splitter="dip-mid"),
                   #DipPush(random_state=42, balanced_classes=True, splitter="kmeans"), 
                   #MLPBaseline("ce", random_state=42),
                   MLP_CE(random_state=42, balanced_classes=True),
                   #MLPBaseline("mae", random_state=42),
                   MLP_MAE(random_state=42),
                   #MLPBaseline("gce", random_state=42),
                   MLP_GCE(random_state=42),
                   #MLPBaseline("sce", random_state=42),
                   MLP_SCE(random_state=42),
                   #MLPBaseline("coteaching", random_state=42),
                   MLP_CoTeaching(random_state=42, balanced_classes=True),
                   #MLPClassifier(random_state=42),
                   #GaussianNB(),
                   LogisticRegression(max_iter=1000, random_state=42),
                   #DecisionTreeClassifier(random_state=42),
                   RandomForestClassifier(random_state=42),
                   KNeighborsClassifier(),
                   #AdaBoostClassifier(random_state=42),
                   #LinearSVC(multi_class="ovr"),
                   #SGDClassifier()
                   ]

    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    results_test = np.zeros((len(classifiers), len(noise_levels)))
    results_train_clean = np.zeros((len(classifiers), len(noise_levels)))
    results_train_noisy = np.zeros((len(classifiers), len(noise_levels)))

    for i, nl in enumerate(noise_levels):
        print("Noise level:", nl)
        porp_non_noise = 1 - nl

        rand_val = random_state.rand(X.shape[0])
        rand_sel = rand_val > np.sort(rand_val)[min(int(porp_non_noise * N), N - 1)]
        L_noisy = L.copy()
        L_noisy[rand_sel] = (L_noisy[rand_sel] + random_state.randint(1, n_classes , size=rand_sel.sum())) % n_classes

        print(confusion_matrix(L, L_noisy))
        print(np.unique(L_noisy, return_counts=True))

        for j, classif in enumerate(classifiers):
            for rep in range(n_repetitions):
                if hasattr(classif, "random_state"):
                    classif.random_state = 42 + rep * 10
                classifier_obj = classif.fit(X, L_noisy)
                L_pred_train = classifier_obj.predict(X)
                L_pred_test = classifier_obj.predict(X_test)
                acc_train_clean = accuracy_score(L, L_pred_train)
                acc_train_noisy = accuracy_score(L_noisy, L_pred_train)
                acc_test = accuracy_score(L_test, L_pred_test)
                results_train_clean[j, i] += acc_train_clean
                results_train_noisy[j, i] += acc_train_noisy
                results_test[j, i] += acc_test
                print(f"{str(classifier_obj.__class__).split(".")[-1].split("'")[0]} - Rep {rep} - ACC - train (clean) {acc_train_clean}, train (noisy) {acc_train_noisy}, test {acc_test}")
                if False and isinstance(classif, DipClassifier):
                    print(confusion_matrix(L_test, L_pred_test))
            results_train_clean[j, i] /= n_repetitions
            results_train_noisy[j, i] /= n_repetitions
            results_test[j, i] /= n_repetitions

    if True:
        #np.savetxt(f"dipclassifier_9_results_train_clean_{X.shape[0]}_{X.shape[1]}.csv", results_train_clean, delimiter=",")
        #np.savetxt(f"dipclassifier_9_results_train_noisy_{X.shape[0]}_{X.shape[1]}.csv", results_train_noisy, delimiter=",")
        #np.savetxt(f"dipclassifier_9_results_test_{X.shape[0]}_{X.shape[1]}.csv", results_test, delimiter=",")

        fig, axes = plt.subplots(1, 3)
        a = ["red", "blue", "green", "yellow", "orange", "gray", "cyan", "purple", "pink", "gold"]
        for plot_id in range(3):
            if plot_id == 0:
                relevant_array = results_train_noisy
                axes[plot_id].set_title("train noisy")
            elif plot_id == 1:
                relevant_array = results_train_clean
                axes[plot_id].set_title("train clean")
            else:
                relevant_array = results_test
                axes[plot_id].set_title("test")
            for i in range(len(classifiers)):
                axes[plot_id].plot(noise_levels, relevant_array[i,:], c=a[i % len(a)], label=str(classifiers[i].__class__).split(".")[-1].split("'")[0])
            axes[0].legend(loc="upper right")
        plt.show()
