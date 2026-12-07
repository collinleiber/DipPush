import numpy as np
import torch
from clustpy.deep import detect_device, set_torch_seed, get_dataloader
from sklearn.utils import check_random_state
from sklearn.base import BaseEstimator, ClassifierMixin
from clustpy.deep.dipencoder import _Dip_Gradient
from sklearn.utils.validation import check_is_fitted
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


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

        classes, y, class_sizes = np.unique(y, return_inverse=True, return_counts=True)
        n_classes = len(classes)
        assert n_classes > 1, "The input data must contain more than one class"
        assert self.balanced_classes or self.batch_size >= 10 * n_classes, "The batch size must be at least 10 times the number of classes for unbalanced training."
        assert class_sizes.min() >= 5, "The input data must contain at least 5 samples per class."

        device = detect_device()
        mlp = get_mlp(X.shape[1], self.hidden_layer_size, n_classes, device)
        optimizer = torch.optim.Adam(list(mlp.parameters()), lr=self.learning_rate)

        proj_axis = torch.ones(1, requires_grad=False).to(device)

        if self.balanced_classes:
            batch_size = int(min(self.batch_size, class_sizes.min() - 1))
            dataloaders = [get_dataloader(X[y==c], additional_inputs=y[y==c], batch_size=batch_size, shuffle=True, drop_last=True) for c in range(n_classes)]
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
        last_dips.fill_diagonal_(float("inf"))

        for iteration in range(self.iterations):
            all_data_orig, labels = get_data_batch(dataloaders, dataloaders_iter, device)
            all_data = mlp(all_data_orig)

            order = torch.argsort(labels)
            counts = torch.bincount(labels, minlength=n_classes)
            data = torch.split(all_data[order], counts.tolist())

            mode_distances = torch.zeros((n_classes, n_other_classes)).to(device)

            first_comparison_factor = iteration % (n_classes - 1) + 1
            argsorted_last_dips = torch.argsort(last_dips, dim=1)

            for i in range(n_classes):
                if len(data[i]) < 5:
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
                    if len(data[j]) < 5:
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
                            continue
                        if self.splitter == "dip-mid":
                            center = (left_mode[1] + right_mode[0]) / 2
                        else:
                            center = left_mode[1] + (right_mode[0] - left_mode[1]) * (left_mode[1] - left_mode[0]) / ((left_mode[1] - left_mode[0]) + (right_mode[1] - right_mode[0]))
                    elif self.splitter == "kmeans":
                        km = KMeans(2, random_state=random_state).fit(both_data.detach().cpu().numpy())
                        last_dips[i, j] = torch.tensor(abs(km.cluster_centers_[0,0] - km.cluster_centers_[1,0]))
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

        self.activity_threshold_ = activity_threshold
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

    def plot_result(self, X: np.ndarray, L: np.ndarray, L_noisy: np.ndarray = None, save_path: str = None):
        X_trans = self.transform(X)
        fig, axes = plt.subplots(len(self.classes_), 1)
        a = ["red", "blue", "green", "yellow", "orange", "gray", "cyan", "purple", "pink", "gold"]
        if L_noisy is None:
            L_compare = self.predict(X)
        else:
            L_compare = L_noisy
        for dim in range(len(self.classes_)):
            X_1d = X_trans[:, dim]
            for i in range(len(self.classes_)):
                axes[dim].scatter(X_1d[L_compare==i], np.zeros(X_1d[L_compare==i].shape[0]) + 0.1 * L[L_compare==i], c=a[i % len(a)], s=5)
            axes[dim].plot([self.activity_threshold_, self.activity_threshold_], [0, 0.1 * len(self.classes_)], c="black")
            axes[dim].set_yticks([])
            axes[dim].set_xticks([])
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        plt.show()
