import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from clustpy.deep import detect_device, set_torch_seed, get_dataloader
from sklearn.utils import check_random_state
from dip_push import get_mlp, get_data_batch
from sklearn.utils.validation import check_is_fitted


class MLP_CE(BaseEstimator, ClassifierMixin):
    """
    Standard baseline using a cross-entropy loss
    """
    def __init__(self, hidden_layer_size=100, learning_rate=0.001, batch_size = 64, iterations = 1000, 
                 balanced_classes=False, random_state=None):
        self.hidden_layer_size = hidden_layer_size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.iterations = iterations
        self.balanced_classes = balanced_classes
        self.random_state = random_state

    def _loss(self, z, y):
        ce_loss = F.cross_entropy(z, y, reduction="none")
        return ce_loss

    def fit(self, X, y):
        random_state = check_random_state(self.random_state)
        set_torch_seed(random_state)
        classes, y, class_sizes = np.unique(y, return_inverse=True, return_counts=True)
        n_classes = len(classes)
        assert n_classes > 1, "The input data must contain more than one class"

        device = detect_device()
        mlp = get_mlp(X.shape[1], self.hidden_layer_size, n_classes, device)
        optimizer = torch.optim.Adam(list(mlp.parameters()), lr=self.learning_rate)

        if self.balanced_classes:
            batch_size = int(min(self.batch_size, class_sizes.min() - 1))
            dataloaders = [get_dataloader(X[y==c], additional_inputs=y[y==c], batch_size=batch_size, shuffle=True, drop_last=True) for c in range(n_classes)]
        else:
            batch_size = int(min(self.batch_size, X.shape[0] - 1))
            dataloaders = [get_dataloader(X, additional_inputs=y, batch_size=batch_size, shuffle=True, drop_last=True)]
        dataloaders_iter = [iter(dl) for dl in dataloaders]

        for iteration in range(self.iterations):
            data, labels = get_data_batch(dataloaders, dataloaders_iter, device)
            embedded_data = mlp(data)
            loss = self._loss(embedded_data, labels).mean()
            # Optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self.classes_ = classes
        self.mlp_ = mlp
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


class MLP_MAE(MLP_CE):
    """
    Baseline using a MAE loss as described by Gosh et al. in
    "Robust loss functions under label noise for deep neural networks"
    """
    def __init__(self, hidden_layer_size=100, learning_rate=0.001, batch_size = 64, iterations = 1000, 
                 balanced_classes=False, random_state=None):
        super().__init__(hidden_layer_size, learning_rate, batch_size, iterations, balanced_classes, random_state)


    def _loss(self, z, y):
        p = z.softmax(1).gather(1, y[:, None]).squeeze(1).clamp_min(1e-7)
        mae_loss = (1 - p)
        return mae_loss


class MLP_SCE(MLP_CE):
    """
    Baseline using a symmetric cross-entrop loss as described by Wang et al. in 
    "Symmetric cross entropy for robust learning with noisy labels"
    """
    def __init__(self, hidden_layer_size=100, learning_rate=0.001, batch_size = 64, iterations = 1000, 
                 alpha=0.01, beta=1.0, A=-4, balanced_classes=False, random_state=None):
        super().__init__(hidden_layer_size, learning_rate, batch_size, iterations, balanced_classes, random_state)
        self.alpha = alpha
        self.beta = beta
        self.A = A


    def _loss(self, z, y):
        ce = torch.nn.functional.cross_entropy(z, y, reduction="none")
        p = z.softmax(1).gather(1, y[:, None]).squeeze(1).clamp_min(1e-7)
        sce_loss = self.alpha * ce - self.beta * self.A * (1 - p)
        return sce_loss


class MLP_GCE(MLP_CE):
    """
    Baseline using a generalized cross-entropy loss as described by Zhang et al. in 
    "Generalized cross entropy loss for training deep neural networks with noisy labels"
    """
    def __init__(self, hidden_layer_size=100, learning_rate=0.001, batch_size = 64, iterations = 1000, 
                 q_parameter=0.7, balanced_classes=False, random_state=None):
        super().__init__(hidden_layer_size, learning_rate, batch_size, iterations, balanced_classes, random_state)
        self.q_parameter = q_parameter


    def _loss(self, z, y):
        p = z.softmax(1).gather(1, y[:, None]).squeeze(1).clamp_min(1e-7)
        gce_loss = (1 - p ** self.q_parameter) / self.q_parameter        
        return gce_loss


class MLP_CoTeaching(MLP_CE):
    """
    Baseline using a Co-Teaching network as described by Han et al. in 
    "Co-teaching: Robust training of deep neural networks with extremely noisy labels"
    """
    def __init__(self, hidden_layer_size=100, learning_rate=0.001, batch_size = 64, iterations = 1000, noise_rate = 0.3,
                 Tk_parameter = 10, c_parameter = 1, balanced_classes=False, random_state=None):
        super().__init__(hidden_layer_size, learning_rate, batch_size, iterations, balanced_classes, random_state)
        self.noise_rate = noise_rate
        self.Tk_parameter = Tk_parameter
        self.c_parameter = c_parameter


    def fit(self, X, y):
        random_state = check_random_state(self.random_state)
        set_torch_seed(random_state)
        classes, y, class_sizes = np.unique(y, return_inverse=True, return_counts=True)
        n_classes = len(classes)
        assert n_classes > 1, "The input data must contain more than one class"

        device = detect_device()
        mlps = [get_mlp(X.shape[1], self.hidden_layer_size, n_classes, device) for _ in range(2)]
        optimizers = [torch.optim.Adam(list(m.parameters()), lr=self.learning_rate) for m in mlps]

        if self.balanced_classes:
            batch_size = int(min(self.batch_size, class_sizes.min() - 1))
            dataloaders = [get_dataloader(X[y==c], additional_inputs=y[y==c], batch_size=batch_size, shuffle=True, drop_last=True) for c in range(n_classes)]
        else:
            batch_size = int(min(self.batch_size, X.shape[0] - 1))
            dataloaders = [get_dataloader(X, additional_inputs=y, batch_size=batch_size, shuffle=True, drop_last=True)]
        dataloaders_iter = [iter(dl) for dl in dataloaders]

        iterations_per_epoch = np.ceil(X.shape[0] / (batch_size * len(dataloaders)))

        for iteration in range(self.iterations):
            data, labels = get_data_batch(dataloaders, dataloaders_iter, device)
            embedded_data = [mlp(data) for mlp in mlps]
            if iteration % iterations_per_epoch == 0:
                R_T = 1 - self.noise_rate * min(1.0, (iteration + 1) ** self.c_parameter / (self.Tk_parameter * iterations_per_epoch))
                subset_size = max(1, int(R_T * data.shape[0]))
            with torch.no_grad():
                selection_losses = [self._loss(emb, labels) for emb in embedded_data]
                selection = [loss.argsort()[:subset_size] for loss in selection_losses]
            for i in (0, 1):
                final_loss = self._loss(embedded_data[i][selection[1 - i]], labels[selection[1 - i]]).mean()

                # Optimize
                optimizers[i].zero_grad()
                final_loss.backward()
                optimizers[i].step()

        self.classes_ = classes
        self.mlps_ = mlps
        return self

    def transform(self, X: np.ndarray):
        check_is_fitted(self, "classes_")
        device = detect_device()
        X_torch = torch.from_numpy(X).float().to(device)
        with torch.no_grad():
            X_trans =  (self.mlps_[0](X_torch) + self.mlps_[1](X_torch)).detach().cpu().numpy()
        return X_trans
