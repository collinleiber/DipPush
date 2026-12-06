# DipPush

Implementation of the DipPush classifier for learning from noisy labels.

Required packages:
- scikit-learn
- torch
- clustpy

```
pip install scikit-learn torch clustpy
```

Minimum example:
```
import numpy as np
from clustpy.data import load_wine
from sklearn.preprocessing import StandardScaler
from dip_push import DipPush
from experiments import _add_symmetric_noise
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

X, L = load_wine(return_X_y=True)
n_classes = len(np.unique(L))

sk = StandardScaler()
X = sk.fit_transform(X)

X_train, X_test, L_train, L_test = train_test_split(
    X, L, test_size=0.2, stratify=L, random_state=42)

random_state = np.random.RandomState(42)

for noise_level in [0.0, 0.4]:
    print("Noise level", noise_level)
    L_noisy = _add_symmetric_noise(L_train, noise_level, n_classes, random_state)
    dp = DipPush(hidden_layer_size=100, batch_size=64, iterations=1000, balanced_classes=True, random_state=42)
    dp.fit(X_train, L_noisy)

    pred = dp.predict(X_test)

    print("ACC", accuracy_score(L_test, pred))
```