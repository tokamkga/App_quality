"""Ensemble ANN fine-tuné (mêmes 5 configurations que le notebook, 3 plis chacune)."""
import numpy as np, pandas as pd
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.utils.class_weight import compute_class_weight

SEED, K = 42, 5
CAT = ['Color', 'Variety', 'blemish_type']
KEYS = ['units', 'drop', 'lr', 'l2', 'act', 'opt', 'bs', 'tau']
TOP = [dict(zip(KEYS, v)) for v in [
    ([64, 32], .1, .03, 1e-3, 'elu', 'adam', 32, 1.0),
    ([32, 16], 0, .03, 1e-3, 'tanh', 'adamw', 32, 1.0),
    ([16], .2, .003, 1e-3, 'elu', 'adam', 64, .3),
    ([16], .3, .01, 1e-3, 'elu', 'adam', 64, 0),
    ([32, 16], 0, .01, 1e-4, 'tanh', 'adam', 16, .3)]]

def load_data(path):
    df = pd.read_csv(path)
    df['y'] = np.floor(df['Quality (1-5)']).astype(int) - 1
    b = df['Blemishes (Y/N)']
    df['has_blemish'] = b.str.startswith('Y').astype(int)
    df['blemish_type'] = (b.str.extract(r'\((.*)\)')[0].fillna('Aucun')
                          .replace({'Bruise': 'Bruising', 'Sunburn': 'Sunburn Patch'}))
    return df.drop(columns=['Quality (1-5)', 'y', 'Blemishes (Y/N)']), df['y'].to_numpy()

def soft(labels, tau):
    if tau == 0:
        return np.eye(K)[labels]
    t = np.exp(-np.abs(np.arange(K)[None, :] - labels[:, None]) / tau)
    return t / t.sum(1, keepdims=True)

def build(n, c):
    m = keras.Sequential([keras.Input((n,))])
    for u in c['units']:
        m.add(layers.Dense(u, activation=c['act'], kernel_regularizer=regularizers.l2(c['l2'])))
        m.add(layers.Dropout(c['drop']))
    m.add(layers.Dense(K, activation='softmax'))
    opt = keras.optimizers.AdamW if c['opt'] == 'adamw' else keras.optimizers.Adam
    m.compile(optimizer=opt(learning_rate=c['lr']), loss='categorical_crossentropy')
    return m

def train(path):
    X, y = load_data(path)
    X, _, y, _ = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
    num = [c for c in X.columns if c not in CAT]
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED)
    ensemble = []
    for c in TOP:
        for tr, va in skf.split(X, y):
            keras.utils.set_random_seed(SEED)
            prep = ColumnTransformer([('n', StandardScaler(), num),
                ('c', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT)])
            A, B = prep.fit_transform(X.iloc[tr]), prep.transform(X.iloc[va])
            w = dict(enumerate(compute_class_weight('balanced', classes=np.arange(K), y=y[tr])))
            m = build(A.shape[1], c)
            m.fit(A, soft(y[tr], c['tau']), validation_data=(B, soft(y[va], c['tau'])), epochs=100,
                  batch_size=c['bs'], class_weight=w, verbose=0, callbacks=[callbacks.EarlyStopping(
                      monitor='val_loss', patience=12, restore_best_weights=True)])
            ensemble.append((prep, m))
    return ensemble

def predict(ensemble, row):
    return np.mean([m(p.transform(row), training=False).numpy()[0] for p, m in ensemble], axis=0)
