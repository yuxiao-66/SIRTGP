"""
Simulated P300 speller EEG data.

The R = 19 target characters spell "THE_QUICK_BROWN_FOX" on a 6 x 6 speller.
Each character has S sequences; each sequence flashes 6 rows and 6 columns
(2 x 6 = 12 flashes), and exactly one row and one column contain the target.
For every flash the K-channel x T-timepoint signal is

    X = beta_{type} + sqrt(sigma_2) * white noise + sqrt(tau_2) * correlated noise

where beta_{type} is the target / non-target mean response (model.helper.beta)
and the correlated noise uses Sigma1 for target flashes and Sigma0 otherwise,
so channel correlations carry information about the label.

The interaction features X0 are the Fisher-z transformed pairwise channel
correlations within each flash, ordered (0,1), (0,2), ..., (K-2,K-1).
"""

import numpy as np
import model.helper as hp

N_CHANNEL, N_TIME = hp.beta.shape[0], hp.beta.shape[2]

# Standard 6 x 6 P300 speller matrix; '_' is a space.
SPELLER = ["ABCDEF", "GHIJKL", "MNOPQR", "STUVWX", "YZ1234", "56789_"]
TARGET_TEXT = "THE_QUICK_BROWN_FOX"   # R = 19 characters, including three spaces


def text_to_code(text):
    """(R, 2) array of (row, column) indices of each character in the speller matrix."""
    pos = {ch: (r, c) for r, row in enumerate(SPELLER) for c, ch in enumerate(row)}
    return np.array([pos[ch] for ch in text.upper()])


def scaled_beta(peak_ratio):
    """Mean responses with the target peak of channels 0-3 rescaled by peak_ratio / 5."""
    return hp.change_beta(hp.beta.copy(), peak_ratio)


def gendata(beta, sigma_2, tau_2, R=19, S=5, text=TARGET_TEXT):
    """
    Generate one simulated dataset.

    Args:
        beta:    (K, 2, T) mean responses; beta[:, 0] non-target, beta[:, 1] target.
        sigma_2: variance of the independent measurement noise.
        tau_2:   variance of the channel-correlated noise.
        R:       number of characters.
        S:       number of sequences per character.
        text:    characters to spell (length R); their row/column in SPELLER are the
                 target flashes. If None, target rows/columns are drawn at random.

    Returns:
        X:  (R*S*12, K*T)  EEG signals, channel-major (reshape to (-1, K, T)).
        X0: (R*S*12, K(K-1)/2)  Fisher-z pairwise channel correlations.
        y:  (R*S*12,)  1 for target flashes, 0 otherwise.
    """
    K, T = N_CHANNEL, N_TIME
    if text is not None:
        if len(text) != R:
            raise ValueError(f"text has {len(text)} characters but R = {R}")
        target_code = text_to_code(text)
    else:
        target_code = np.random.choice(6, size=(R, 2))
    flash_type = np.eye(6)[target_code.flatten()].reshape([R, 2, 6])
    flash_type = np.stack([flash_type] * S).transpose([1, 0, 2, 3])   # (R, S, 2, 6)
    is_target = flash_type[:, :, :, :, None, None]

    X = np.random.normal(size=[R, S, 2, 6, K, T]) * np.sqrt(sigma_2)
    X += (1 - is_target) * beta[None, None, None, None, :, 0, :]
    X += is_target * beta[None, None, None, None, :, 1, :]

    noise0 = np.random.multivariate_normal(np.zeros(K), hp.Sigma0, [R, S, 2, 6, T]).transpose([0, 1, 2, 3, 5, 4])
    noise1 = np.random.multivariate_normal(np.zeros(K), hp.Sigma1, [R, S, 2, 6, T]).transpose([0, 1, 2, 3, 5, 4])
    X += np.sqrt(tau_2) * ((1 - is_target) * noise0 + is_target * noise1)

    X = X.reshape(-1, K * T)
    y = flash_type.flatten()
    n = X.shape[0]

    X0 = np.zeros((n, K * (K - 1) // 2))
    for i in range(n):
        idx = 0
        for u in range(K - 1):
            for v in range(u + 1, K):
                X0[i, idx] = np.corrcoef(X[i, T * u:T * (u + 1)], X[i, T * v:T * (v + 1)])[0, 1]
                idx += 1
    X0 = np.arctanh(X0)
    return X, X0, y
