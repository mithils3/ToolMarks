"""The score of a model for each teacher: character weights w_T, the weighted loss L_T(M), the baseline B_T, the log ratio
r_T(M) = ln(B_T / L_T(M)) and the centred score s_T(M).

Every function works on bits per character: one float array per model over the characters of the held-out tool
calls, with NaN where the model has no value (``toolmarks.align`` makes these arrays).
"""

import math

import numpy as np


def average_run_sets(student_bits, teacher_of):
    """Mean bits of the students of each teacher, for teachers with two sets of runs.

    student_bits: {run set: array}; teacher_of: {run set: teacher}. Returns {teacher: array}, in order of first use.
    """
    groups = {}
    for run_set, bits in student_bits.items():
        groups.setdefault(teacher_of[run_set], []).append(np.asarray(bits, dtype=np.float64))
    return {teacher: np.mean(np.vstack(rows), axis=0) for teacher, rows in groups.items()}


def character_weights(teacher_bits):
    """w_T(i) = max(0, mean over the other teachers' students of b(i) - b(i) of the student of T).

    teacher_bits: {teacher: bits per character of its student}. Returns ({teacher: weights}, mean bits of all students).
    The mean is NaN on a character that any student lacks, and such a character has weight 0.
    """
    total = sum(teacher_bits.values())
    k = len(teacher_bits)
    weights = {t: np.nan_to_num(np.maximum((total - b) / (k - 1) - b, 0.0)) for t, b in teacher_bits.items()}
    return weights, total / k


def losses(bits, weights, mean_bits, keep=None):
    """({teacher: L_T(M)}, {teacher: B_T}): the weighted mean bits per character of the model, and of the students that set
    the weights, on the same characters. The mean over students of L_T equals the weighted mean of ``mean_bits``.

    Characters without a value for the model or for any weight student are left out, and so are those outside the
    boolean mask ``keep``.
    """
    bits = np.asarray(bits, dtype=np.float64)
    mask = np.isfinite(bits) & np.isfinite(mean_bits)
    if keep is not None:
        mask &= keep

    def weighted_mean(x):
        return {t: float(w[mask] @ x[mask] / w[mask].sum()) for t, w in weights.items()}

    return weighted_mean(bits), weighted_mean(mean_bits)


def log_ratios(loss, baseline):
    """r_T(M) = ln(B_T / L_T(M)) for each teacher."""
    return {t: math.log(baseline[t] / loss[t]) for t in loss}


def centred(values):
    """Each value minus the mean over all teachers."""
    mean = sum(values.values()) / len(values)
    return {t: x - mean for t, x in values.items()}


def teacher_scores(bits, weights, mean_bits, keep=None):
    """s_T(M) for each teacher T: r_T(M) minus its mean over all teachers."""
    return centred(log_ratios(*losses(bits, weights, mean_bits, keep)))
