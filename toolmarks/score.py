"""The score of a model for each teacher: character weights w_T, saved bits Delta_T(M) and the centred score s_T(M).

Every function works on bits per character: one float array per model over the characters of the held-out tool
calls, with NaN where the model has no value (``toolmarks.align`` makes these arrays).
"""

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


def teacher_scores(bits, weights, mean_bits, keep=None):
    """s_T(M) for each teacher T: the bits per character that M saves on the characters weighted by w_T, against the
    mean of all students, minus the average of that saving over all teachers.

    Characters without a value for the model or for any weight student are left out, and so are those outside the
    boolean mask ``keep``.
    """
    bits = np.asarray(bits, dtype=np.float64)
    mask = np.isfinite(bits) & np.isfinite(mean_bits)
    if keep is not None:
        mask &= keep
    saved = mean_bits[mask] - bits[mask]
    delta = {t: float(w[mask] @ saved / w[mask].sum()) for t, w in weights.items()}
    centre = sum(delta.values()) / len(delta)
    return {t: d - centre for t, d in delta.items()}


def weighted_bits(bits, weights, mean_bits, keep=None):
    """L_T(M), the weighted bits per character behind the log score."""
    bits = np.asarray(bits, dtype=np.float64)
    mask = np.isfinite(bits) & np.isfinite(mean_bits)
    if keep is not None:
        mask &= keep
    return {t: float(w[mask] @ bits[mask] / w[mask].sum()) for t, w in weights.items()}
