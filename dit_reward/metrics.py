"""Finite, tie-aware Pick-a-Pic metrics with validation-only calibration."""
import math

def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Scores must be finite numbers")
    return float(value)

def probabilities(score_0, score_1):
    a, b = _finite(score_0), _finite(score_1)
    maximum = max(a, b)
    e0, e1 = math.exp(a-maximum), math.exp(b-maximum)
    return e0/(e0+e1), e1/(e0+e1)

def ground_truth(row):
    labels = (row['label_0'], row['label_1'])
    if any(isinstance(x, bool) for x in labels):
        raise ValueError("Boolean preference labels are not valid")
    if labels == (1.0, 0.0):
        return '0'
    if labels == (0.0, 1.0):
        return '1'
    if labels == (0.5, 0.5):
        return 'tie'
    raise ValueError("Labels must be (1,0), (0,1), or (0.5,0.5)")

def prediction(row, threshold):
    threshold = _finite(threshold)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1]")
    p0, p1 = probabilities(row['score_0'], row['score_1'])
    return 'tie' if abs(p0-p1) <= threshold else ('0' if p0>p1 else '1')

def pair_credit(label, predicted):
    if label not in ('0','1','tie') or predicted not in ('0','1','tie'):
        raise ValueError("Invalid preference category")
    return 1.0 if label == predicted else (0.5 if 'tie' in (label,predicted) else 0.0)

def score(rows, threshold):
    if not rows:
        raise ValueError("Empty evaluation split")
    points = [pair_credit(ground_truth(row), prediction(row,threshold)) for row in rows]
    return {'n_pairs':len(points), 'accuracy':sum(points)/len(points),
            'full_credit_pairs':points.count(1.0), 'half_credit_pairs':points.count(0.5),
            'zero_credit_pairs':points.count(0.0)}

def evaluate(validation, test, thresholds=None):
    thresholds = [i/20 for i in range(21)] if thresholds is None else list(thresholds)
    if not thresholds or thresholds != sorted(set(thresholds)):
        raise ValueError("Grid must be nonempty, unique, ascending")
    sweep = [{'threshold':t, 'accuracy':score(validation,t)['accuracy']} for t in thresholds]
    selected = max(sweep, key=lambda x:x['accuracy'])['threshold']
    return {'selected_using':'validation_only','tie_break':'first maximum in ascending grid',
            'selected_threshold':selected,'validation_sweep':sweep,
            'validation':score(validation,selected),'test':score(test,selected)}
