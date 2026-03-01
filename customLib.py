#General
from pandas import DataFrame
from numpy import random, arange, sin, pi, zeros, array
from numpy.typing import ArrayLike
from typing import List, Tuple
#For MLP functions
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, roc_auc_score,
                            confusion_matrix, roc_curve, auc,
                            precision_recall_curve)
import matplotlib.pyplot as plt
from seaborn import heatmap, histplot


def generate_synthetic_series(
        n_steps: int,
        n_incidents: int,
        incident_min_len: int,
        incident_max_len: int,
        random_state: int = 42) -> Tuple[DataFrame, List[Tuple[int, int]]]:
    """Create a synthetic time series with injected incidents.

    The generated series is built from a baseline that combines a linear
    trend, sinusoidal seasonality, and gaussian noise. A specified number of
    ``incidents`` are then randomly inserted into the series. Each incident
    is either a short spike or a sustained shift in the value. The function
    also returns the intervals where incidents were added for reference or
    evaluation.

    Parameters
    ----------
    n_steps : int
        Total number of time steps in the series.
    n_incidents : int
        Number of anomalies (incidents) to inject into the series.
    incident_min_len : int
        Minimum length (in time steps) of any individual incident.
    incident_max_len : int
        Maximum length (in time steps) of any individual incident.
    random_state : int, optional
        Seed used to initialise the random number generator for reproducible
        results.

    Returns
    -------
    DataFrame
        A pandas DataFrame with columns ``timestamp``, ``value`` and
        ``incident``. The ``incident`` column contains 1.0 for steps falling
        inside an injected incident and 0.0 elsewhere.
    list of tuple
        A list of (start, end) index pairs for each incident interval.

    Notes
    -----
    The baseline series is constructed as::

        value = 2 + 0.0005*t + 0.5*sin(2*pi*t/200) + noise

    where ``noise`` is drawn from a normal distribution with mean 0 and
    standard deviation 0.2. Incident spikes are sampled from a normal
    distribution with mean 3 and standard deviation 0.5, while shifts add a
    constant offset sampled uniformly from 1.5 to 2.5.
    """
    
    assert incident_min_len < incident_max_len, "Incorrect incident lengths"
    assert n_steps > incident_max_len,"Incident cannot be longer than time-series"
    
    random.seed(random_state)
    
    t = arange(n_steps)
    
    trend = 0.0005 * t
    seasonality = 0.5 * sin(2 * pi * t / 200)
    noise = random.normal(0, 0.2, n_steps)
    
    value = 2 + trend + seasonality + noise
    
    labels = zeros(n_steps)
    incident_intervals = []
    
    for _ in range(n_incidents):
        start = random.randint(200, n_steps - incident_max_len)
        length = random.randint(incident_min_len, incident_max_len)
        end = start + length
        
        value[start-50:start] += random.normal(0, 0.5, 50)
        
        incident_type = random.choice(["spike", "shift"])
        
        if incident_type == "spike":
            spike = random.normal(3, 0.5, length)
            value[start:end] += spike
        
        elif incident_type == "shift":
            shift = random.uniform(1.5, 2.5)
            value[start:end] += shift
        
        labels[start:end] = 1
        incident_intervals.append((start, end))
    
    df = DataFrame({
        "timestamp": t,
        "value": value,
        "incident": labels
    })
    
    return df, incident_intervals


def create_sliding_windows(
        series: ArrayLike,
        labels: ArrayLike,
        W: int,
        H: int) -> Tuple[ArrayLike]:
    """Create overlapping sliding windows from a time series.

    Parameters
    ----------
    series : array-like
        The time series values to window.
    labels : array-like
        Binary incident labels for each time step.
    W : int
        Window size (look-back period), by default 50.
    H : int
        Horizon (prediction window), by default 20.

    Returns
    -------
    tuple of (array, array)
        X : array of shape (n_windows, W)
            Windows of the input series.
        y : array of shape (n_windows,)
            Binary labels indicating if any incident occurs in the horizon.
    """
    
    assert len(series) >= W, "Incorrect window parameter W"
    assert len(labels) >= H, "Incorrect window parameter H"
    
    X = []
    y = []
    
    for t in range(W, len(series) - H):
        window = series[t-W:t]
        future = labels[t:t+H]
        
        X.append(window)
        y.append(int(future.sum() > 0))
    
    return array(X), array(y)


def create_nonincident_windows(
        series: ArrayLike,
        labels: ArrayLike,
        W: int,
        H: int) -> Tuple[ArrayLike]:
    """Generate windows whose input segment contains no incidents.

    This is a variant of :func:`create_sliding_windows` that skips any
    window if the look-back portion ``series[t-W:t]`` overlaps an incident
    (``labels`` equal to 1). The horizon label is still computed in the same
    way, so the returned ``y`` values can include positive targets; the point
    is to avoid confusing models with input patterns that already contain
    anomalies.

    Parameters
    ----------
    series : array-like
        The time series values to window.
    labels : array-like
        Binary incident labels for each time step.
    W : int
        Window size (look-back period).
    H : int
        Horizon (prediction window).

    Returns
    -------
    tuple of (array, array)
        ``X`` and ``y`` analogous to :func:`create_sliding_windows`, but only
        including examples where the input window has no incident values.
    """
    
    assert len(series) >= W, "Incorrect window parameter W"
    assert len(labels) >= H, "Incorrect window parameter H"

    X = []
    y = []

    for t in range(W, len(series) - H):
        window = series[t-W:t]
        if labels[t-W:t].sum() > 0:
            continue

        future = labels[t:t+H]

        X.append(window)
        y.append(int(future.sum() > 0))

    return array(X), array(y)


def split_time_series(
        X: ArrayLike,
        y: ArrayLike, 
        Rtrain: int = 0.6,
        Rval: int = 0.1,
        Rtest: int = 0.3) -> Tuple[ArrayLike]:
    """Split time-series data into training, validation, and test sets.

    Parameters
    ----------
    X : array
        Input features/windows. Typically the output of a sliding-window
        transformation on the raw series.
    y : array
        Corresponding binary labels for each window.
    Rtrain : float, optional
        Fraction of samples allocated to the training split (default 0.6).
    Rval : float, optional
        Fraction allocated to the validation split (default 0.1).
    Rtest : float, optional
        Fraction allocated to the test split (default 0.3).

    Returns
    -------
    tuple of arrays
        ``(Xtrain, Xval, Xtest, ytrain, yval, ytest)`` containing the
        partitioned subsets. The ratios are applied sequentially in the same
        order as the input data (i.e. no shuffling).

    Notes
    -----
    - The ratios must sum to at most 1.0; leftover examples (e.g. due to
        floating point rounding) are placed in the test split.
    - The function asserts that ``len(X) == len(y)`` to ensure alignment.
    """
    
    assert (Rtrain + Rval + Rtest) <= 1, "Ratios cannot add up to more than 1"
    assert len(X) == len(y), "X and y are not of equal length"
    
    train_len = int(round(len(X) * Rtrain, 0))
    val_len = int(round(len(X) * Rval, 0)) + train_len
    
    Xtrain, Xval, Xtest = X[:train_len], X[train_len:val_len], X[val_len:]
    ytrain, yval, ytest = y[:train_len], y[train_len:val_len], y[val_len:]
    
    return Xtrain, Xval, Xtest, ytrain, yval, ytest


def describe_MLP(
        model_obj: MLPClassifier,
        X_test: ArrayLike,
        y_test: ArrayLike,
        y_pred: ArrayLike) -> None:
    """
    Print detailed configuration and evaluation results for an MLPClassifier.

    Parameters
    ----------
    model_obj : MLPClassifier
        A fitted multi-layer perceptron classifier.
    X_test : ArrayLike
        Test set features used to compute prediction probabilities.
    y_test : ArrayLike
        True labels corresponding to ``X_test``.
    y_pred : ArrayLike
        Predicted labels obtained from ``model_obj`` on ``X_test``.

    Returns
    -------
    None
        Output is printed directly; no value is returned.
    """
    
    print("="*53)
    print("Observing the final model: MLPClassifier")
    print("-"*53)
    print("PARAMETERS OF THE MODEL")
    print("\tHIDDEN LAYER SIZES: {}".format(model_obj.hidden_layer_sizes))
    print("\tACTIVATION FUNCTION: {}".format(model_obj.activation))
    print("\tSOLVER: {}".format(model_obj.solver))
    print("\tALPHA: {}".format(model_obj.alpha))
    print("\tLEARNING RATE: {}".format(model_obj.learning_rate_init))
    print("-"*53)
    
    shapes = [c.shape for c in model_obj.coefs_]
    print('ARCHITECTURE: {}'.format(shapes))
    total_params = sum(c.size for c in model_obj.coefs_) + sum(b.size 
                                        for b in model_obj.intercepts_)
    print('TOTAL LEARNED PARAMETERS: {}'.format(total_params))
    print("-"*53)
    
    print(f"EVALUATION ON A TEST SET:")
    print(classification_report(y_test, y_pred))
    print("-"*53)
    
    y_proba = model_obj.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print('ROC AUC:', auc)
    print("="*53)


def visuals_MLP(
        model_obj: MLPClassifier,
        X_test: ArrayLike,
        y_test: ArrayLike,
        y_pred: ArrayLike) -> None:
    """
    Display a set of diagnostic plots for an MLPClassifier's performance.

    The following subplots are created in a 2x2 layout:
    1. Confusion matrix heatmap.
    2. ROC curve with calculated AUC.
    3. Precision–recall curve with average precision.
    4. Histogram of predicted positive-class probabilities.

    Parameters
    ----------
    model_obj : MLPClassifier
        A trained multi-layer perceptron classifier.
    X_test : ArrayLike
        Test set features for computing prediction probabilities.
    y_test : ArrayLike
        True binary labels for the test set.
    y_pred : ArrayLike
        Model predictions used for the confusion matrix.

    Returns
    -------
    None
        Figures are displayed using matplotlib; the function returns nothing.
    """
    
    y_proba = model_obj.predict_proba(X_test)[:, 1]
    
    plt.figure(figsize=(14,10))
    
    plt.subplot(2,2,1)
    cm = confusion_matrix(y_test, y_pred)
    heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    plt.subplot(2,2,2)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0,1],[0,1],'--', color='gray')
    plt.title('ROC Curve')
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.legend()
    
    plt.subplot(2,2,3)
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(rec, prec)
    plt.plot(rec, prec, label=f'AP = {pr_auc:.3f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    
    plt.subplot(2,2,4)
    histplot(y_proba, bins=30, kde=True)
    plt.title('Predicted score distribution (positive class)')
    
    plt.tight_layout()
