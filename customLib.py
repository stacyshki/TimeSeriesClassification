from pandas import DataFrame
from numpy import random, arange, sin, cos, pi, zeros, array
from typing import List, Tuple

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
  random_state : int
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
  series: array,
  labels: array,
  W: int,
  H: int) -> Tuple[array, array]:
  """Create overlapping sliding windows from a time series.

  Parameters
  ----------
  series : array-like
      The time series values to window.
  labels : array-like
      Binary incident labels for each time step.
  W : int, optional
      Window size (look-back period), by default 50.
  H : int, optional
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