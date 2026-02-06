"""
Feature Extraction Module
Extract cognitive features from EEG data
Author: Mohammad Mahdi Saeedimehr
Institute for Research in Fundamental Science (IPM)
"""

import numpy as np
from scipy import signal, stats
import pandas as pd

def extract_band_powers(epochs, bands=None):
    """
    Extract power in cognitive-relevant frequency bands
    
    Parameters
    ----------
    epochs : mne.Epochs
        Epoched EEG data
    bands : dict
        Frequency bands for cognitive analysis
    
    Returns
    -------
    band_features : pandas.DataFrame
        Band power features for each epoch and channel
    """
    if bands is None:
        # Standard cognitive frequency bands
        bands = {
            'delta': (1, 4),      # Deep sleep, unconscious processing
            'theta': (4, 8),      # Drowsiness, meditation, memory encoding
            'alpha': (8, 13),     # Relaxed alertness, inhibition
            'beta': (13, 30),     # Active thinking, focus, anxiety
            'gamma': (30, 45)     # Cognitive processing, perception binding
        }
    
    data = epochs.get_data()  # Shape: (n_epochs, n_channels, n_times)
    sfreq = epochs.info['sfreq']
    n_epochs, n_channels, n_times = data.shape
    
    # Initialize results dictionary
    results = {
        'epoch': [],
        'channel': [],
        'condition': []
    }
    
    # Add band columns
    for band_name in bands.keys():
        results[f'{band_name}_power'] = []
        results[f'{band_name}_power_db'] = []
    
    # Extract features for each epoch and channel
    for epoch_idx in range(n_epochs):
        condition = epochs.events[epoch_idx, 2]
        
        for ch_idx in range(n_channels):
            signal_data = data[epoch_idx, ch_idx, :]
            
            # Calculate PSD using Welch's method
            freqs, psd = signal.welch(signal_data, fs=sfreq, 
                                      nperseg=min(256, n_times))
            
            # Calculate power in each band
            for band_name, (low_freq, high_freq) in bands.items():
                # Find frequency indices
                idx_band = np.where((freqs >= low_freq) & (freqs <= high_freq))[0]
                
                if len(idx_band) > 0:
                    # Absolute power (μV²/Hz)
                    abs_power = np.trapz(psd[idx_band], freqs[idx_band])
                    
                    # Relative power (dB)
                    total_power = np.trapz(psd, freqs)
                    rel_power_db = 10 * np.log10(abs_power / total_power)
                else:
                    abs_power = np.nan
                    rel_power_db = np.nan
                
                # Store results
                results['epoch'].append(epoch_idx)
                results['channel'].append(epochs.ch_names[ch_idx])
                results['condition'].append(condition)
                results[f'{band_name}_power'].append(abs_power)
                results[f'{band_name}_power_db'].append(rel_power_db)
    
    # Convert to DataFrame
    df_features = pd.DataFrame(results)
    
    # Add metadata
    df_features.attrs['sfreq'] = sfreq
    df_features.attrs['bands'] = bands
    df_features.attrs['n_epochs'] = n_epochs
    
    return df_features

def extract_erp_features(epochs, time_windows=None):
    """
    Extract Event-Related Potential (ERP) features
    
    Parameters
    ----------
    epochs : mne.Epochs
        Epoched EEG data
    time_windows : dict
        Time windows for ERP components
    
    Returns
    -------
    erp_features : pandas.DataFrame
        ERP amplitude and latency features
    """
    if time_windows is None:
        # Common cognitive ERP components
        time_windows = {
            'N100': (0.08, 0.12),    # Early sensory processing
            'P200': (0.15, 0.25),    # Attention allocation
            'N200': (0.20, 0.35),    # Conflict detection
            'P300': (0.30, 0.50),    # Context updating
            'N400': (0.35, 0.55),    # Semantic processing
            'LPC': (0.50, 0.80)      # Memory encoding
        }
    
    data = epochs.get_data()
    times = epochs.times
    n_epochs, n_channels, n_times = data.shape
    
    results = {
        'epoch': [],
        'channel': [],
        'condition': []
    }
    
    # Add ERP component columns
    for component in time_windows.keys():
        results[f'{component}_amplitude'] = []
        results[f'{component}_latency'] = []
        results[f'{component}_area'] = []
    
    # Extract features for each epoch and channel
    for epoch_idx in range(n_epochs):
        condition = epochs.events[epoch_idx, 2]
        
        for ch_idx in range(n_channels):
            epoch_signal = data[epoch_idx, ch_idx, :]
            
            results['epoch'].append(epoch_idx)
            results['channel'].append(epochs.ch_names[ch_idx])
            results['condition'].append(condition)
            
            # Extract each ERP component
            for component, (t_start, t_end) in time_windows.items():
                # Find time indices
                idx_time = np.where((times >= t_start) & (times <= t_end))[0]
                
                if len(idx_time) > 0:
                    component_signal = epoch_signal[idx_time]
                    component_times = times[idx_time]
                    
                    # Amplitude (mean and peak)
                    mean_amp = np.mean(component_signal)
                    peak_amp = np.max(np.abs(component_signal))
                    
                    # Latency of peak
                    peak_idx = np.argmax(np.abs(component_signal))
                    latency = component_times[peak_idx]
                    
                    # Area under the curve
                    area = np.trapz(component_signal, component_times)
                    
                    results[f'{component}_amplitude'].append(peak_amp)
                    results[f'{component}_latency'].append(latency)
                    results[f'{component}_area'].append(area)
                else:
                    results[f'{component}_amplitude'].append(np.nan)
                    results[f'{component}_latency'].append(np.nan)
                    results[f'{component}_area'].append(np.nan)
    
    return pd.DataFrame(results)

def extract_functional_connectivity(epochs, method='plv'):
    """
    Extract functional connectivity between brain regions
    
    Parameters
    ----------
    epochs : mne.Epochs
        EEG data
    method : str
        Connectivity method ('plv', 'coherence', 'imag_coherence')
    
    Returns
    -------
    conn_matrix : numpy.ndarray
        Connectivity matrix (n_channels × n_channels × n_epochs)
    """
    from mne.connectivity import spectral_connectivity
    
    # Calculate connectivity
    conn, freqs, times, n_epochs, n_tapers = spectral_connectivity(
        epochs, method=method, mode='multitaper',
        sfreq=epochs.info['sfreq'], fmin=1, fmax=40,
        faverage=True, mt_adaptive=True, n_jobs=1
    )
    
    return conn