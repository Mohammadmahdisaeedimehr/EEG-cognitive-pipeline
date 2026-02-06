"""
EEG Preprocessing Module
Methods for cleaning and preparing EEG data for cognitive analysis
Author: Mohammad Mahdi Saeedimehr
University of Tehran | National Brain Mapping Laboratory
"""

import mne
import numpy as np
from scipy import stats

def clean_eeg_data(raw, l_freq=1.0, h_freq=40.0, method='fir'):
    """
    Clean EEG data with bandpass and notch filtering
    
    Parameters
    ----------
    raw : mne.io.Raw
        Raw EEG data
    l_freq : float
        Low cutoff frequency (Hz)
    h_freq : float
        High cutoff frequency (Hz)
    method : str
        Filter method ('fir' or 'iir')
    
    Returns
    -------
    raw_clean : mne.io.Raw
        Cleaned EEG data
    """
    print(f"Cleaning EEG data: {len(raw.ch_names)} channels, {raw.n_times} samples")
    
    # Create copy to avoid modifying original
    raw_clean = raw.copy()
    
    # 1. Bandpass filter (remove slow drifts and high-frequency noise)
    raw_clean.filter(l_freq=l_freq, h_freq=h_freq, 
                     method=method, fir_design='firwin')
    
    # 2. Notch filter for powerline interference (50 Hz in Iran)
    raw_clean.notch_filter(freqs=50)
    
    # 3. Automatic bad channel detection
    channel_variances = np.var(raw_clean.get_data(), axis=1)
    z_scores = stats.zscore(channel_variances)
    bad_channels = np.where(np.abs(z_scores) > 3)[0]
    
    if len(bad_channels) > 0:
        bad_ch_names = [raw_clean.ch_names[i] for i in bad_channels]
        print(f"Detected potential bad channels: {bad_ch_names}")
        raw_clean.info['bads'] = bad_ch_names
    
    # 4. Re-reference to average (common in cognitive EEG)
    raw_clean.set_eeg_reference(ref_channels='average', projection=True)
    
    return raw_clean

def epoch_data(raw, events, event_dict, tmin=-0.2, tmax=0.8, baseline=(None, 0)):
    """
    Create epochs around cognitive task events
    
    Parameters
    ----------
    raw : mne.io.Raw
        Cleaned EEG data
    events : array
        Event markers from cognitive task
    event_dict : dict
        Event mapping (e.g., {'target': 1, 'distractor': 2})
    tmin, tmax : float
        Epoch time window relative to event (seconds)
    baseline : tuple
        Baseline correction period
    
    Returns
    -------
    epochs : mne.Epochs
        Epoched EEG data
    """
    epochs = mne.Epochs(raw, events=events, event_id=event_dict,
                        tmin=tmin, tmax=tmax, baseline=baseline,
                        preload=True, reject_by_annotation=True)
    
    print(f"Created {len(epochs)} epochs for events: {list(event_dict.keys())}")
    return epochs

def ica_artifact_removal(raw, n_components=20, method='fastica'):
    """
    Remove artifacts using Independent Component Analysis
    
    Parameters
    ----------
    raw : mne.io.Raw
        EEG data
    n_components : int
        Number of ICA components
    method : str
        ICA method ('fastica', 'infomax', or 'picard')
    
    Returns
    -------
    raw_clean : mne.io.Raw
        Artifact-corrected data
    ica : mne.preprocessing.ICA
        ICA object for component inspection
    """
    from mne.preprocessing import ICA
    
    # Fit ICA
    ica = ICA(n_components=n_components, method=method, random_state=97)
    ica.fit(raw)
    
    # Automatically find EOG/ECG artifacts
    eog_indices, eog_scores = ica.find_bads_eog(raw)
    ecg_indices, ecg_scores = ica.find_bads_ecg(raw)
    
    # Combine artifact components
    artifact_components = list(set(eog_indices + ecg_indices))
    
    if artifact_components:
        print(f"Removing artifact components: {artifact_components}")
        ica.exclude = artifact_components
        raw_clean = ica.apply(raw.copy())
    else:
        print("No artifacts detected with automatic methods")
        raw_clean = raw.copy()
    
    return raw_clean, ica