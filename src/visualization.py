"""
Visualization Module
Create publication-quality plots for EEG data
Author: Mohammad Mahdi Saeedimehr
NODET Teacher | University of Tehran
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import mne
from matplotlib.colors import LinearSegmentedColormap

def set_persian_font():
    """
    Configure Persian font for plots (for teaching at NODET)
    """
    try:
        # Try to set a Persian-compatible font
        import matplotlib
        matplotlib.font_manager.fontManager.addfont('fonts/iransans.ttf')
        font_name = matplotlib.font_manager.FontProperties(
            fname='fonts/iransans.ttf').get_name()
        matplotlib.rcParams['font.family'] = font_name
        matplotlib.rcParams['axes.unicode_minus'] = False
        print(f"Persian font set to: {font_name}")
    except:
        print("English font used. For Persian, install IRANSans font.")

def plot_cognitive_erp(epochs, conditions=None, channels=['Fz', 'Cz', 'Pz'], 
                      title=None, lang='en'):
    """
    Plot ERP comparison across cognitive conditions
    
    Parameters
    ----------
    epochs : mne.Epochs
        EEG epochs
    conditions : list
        Conditions to plot
    channels : list
        Channels to display
    title : str
        Plot title
    lang : str
        Language for labels ('en' or 'fa')
    """
    if conditions is None:
        conditions = list(epochs.event_id.keys())
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, len(channels), figsize=(5*len(channels), 4))
    
    if len(channels) == 1:
        axes = [axes]
    
    # Language labels
    labels = {
        'en': {'time': 'Time (s)', 'amplitude': 'Amplitude (μV)'},
        'fa': {'time': 'زمان (ثانیه)', 'amplitude': 'دامنه (میکروولت)'}
    }
    
    for idx, ch in enumerate(channels):
        ax = axes[idx]
        
        for cond in conditions:
            # Get evoked response for this condition
            evoked = epochs[cond].average()
            
            # Extract data for this channel
            ch_idx = evoked.ch_names.index(ch)
            times = evoked.times
            data = evoked.data[ch_idx, :]
            
            # Plot
            ax.plot(times, data, label=cond, linewidth=2)
        
        # Add ERP components shading
        if ch == 'Pz':  # P300 component
            ax.axvspan(0.3, 0.5, alpha=0.2, color='gray', label='P300 window')
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.axvline(x=0, color='red', linestyle='--', linewidth=1, 
                   label='Stimulus onset')
        
        ax.set_xlabel(labels[lang]['time'])
        ax.set_ylabel(labels[lang]['amplitude'])
        ax.set_title(f'Channel {ch}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig

def plot_topographic_power(features_df, band='alpha', condition='target', 
                          title=None, lang='en'):
    """
    Create topographic map of brain activity
    
    Parameters
    ----------
    features_df : pandas.DataFrame
        Band power features from extract_band_powers
    band : str
        Frequency band to plot
    condition : str
        Condition to visualize
    title : str
        Plot title
    lang : str
        Language for labels
    """
    # Filter data for specific condition
    cond_data = features_df[features_df['condition'] == condition]
    
    # Average across epochs for each channel
    channel_powers = cond_data.groupby('channel')[f'{band}_power'].mean()
    
    # Create mock info for topography (in real use, use actual montage)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Simple visualization - in real project use mne.viz.plot_topomap
    channels = channel_powers.index.tolist()
    powers = channel_powers.values
    
    # Create a simple scatter topographic representation
    # This is simplified - in practice use MNE's topomap functions
    x_positions = np.random.randn(len(channels))  # Replace with actual positions
    y_positions = np.random.randn(len(channels))
    
    scatter = ax.scatter(x_positions, y_positions, c=powers, 
                        cmap='RdBu_r', s=200, alpha=0.8)
    
    # Add channel labels
    for i, ch in enumerate(channels):
        ax.text(x_positions[i], y_positions[i], ch, 
               fontsize=8, ha='center', va='center')
    
    plt.colorbar(scatter, ax=ax, label=f'{band} power (μV²/Hz)')
    
    if title:
        ax.set_title(title)
    else:
        band_names = {'alpha': 'آلفا' if lang == 'fa' else 'Alpha',
                     'beta': 'بتا' if lang == 'fa' else 'Beta',
                     'theta': 'تتا' if lang == 'fa' else 'Theta'}
        ax.set_title(f'{band_names.get(band, band)} Power - {condition}')
    
    ax.set_aspect('equal')
    ax.axis('off')
    
    return fig

def plot_statistical_comparison(features_df, feature='alpha_power', 
                               group_by='condition', lang='en'):
    """
    Create statistical comparison plots (boxplot + significance)
    
    Parameters
    ----------
    features_df : pandas.DataFrame
        Features dataframe
    feature : str
        Feature column to compare
    group_by : str
        Column to group by (e.g., 'condition', 'channel_group')
    lang : str
        Language for labels
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Boxplot
    sns.boxplot(data=features_df, x=group_by, y=feature, ax=ax1, palette='Set2')
    sns.stripplot(data=features_df, x=group_by, y=feature, ax=ax1, 
                  color='black', alpha=0.5, size=3)
    
    if lang == 'fa':
        ax1.set_xlabel('شرایط آزمایش')
        ax1.set_ylabel('قدرت موج آلفا (μV²/Hz)')
        ax1.set_title('توزیع قدرت موج آلفا در شرایط مختلف')
    else:
        ax1.set_xlabel('Experimental Condition')
        ax1.set_ylabel('Alpha Power (μV²/Hz)')
        ax1.set_title('Alpha Power Distribution Across Conditions')
    
    # Violin plot
    sns.violinplot(data=features_df, x=group_by, y=feature, ax=ax2, 
                   palette='coolwarm', inner='quartile')
    
    if lang == 'fa':
        ax2.set_xlabel('شرایط آزمایش')
        ax2.set_ylabel('قدرت موج آلفا (μV²/Hz)')
        ax2.set_title('تراکم توزیع قدرت موج آلفا')
    else:
        ax2.set_xlabel('Experimental Condition')
        ax2.set_ylabel('Alpha Power (μV²/Hz)')
        ax2.set_title('Density Distribution of Alpha Power')
    
    plt.tight_layout()
    return fig