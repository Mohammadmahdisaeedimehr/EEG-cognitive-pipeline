"""
Stroop Task Experiment
A classic cognitive psychology task implemented in PsychoPy
Author: Mohammad Mahdi Saeedimehr
For teaching cognitive psychology at NODET and University of Tehran
"""

from psychopy import visual, core, event, data, gui
import pandas as pd
import numpy as np
import random
from datetime import datetime

class StroopExperiment:
    """Stroop task implementation for EEG synchronization"""
    
    def __init__(self, participant_id, session=1, lang='fa'):
        """
        Initialize Stroop experiment
        
        Parameters
        ----------
        participant_id : str
            Participant identifier
        session : int
            Session number
        lang : str
            Language for stimuli ('fa' for Persian, 'en' for English)
        """
        self.participant_id = participant_id
        self.session = session
        self.lang = lang
        
        # Color mappings
        self.colors = {
            'en': ['RED', 'GREEN', 'BLUE', 'YELLOW'],
            'fa': ['قرمز', 'سبز', 'آبی', 'زرد']
        }
        
        # Color values for display
        self.color_values = {
            'RED': '#FF0000',
            'GREEN': '#00FF00', 
            'BLUE': '#0000FF',
            'YELLOW': '#FFFF00',
            'قرمز': '#FF0000',
            'سبز': '#00FF00',
            'آبی': '#0000FF',
            'زرد': '#FFFF00'
        }
        
        # Create data storage
        self.trials_data = []
        
        # Create experiment directory
        import os
        self.data_dir = f'data/behavioral/{participant_id}'
        os.makedirs(self.data_dir, exist_ok=True)
    
    def create_trials(self, n_trials=40):
        """Create trial sequence"""
        trials = []
        color_words = self.colors[self.lang]
        
        for trial_num in range(n_trials):
            # Randomly select word and color
            word = random.choice(color_words)
            ink_color = random.choice(color_words)
            
            # Determine condition
            if word == ink_color:
                condition = 'congruent'
            else:
                condition = 'incongruent'
            
            trials.append({
                'trial_num': trial_num + 1,
                'word': word,
                'ink_color': ink_color,
                'condition': condition,
                'correct_key': self.get_correct_key(ink_color)
            })
        
        # Randomize trial order
        random.shuffle(trials)
        return trials
    
    def get_correct_key(self, color_word):
        """Map color to response key"""
        key_mapping = {
            'en': {'RED': 'r', 'GREEN': 'g', 'BLUE': 'b', 'YELLOW': 'y'},
            'fa': {'قرمز': 'r', 'سبز': 'g', 'آبی': 'b', 'زرد': 'y'}
        }
        return key_mapping[self.lang][color_word]
    
    def run(self, fullscreen=False):
        """Run the Stroop experiment"""
        # Create window
        if fullscreen:
            win = visual.Window(fullscr=True, color='black', units='height')
        else:
            win = visual.Window(size=(800, 600), color='black', units='height')
        
        # Create stimuli
        instruction_text = {
            'en': "Press the key matching the INK COLOR (not the word):\n"
                  "R=Red, G=Green, B=Blue, Y=Yellow\n\n"
                  "Press SPACE to begin",
            'fa': "کلید منطبق با رنگ متن را فشار دهید (نه معنای کلمه):\n"
                  "R=قرمز, G=سبز, B=آبی, Y=زرد\n\n"
                  "برای شروع SPACE را فشار دهید"
        }
        
        instruction = visual.TextStim(win, text=instruction_text[self.lang],
                                     height=0.05, wrapWidth=1.5, color='white')
        
        fixation = visual.TextStim(win, text='+', height=0.1, color='white')
        
        # Show instructions
        instruction.draw()
        win.flip()
        event.waitKeys(keyList=['space'])
        
        # Create trials
        trials = self.create_trials(n_trials=40)
        
        # Practice trials
        if self.show_practice(win):
            print("Practice completed successfully")
        else:
            print("Participant opted to skip practice")
        
        # Main experiment
        clock = core.Clock()
        
        for trial in trials:
            # Fixation (500ms)
            fixation.draw()
            win.flip()
            core.wait(0.5)
            
            # Stimulus presentation
            stimulus = visual.TextStim(win, text=trial['word'],
                                      height=0.15,
                                      color=self.color_values[trial['ink_color']])
            
            stimulus.draw()
            win.flip()
            
            # Record response
            clock.reset()
            keys = event.waitKeys(keyList=['r', 'g', 'b', 'y', 'escape'],
                                  maxWait=3.0)
            
            # Process response
            if keys:
                if 'escape' in keys:
                    print("Experiment terminated by participant")
                    break
                    
                response_key = keys[0]
                reaction_time = clock.getTime()
                correct = (response_key == trial['correct_key'])
            else:
                response_key = None
                reaction_time = 3.0  # Timeout
                correct = False
            
            # Store trial data
            trial_data = {
                **trial,
                'response_key': response_key,
                'reaction_time': reaction_time * 1000,  # Convert to ms
                'correct': correct,
                'participant_id': self.participant_id,
                'session': self.session,
                'language': self.lang,
                'timestamp': datetime.now().isoformat()
            }
            
            self.t