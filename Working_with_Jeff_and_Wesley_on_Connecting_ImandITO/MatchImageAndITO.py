import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os 
import tifffile
import pymigdal as pm
from migYOLO.utils.get_valid_runs import get_runs
from migYOLO.utils.process_filestring import parse_filename
from migYOLO.db.valid_dates import get_dates
from migYOLO.utils.vignetting_correction import VignettingCorrections

class MatchImageAndITO:
    '''Cut string uses standard pandas query syntax. For example if you want only
     protons with prob > 0.6, you would set cut_string = "prediction == 3 & prob > 0.6"'''
    def __init__(self,run,outdir,cut_string = "prediction == 3 & prob > 0.6"):
        '''kwargs are slope and intercept for energy cut, used by find_true_matches'''
        self.run = run
        self.outdir = outdir
        self.cut_string = cut_string
        self.date = self.run[self.run.find('T')-6:self.run.find('T')]
        self.daqdir = f'/mercury/data3/jschueler1/daq/{self.run}/'
        self.yolofiledir = '/opt/ppd/scratch/jschueler1/yolov3.0/daily_summary_files/'
        self.run_data = self.load_camera_data()
        print('Camera data loaded')
        self.ds = self.load_daq_data()
        print('DAQ loaded')
        self.match_cam_and_daq_idxs()
        print('Cam and ITO have been matched')
        self.integrate_daq_cam()
        print('Integrated')
        self.find_true_matches()
        print('Final matches')
        
        ### Using the mask created in find_true_matches, the following code block removes all daq events that do not correspond to the camera frame ###
        self.run_data = self.run_data[self.run_data['event_selection'].apply(lambda x: len(np.where(np.array(x))[0]))==1] ## Keeps only the dataframe that fits the mask
        self.run_data.index = np.arange(len(self.run_data))
        
        ### Create library of indices to reduce lists of daq ev into single events that match ###
        self.run_data['matched_index'] = self.run_data['event_selection'].apply(lambda x: np.where(np.array(x)==1)[0] if len(np.where(np.array(x)==1)[0])==1 else [1])
        
        ### Get rid of the nonmatching daq events ###
        for col in ['daq_event_index','ITOim','PMT_low','PMT_high','ITO_intensity','event_selection']:
            self.run_data[col] = [self.run_data[col].iloc[i][self.run_data.iloc[i]['matched_index'][0]] for i in range(len(self.run_data))]
            
        ### Remove the temporary columns ###
        self.run_data = self.run_data.drop(columns = ['matched_index','tmp_im_intensity','event_selection'])
        
        ### Save the data ###
        if self.outdir is not None:
            self.save_data()
        
        print('Data saved! Huzzah!')
        
        
        
    def load_camera_data(self):
        '''Grab the yolofiles'''
        df = pd.read_feather(f'{self.yolofiledir}%s_summary_updated.feather' % (self.date))
        if self.cut_string is not None:
            df = df.query(self.cut_string)
            df.index = np.arange(len(df)) 
        df['im_daqindex'] = df['fnum'].astype('int')*200+df['original_index']      
        return df
        
    
    def load_daq_data(self):
        '''Use pymigdal to sync the run'''
        ds = pm.Dataset(self.daqdir,massage_fpga_camera_timestamps=True)
        return ds
    
    def match_cam_and_daq_idxs(self):
        '''Grab the daq indices that correspond to a given camera frame'''
        matches = []
        daqidx = []

        for idx in self.run_data['im_daqindex'].to_list():
            try:
                daqidx.append(self.ds.frame_to_daq[idx])
                matches.append(1)
            except KeyError:
                matches.append(0)
                
        self.run_data['matches'] = matches
        self.run_data = self.run_data.query('matches == 1')
        self.run_data['daq_event_index'] = daqidx
        self.run_data.index = np.arange(len(self.run_data))
    
    
    
    def integrate_daq_cam(self):
        '''Adds columns to dataframe which matches each daq event to its corresponding camera image'''
        def compute_ito_energy(event,threshold = 0.005):
            '''Does a noise subtraction and calculates sum(intensity) of all data > threshold'''
            event = event - np.mean(event[:,:100],axis = 0)
            return event[event > threshold].sum()
        
       
        ITOims = [] ## ITO event with all strips
        PTM_wf_l = [] ## PMT low gain
        PTM_wf_h = [] ## PMT high gain
        img_int = [] ## image intensity
        ito_int = [] ## ito intensity
        
        for i in range(len(self.run_data)):
            tmp = self.run_data.iloc[i]
            itoimevt = [] ## catch all of the itos
            pmtevtl = [] ## catch all of the low gain PMTs
            pmtevth = [] ## catch all of the high gain PMTs
            itens = [] ## catch all of the ito energies
            imens = [] ## catch all of the img energies
            for evt in tmp['daq_event_index']:
                event = self.ds.daq[evt,0:60,0:350][1][0].T
                itens.append(compute_ito_energy(event))
                imens.append(tmp['energy'])
                
                itoimevt.append(event)
                pmtevtl.append(self.ds.daq[evt,60][1][0][0])
                pmtevth.append(self.ds.daq[evt,61][1][0][0])
            ITOims.append(itoimevt)
            PTM_wf_l.append(pmtevtl)
            PTM_wf_h.append(pmtevth)
            img_int.append(imens)
            ito_int.append(itens)
            
        self.run_data['ITOim'] = ITOims
        self.run_data['PMT_low'] = PTM_wf_l
        self.run_data['PMT_high'] = PTM_wf_h
        self.run_data['ITO_intensity'] = ito_int
        self.run_data['tmp_im_intensity'] = img_int ## camera energies placeholder with same structure as daq events --> will be deleted later
        
        
    def find_true_matches(self,slope = 0.0157,intercept = 0):
        '''Match the image and ITO indices using an energy cut (get rid of null or nonmatching events)'''
        def cutfn(img_energy,m,b):
            y = m*img_energy + b
            return y

        mask = []
        img_intensities = self.run_data['tmp_im_intensity'].to_list()
        ito_intensities = self.run_data['ITO_intensity'].to_list()
        for img_energy,ito_energy in zip(img_intensities,ito_intensities):
            mask.append(list(np.array(ito_energy) > cutfn(np.array(img_energy),slope,intercept)))
        
        self.run_data['event_selection'] = mask
        
    def save_data(self):
        '''Saves it'''
        if not os.path.exists(self.outdir):
            os.makedirs(self.outdir)
            
        self.run_data.to_pickle(self.outdir+self.run+'.pkl')
        

if __name__ == '__main__':
    from os import sys
    run = sys.argv[1]
    outdir = sys.argv[2]
    MatchImageAndITO(run, outdir)
    
        
    