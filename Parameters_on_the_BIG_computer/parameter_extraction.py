from skimage import filters, measure, morphology
from scipy.ndimage import gaussian_filter
import glob
import os
import matplotlib.pyplot as plt
import time
import pandas as pd
import numpy as np
from skimage import io
import corner

class parameter_extraction: #will work on a specific image and YOLO file Will write wrapper script to do analysis on images where a YOLO outfile exists
    
    def __init__(self,run,fnum,outdir,flatmap,masterdark,masterdarksigma,masksig = 3, maskbin = 8, maskthresh = 0.02, ARthresh = 20, save = True,binned = False): #inputs are (1) run name (2) file number of image (3) masterDark path and file (4) master dark sigma (noise) distribution path and file (5) flatmap path and file
        
        '''Load masterdark frame and noise distribution'''
        self.dark, self.noise = self.load_dark_frame_data(masterdark,masterdarksigma)
        self.flat = self.load_flatmap(flatmap)

        '''Convert file number into a string with the proper formatting'''
        self.fnum = str(fnum).zfill(4)

        '''Use the run name to get the date (important for directory hunting)'''
        self.run     = run
        self.date    = self.run[self.run.find('T')-6:self.run.find('T')] #Gets date in YYMMDD
        self.subdate = self.date[:-2] #YYMM

        '''Get paths for images and YOLO file'''
        self.migdir   = '/pnfs/pp.rl.ac.uk/data/gridpp/migdal/%s/%s/%s/'%(self.subdate,self.date,self.run)
        self.imfile   = self.migdir+'images/%s.%s.MTIFF'%(self.run,self.fnum)
        self.yolofile = self.migdir+'yolo_outfiles/with_pixel_hits/%s.%s.feather'%(self.run,self.fnum)

        '''Load global static variables'''
        self.masksig    = masksig
        self.maskbin    = maskbin
        self.maskthresh = maskthresh
        self.ARthresh   = ARthresh

        '''Load data'''
        self.ims, self.yolo = self.load_data()
    
        '''Perform analysis'''
        self.data = self.extract()
        self.data['fnum'] = self.fnum
        try:
            gain = self.get_gain()
            self.data['gain'] = gain
        except: #Write -1 to gain if extracting the gain failed for some reason
            self.data['gain'] = -1
        
        self.data = self.data.dropna() #get rid of nans
        self.data.index = [i for i in range(0,len(self.data))] #reindex from 0
        
        '''Save output'''
        if save:
            if outdir[-1:] != '/':
                outdir = outdir+'/'
            
            try:
                self.data.to_feather(outdir+os.path.splitext(os.path.split(self.imfile)[1])[0]+'.feather')
            except:
                print("Something went wrong, didn't save")
    '''Methods'''

    def extract(self): #Main module. Creates a dataframe with the parameters of interest
        CentroidDiffs = []
        AreaRatios    = []
        IAreaRatios   = [] #Intesnity weighted area ratio
        IntenStds     = []
        Intensities   = []
        Densities     = []
        Lengths       = []
        NTracks       = []
        frameNums     = []

        frames = sorted(self.yolo['original_index'].unique())

#         for i, frame in enumerate(frames):
#             im = self.ims[frame]
#             try:
#                 CD,AR,IAr,Den,I,L,Num = self.Get_Properties(im)
#                 CentroidDiffs.append(CD)
#                 AreaRatios.append(AR)
#                 IAreaRatios.append(IAr)
#                 Densities.append(Den)
#                 Intensities.append(I)
#                 Lengths.append(L)
#                 NTracks.append([Num for i in range(0,len(CD))])
#                 frameNums.append([int(frame) for i in range(0,len(CD))])
#             except:
#                 pass
#         '''Store all results in a pandas dataframe'''
#         df = pd.DataFrame()
#         df['CentroidDiff'] = np.concatenate(CentroidDiffs)
#         df['AreaRatio']    = np.concatenate(AreaRatios)
#         df['IAreaRatio']   = np.concatenate(IAreaRatios)
#         df['Intensity']    = np.concatenate(Intensities)
#         df['Density']      = np.concatenate(Densities)
#         df['Length']       = np.concatenate(Lengths)
#         df['nTracks']      = np.concatenate(NTracks)
#         df['frameNum']     = np.concatenate(frameNums)

        for i, frame in enumerate(frames):
            im = self.ims[frame]
            try:
#                 if binned:
#                     CD,AR,IAr,Den,I,L,Num,ISt = self.Get_Properties4x4(im)
#                     CentroidDiffs.extend(CD)
#                     AreaRatios.extend(AR)
#                     IAreaRatios.extend(IAr)
#                     Densities.extend(Den)
#                     Intensities.extend(I)
#                     IntenStds.extend(ISt)
#                     Lengths.extend(L)
#                     NTracks.extend([Num for i in range(0,len(CD))])
#                     frameNums.extend([int(frame) for i in range(0,len(CD))])
#                 else:
                CD,AR,IAr,Den,I,L,Num,ISt = self.Get_Properties(im)
                CentroidDiffs.extend(CD)
                AreaRatios.extend(AR)
                IAreaRatios.extend(IAr)
                Densities.extend(Den)
                Intensities.extend(I)
                IntenStds.extend(ISt)
                Lengths.extend(L)
                NTracks.extend([Num for i in range(0,len(CD))])
                frameNums.extend([int(frame) for i in range(0,len(CD))])
            except:
                pass
        '''Store all results in a pandas dataframe'''
        df = pd.DataFrame()
        df['CentroidDiff'] = np.array(CentroidDiffs)
        df['AreaRatio']    = np.array(AreaRatios)
        df['IAreaRatio']   = np.array(IAreaRatios)
        df['Intensity']    = np.array(Intensities)
        df['Density']      = np.array(Densities)
        df['Length']       = np.array(Lengths)
        df['nTracks']      = np.array(NTracks)
        df['IntStds']      = np.array(IntenStds)
        df['frameNum']     = np.array(frameNums)
        return df

    def get_gain(self):
        '''Loads the Fe55 calibration file nearest in time to the run this was performed on'''
        calibration_basedir = '/home/ppd/jschueler1/MTIFF_processing/yolo/calibration_scale_factors/'
        runtime = int(self.run[self.run.find('T')+1:self.run.find('T')+7]) #time of run in hhmmss

        calibration_fileList = [fi for fi in os.listdir(calibration_basedir) if self.date in fi] #only pick calibrations on the day that the run was recorded
        calibration_fileTimes = np.array([int(fi[fi.find('T')+1:fi.find('T')+7]) for fi in calibration_fileList]) #times of all calibrations on the given date

        tdiff = np.abs(runtime-calibration_fileTimes)
        cal_index = np.argmin(tdiff)
        calibration_file = calibration_basedir+calibration_fileList[cal_index]
        gain = np.load(calibration_file)[1]
        return gain
        
    def load_dark_frame_data(self,masterdark,masterdarksigma):
        '''Loads master dark frame and master dark noise (sigma) distribution.
        Function will complain if the masterdark and noise distributions aren't
        both either .npy or .npz extensions'''
        if os.path.splitext(masterdark)[1] == '.npz':
            dark = np.load(masterdark)
            dark = dark[dark.files[0]]
            darkSigma = np.load(masterdarksigma)
            darkSigma = darkSigma[darkSigma.files[0]]
        elif os.path.splitext(masterdark)[1] == '.npy':
            dark = np.load(masterdark)
            darkSigma = np.load(masterdarksigma)
        else:
            raise ValueError("Master dark frame and noise must both be .npy or .npz")
        return dark, darkSigma
    
    def load_flatmap(self,flatmap):
        '''Loads flatfielding distribution.
        Function will complain if this isn't
        either .npy or .npz extensions'''
        
        if os.path.splitext(flatmap)[1] == '.npz':
            flat = np.load(flatmap)
            flat = flat[flat.files[0]]
        elif os.path.splitext(flatmap)[1] == '.npy':
            flat = np.load(flatmap)
        else:
            raise ValueError("Flatmap must be .npy or .npz")
        return flat

    def load_data(self):
        '''Loads darksubtracted images and corresponding yolo file'''
        ims  = io.imread(self.imfile,plugin = 'pil') - self.dark
        yolo = pd.read_feather(self.yolofile)
        
        ### Here's an optional command that only grabs the yolo NRs --> comment out if unwanted ###
        yolo = yolo[yolo['prediction'] == 5] ######################################################
        ###########################################################################################
        
        return ims, yolo
        
    def Get_Properties(self, img):
        #Common Factors for binning: 1, 2, 4, 8, 16, 32, 64, 128
        CDiffs  = []
        ArRats  = []
        IArRats = []
        Densis  = []
        Intens  = []
        Lengts  = []
        InStds  = []

    
        mask1 = img >= self.masksig*self.noise ## Complete an initial cut to find tracks above the noise
        mask1 = self.binim(mask1,(self.maskbin,self.maskbin)) ## Bin the mask (using the mean) to bring the above-thresh pixels together
        mask1 = mask1 >= self.maskthresh ## Set a new threshold to mask above
        mask1 = morphology.remove_small_objects(mask1, 4) ## Remove all clusters from the mask less than 4 pix large
        mask1 = morphology.remove_small_holes(mask1, 2) ## Remove all holes in clusters from the mask less than 2 pix large
        mask1 = self.Upscale_Image(mask1,(self.maskbin,self.maskbin)) ## Make the mask the same size as the image
        if len(np.where(mask1)[0]) == 0:
            '''If there are no tracks in the image, just skip it'''
            return [np.nan],[np.nan],[np.nan],[np.nan],[np.nan],[np.nan],[np.nan]

        else:     
            labels1 = measure.label(mask1)

            properties = ['centroid','weighted_centroid','area','axis_major_length']#,'solidity']
            props = measure.regionprops_table(labels1,img,properties=properties)

            Cent0 = props['centroid-0']
            WCent0 = props['weighted_centroid-0']
            Cent1 = props['centroid-1']
            WCent1 = props['weighted_centroid-1']
            Length = props['axis_major_length']
            Area = props['area']

            Numtrax = [len(np.unique(labels1)[1:])]

            '''Makes sure that props arrays have the same length as the number of tracks, otherwise doesn't write output'''
            if (len(Cent0) != Numtrax[0]) or (len(WCent0) != Numtrax[0]) or (len(Cent1) != Numtrax[0]) or (len(WCent1) != Numtrax[0]) or (len(Length) != Numtrax[0]) or (len(Area) != Numtrax[0]):
                raise ValueError("Lengths of properties don't match the number of unique tracks, frame skipped")

            '''Compute quantities of interest'''
            for i,lab in enumerate(np.unique(labels1)[1:]):
                track_loc = np.where(labels1 == lab)

                '''Fiducialize'''
                if np.max(track_loc[0])==img.shape[1] or np.max(track_loc[1])==img.shape[0] or np.min(track_loc[0])==0 or np.min(track_loc[1])==0: #will drop nans in pandas dataframe
                    return [np.nan],[np.nan],[np.nan],[np.nan],[np.nan],[np.nan],[np.nan]
                else:

                    trackIs_i = img[track_loc[0],track_loc[1]]
                    flatcor = self.flat[track_loc[0],track_loc[1]]
                    trackIs = trackIs_i/flatcor

                    aboveT = [i for i in trackIs if i > self.ARthresh]
                    ArRat = len(aboveT)/len(trackIs)
                    IRat  = sum(aboveT)/sum(trackIs) #Intensity ratio, because why not
                    InStd = np.std(trackIs)

                    Intensity = sum(trackIs) #np.sum(np.where(labels1==lab,1,0)*img)
                    CDiff = np.sqrt((WCent0[i]-Cent0[i])**2+(WCent1[i]-Cent1[i])**2)
                    Densi = Intensity/Area[i]

                    CDiffs.append(CDiff)
                    ArRats.append(ArRat)
                    IArRats.append(IRat)
                    Densis.append(Densi)
                    Intens.append(Intensity)
                    Lengts.append(Length[i])
                    InStds.append(InStd)
                    
        return CDiffs, ArRats, IArRats, Densis, Intens, Lengts, Numtrax, InStds
    
    
    def Get_Properties4x4(self, img):
        CDiffs  = []
        ArRats  = []
        IArRats = []
        Densis  = []
        Intens  = []
        Lengts  = []
        InStds  = []

        img = measure.block_reduce(img, (4,4), np.mean)
        mask1 = img >= self.maskthresh ## Complete an initial cut to find tracks above the noise
        mask1 = morphology.remove_small_objects(mask1, 50)
        mask1 = morphology.remove_small_holes(mask1, 10)

        if len(np.where(mask1)[0]) == 0:
            '''If there are no tracks in the image, just skip it'''
            return [np.nan],[np.nan],[np.nan],[np.nan],[np.nan],[np.nan],[np.nan]

        else:     
            labels1 = measure.label(mask1)

            properties = ['centroid','weighted_centroid','area','axis_major_length']#,'solidity']
            props = measure.regionprops_table(labels1,img,properties=properties)

            Cent0 = props['centroid-0']
            WCent0 = props['weighted_centroid-0']
            Cent1 = props['centroid-1']
            WCent1 = props['weighted_centroid-1']
            Length = props['axis_major_length']
            Area = props['area']

            Numtrax = [len(np.unique(labels1)[1:])]

            '''Makes sure that props arrays have the same length as the number of tracks, otherwise doesn't write output'''
            if (len(Cent0) != Numtrax[0]) or (len(WCent0) != Numtrax[0]) or (len(Cent1) != Numtrax[0]) or (len(WCent1) != Numtrax[0]) or (len(Length) != Numtrax[0]) or (len(Area) != Numtrax[0]):
                raise ValueError("Lengths of properties don't match the number of unique tracks, frame skipped")

            '''Compute quantities of interest'''
            for i,lab in enumerate(np.unique(labels1)[1:]):
                track_loc = np.where(labels1 == lab)

                '''Fiducialize'''
                if np.max(track_loc[0])==img.shape[1] or np.max(track_loc[1])==img.shape[0] or np.min(track_loc[0])==0 or np.min(track_loc[1])==0: #will drop nans in pandas dataframe
                    return [np.nan],[np.nan],[np.nan],[np.nan],[np.nan],[np.nan],[np.nan]
                else:

                    trackIs_i = img[track_loc[0],track_loc[1]]
                    flatcor = self.flat[track_loc[0],track_loc[1]]
                    trackIs = trackIs_i/flatcor

                    aboveT = [i for i in trackIs if i > self.ARthresh]
                    ArRat = len(aboveT)/len(trackIs)
                    IRat  = sum(aboveT)/sum(trackIs) #Intensity ratio, because why not
                    InStd = np.std(trackIs)

                    Intensity = sum(trackIs) #np.sum(np.where(labels1==lab,1,0)*img)
                    CDiff = np.sqrt((WCent0[i]-Cent0[i])**2+(WCent1[i]-Cent1[i])**2)
                    Densi = Intensity/Area[i]

                    CDiffs.append(CDiff)
                    ArRats.append(ArRat)
                    IArRats.append(IRat)
                    Densis.append(Densi)
                    Intens.append(Intensity)
                    Lengts.append(Length[i])
                    InStds.append(InStd)
                    
        return CDiffs, ArRats, IArRats, Densis, Intens, Lengts, Numtrax, InStds
    
    
    

    '''Functions used in methods, written as methods'''
    def binim(self,image,n=(16,16)):
        """Bin Image by n"""
        if n == 0:
            return image
        else:
            b = image.shape[0]//n[0]
            a = image.shape[1]//n[1]

            image_bin = image.reshape(b,n[0],a,n[1]).mean(3).mean(1)

        return image_bin

    def Upscale_Image(self,image,n=(16,16)):
        ''' Upscale an image by n'''
        up_im = np.repeat(image,n[0],axis=0)
        up_im = np.repeat(up_im,n[1],axis=1)
        
        return up_im

    def gauss_kernel(self,size, sigma): 
        """
        Quantitative approximation of a 2D Gaussian kernel
        """
        x, y = np.mgrid[-size[0]//2 + 1:size[0]//2 + 1, -size[1]//2 + 1:size[1]//2 + 1]
        g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
        return g/g.sum()

    def fft(self,im):
        return np.fft.fftshift(np.fft.fft2(im))

    def ifft(self,im):
        return np.abs(np.fft.ifft2(np.fft.ifftshift(im)))

    def filter_holes(self,im, sigma):
        fft_im = self.fft(im)
        masked_im = self.gauss_kernel(im.shape, sigma) * fft_im
        return self.ifft(masked_im)

    def Im_Mask(self,img, n_sig,obj_bound=10,hole_bound=10):
        mask0 = img > n_sig*self.noise
        mask0 = morphology.remove_small_objects(mask0, obj_bound)
        mask0 = morphology.remove_small_holes(mask0, hole_bound)
        
        return mask0
