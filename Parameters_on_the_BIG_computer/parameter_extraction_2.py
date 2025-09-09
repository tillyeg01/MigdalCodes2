from skimage import filters, measure, morphology
from scipy.ndimage import gaussian_filter
from scipy import signal # This is the library we will use for smoothing
import glob
import os
import matplotlib.pyplot as plt
import time
import pandas as pd
import numpy as np
from skimage import io
import sklearn.cluster as sklc # This is the library we will use for finding tracks


class parameter_extraction: #will work on a specific image and YOLO file Will write wrapper script to do analysis on images where a YOLO outfile exists
    
    def __init__(self,run,fnum,outdir,flatmap,masterdark,masterdarksigma,thresh = 4, minsize = 30, save = True): #inputs are (1) run name (2) file number of image (3) masterDark path and file (4) master dark sigma (noise) distribution path and file (5) flatmap path and file
        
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
        self.yolodir  = '/opt/ppd/scratch/jschueler1/yolov3.0/%s/%s/%s/'%(self.subdate,self.date,self.run)

        self.imfile   = self.migdir+'images/%s.%s.MTIFF'%(self.run,self.fnum)
        self.yolofile = self.yolodir+'yolo_outfiles/with_pixel_hits/%s.%s.feather'%(self.run,self.fnum)

        '''Load global static variables'''
#         self.masksig    = masksig
#         self.maskbin    = maskbin
#         self.maskthresh = maskthresh
#         self.ARthresh   = ARthresh
        self.thresh = thresh
        self.minsize= minsize
    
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
#         self.data.index = [i for i in range(0,len(self.data))] #reindex from 0
        self.data.reset_index(drop=True, inplace=True)

        '''Save output'''
        if save:
            if outdir[-1:] != '/':
                outdir = outdir+'/'
            
            try:
                self.data.to_feather(outdir+os.path.splitext(os.path.split(self.imfile)[1])[0]+'.feather')
            except Exception as e:
                print(e)
                print("Something went wrong, didn't save")
    '''Methods'''

    def extract(self): #Main module. Creates a dataframe with the parameters of interest
        CDiffs   = []
        CDifLs   = []
        ArRats   = []
        IrRats   = [] #Intesnity weighted area ratio
        InStds   = []
        Intens   = []
        Densis   = []
        Lengts   = []
        Numtrax  = []
        frameNums= []
        Indexs   = []

        frames = sorted(self.yolo['original_index'].unique())

        for i, frame in enumerate(frames):
            im = self.ims[frame]
#             print()
#             print(im.shape)
#             print()
            try:
                CD,AR,Den,I,L,Num,IR,ISt,CL = self.Get_Properties(im)
                CDifLs.extend(CL)
                CDiffs.extend(CD)
                ArRats.extend(AR)
                IrRats.extend(IR)
                Densis.extend(Den)
                Intens.extend(I)
                Indexs.extend(i*np.ones(len(CD)))
                InStds.extend(ISt)
                Lengts.extend(L)
                Numtrax.extend([Num for i in range(0,len(CD))])
                frameNums.extend([int(frame) for i in range(0,len(CD))])
                
#                 print(Indexs)
            except Exception as e:
#                 print(e)
                pass
        '''Store all results in a pandas dataframe'''
        CDiffs1 = np.array(CDiffs)
        CDifLs1 = np.array(CDifLs)
        ArRats1 = np.array(ArRats)
        IrRats1 = np.array(IrRats)
        InStds1 = np.array(InStds)
        Intens1 = np.array(Intens)
        Densis1 = np.array(Densis)
        Lengts1 = np.array(Lengts)
        Indexs1 = np.array(Indexs)
        Numtrax = np.array(Numtrax)
    
        ArRats1 = np.reshape(ArRats1,(len(CDiffs1),20)).tolist()
        IrRats1 = np.reshape(IrRats1,(len(CDiffs1),20)).tolist()
        CDifLs1 = np.reshape(CDifLs1,(len(CDiffs1),20)).tolist()

        
        
        df = pd.DataFrame()
        df['CentroidDiff'] = CDiffs1
        df['CentDiffList'] = CDifLs1
        df['AreaRatio']    = ArRats1
        df['IAreaRatio']   = IrRats1
        df['Intensity']    = Intens1
        df['Density']      = Densis1
        df['Length']       = Lengts1
        df['nTracks']      = Numtrax
        df['IntStds']      = InStds1
        df['Indexs']       = Indexs1
        df['frameNum']     = np.array(frameNums)
        
#         print(df['Indexs'])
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
        yolo = yolo.query('prediction == 2 & colmin > 1 & rowmin > 1 and colmax < 511 & rowmax < 287') ######################################################
#         yolo = yolo[yolo['prediction'] == 2] ######################################################
        ##########################################################################################
        
        return ims, yolo
        
    
    def Get_Properties(self,imag,thresh = 4, minsize = 30):    
        CDiffs = []
        CDifLs = []
        ArRats = []
        IrRats = []
        Densis = []
        Intens = []
        Lengts = []
        InStds = []
        Numtrax=[]
        Labels = []
        
        
        im = self.binim(imag,(4,4))
        noise = self.binim(self.noise,(4,4))
        # Let's smooth the image to give the track_finding algorithm an easier time:
        K = self.gauss_kernel(5,1) # Define a gaussian kernel for the smoothing
        conv_im = signal.convolve2d(im,K,boundary='symm', mode='same') # convolve the image with a gaussian kernel

        #****************************************
#         PSF_sigma = 0.042*((2048/4)/8.1) # 0.042 [cm] for 1.5 cm drift
#         PSF = gauss_kernel(15,PSF_sigma) # 2D quantised PSF
        # Find the tracks and pack them into a list:
        tracks0 = [t for t in self.tracks_in_im(im = im, filt_im = conv_im, noise = noise, threshold = thresh) if t is not None]
        numtrax = len([t for t in tracks0 if len(t.xs)>minsize])
        for t in tracks0:
            if len(t.xs) > minsize:
    #                 threshs = np.linspace(0,np.max(t.Is),20)
                threshs = np.linspace(0,500,20)
                ARlist = [len(np.where(t.Is > i)[0])/len(t.Is) for i in threshs]
                IRlist = [np.sum(t.Is[np.where(t.Is > i)[0]])/t.total_I for i in threshs]
                xts = [t.xs[np.where(t.Is > i)[0]] for i in threshs]
                yts = [t.ys[np.where(t.Is > i)[0]] for i in threshs]
                its = [t.Is[np.where(t.Is > i)[0]] for i in threshs]

                cenxs = [(np.max(xx)-np.min(xx))/2 + np.min(xx) if len(xx) > 0 else 0 for xx in xts]
                cenys = [(np.max(yy)-np.min(yy))/2 + np.min(yy) if len(yy) > 0 else 0 for yy in yts]
                wtcenxs = [np.sum(xx*its[i])/np.sum(its[i]) if len(xx) > 0 else 0 for i,xx in enumerate(xts)]
                wtcenys = [np.sum(yy*its[i])/np.sum(its[i]) if len(yy) > 0 else 0 for i,yy in enumerate(yts)]
                CDlist = [np.sqrt((wtcenxs[i]-cenxs[i])**2+(wtcenys[i]-cenys[i])**2) for i in range(len(cenxs))]

                
                
                Numtrax.append(numtrax)
                CDiffs.append(t.CDiff)
                CDifLs.append(CDlist)
                ArRats.append(ARlist)
                IrRats.append(IRlist)
                InStds.append(t.I_Std)
                Densis.append(t.density)
                Intens.append(t.total_I)
                Lengts.append(t.length)
            else:
                continue        


        return CDiffs, ArRats, Densis, Intens, Lengts, Numtrax, IrRats, InStds, CDifLs
    
    
    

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
    
    def gauss_kernel(self, size, sigma): 
        """
        Quantitative approximation of a 2D Gaussian kernel
        """
        x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
        g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
        return g/g.sum()
#     def gauss_kernel(self,size, sigma): 
#         """
#         Quantitative approximation of a 2D Gaussian kernel
#         """
#         x, y = np.mgrid[-size[0]//2 + 1:size[0]//2 + 1, -size[1]//2 + 1:size[1]//2 + 1]
#         g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
#         return g/g.sum()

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
    
    
    
    def tracks_in_im(self,im, filt_im, noise, threshold): #****************************************
#         filt_im = np.nan_to_num(filt_im,posinf=0,neginf=0)
#         im = np.nan_to_num(im,posinf=0,neginf=0)
#         noise = np.nan_to_num(noise,posinf=0,neginf=0)

        y,x = np.where(filt_im >= threshold)
        yx = np.stack([y,x],axis=-1)

        try:
            labels = sklc.DBSCAN(eps=2,min_samples=5).fit_predict(yx, sample_weight = filt_im[y,x])
            track_labels = list(set(labels))
            num_tracks = len(track_labels)

            for i in range(num_tracks):
                lab = track_labels[i]
                if lab < 0: # noise label
                    continue
                else:
                    locs = np.where(labels==lab)[0]
                    x_ = x[locs]
                    y_ = y[locs]

                    if np.min(x_)-2 <= 0 or np.min(y_)-2 <= 0 or np.max(x_)+3 >= im.shape[1] or np.max(y_)+3 >= im.shape[0]:
                        yield None
                    else:
                        Is = im[y_,x_] * noise[y_,x_]
        #                     Is = dim[y_,x_] * noise[y_,x_] #****************************************
                        yield Track(x_,y_,Is,im)


        except Exception as e:
    #         print(e)
    #         print("Error with DBSCAN algorithm or fit with image, perhaps there are no tracks here.")
            yield None    

    
    
class Track:
    def __init__(self,xs,ys,Is,im):
        '''
        Class for containing track information

        Parameters
        ----------
        xs : array
            Array of track x-coordinates
        ys : array
            Array of track y-coordinates
        Is : array
            Array of pixel intensities
        im : 2D array 
            Image containing the track

        '''
        self.xs = xs
        self.ys = ys
        self.Is = Is
        self.total_I = np.sum(self.Is)
        
        minx,miny = np.min(xs),np.min(ys)
        maxx,maxy = np.max(xs),np.max(ys)
        
        self.im = im[int(miny-2):int(maxy+3),
                     int(minx-2):int(maxx+3)]
        self.im_origin = np.array([int(minx-2), int(miny-2)])
        self.weighted_center = np.array([np.sum(self.Is * self.xs)/self.total_I,
                                         np.sum(self.Is * self.ys)/self.total_I])
        self.center = np.array([np.mean(self.xs), np.mean(self.ys)])
        self.density = self.total_I / len(self.xs)
        self.I_Std = np.std(self.Is)
        self.CDiff = np.linalg.norm(self.center-self.weighted_center)
        self.length= self.lengths(self.im)[0][0]
        
    def __str__(self):
        x,y = self.get_weighted_centre()
        return f'X: {x:.2f}, Y: {y:.2f}, I: {self.total_I:.2f}'
    
    def raw_moment(self,data, i_order, j_order):
        nrows, ncols = data.shape
        y_indices, x_indicies = np.mgrid[:nrows, :ncols]
        return (data * x_indicies**i_order * y_indices**j_order).sum()

    def moments_cov(self,data):
        data_sum = data.sum()
        m10 = self.raw_moment(data, 1, 0)
        m01 = self.raw_moment(data, 0, 1)
        x_centroid = m10 / data_sum
        y_centroid = m01 / data_sum
        u11 = (self.raw_moment(data, 1, 1) - x_centroid * m01) / data_sum
        u20 = (self.raw_moment(data, 2, 0) - x_centroid * m10) / data_sum
        u02 = (self.raw_moment(data, 0, 2) - y_centroid * m01) / data_sum
        cov = np.array([[u20, u11], [u11, u02]])
        return cov

    def lengths(self,img):
        img = np.nan_to_num(img,posinf=0,neginf=0)
        cov = self.moments_cov(img)
        evals, evecs = np.linalg.eig(cov)
        return evals,evecs
    
    def get_centre(self):
        return np.array([np.mean(self.xs), np.mean(self.ys)])
    
    def get_weighted_centre(self):
        return np.array([np.sum(self.Is * self.xs)/self.total_I,
                         np.sum(self.Is * self.ys)/self.total_I])