import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
from skimage import io, restoration # This is the library we will use for loading images & RL deconvolution
import os
import sys
from skimage import  measure, morphology
import sklearn.cluster as sklc # This is the library we will use for finding tracks
from scipy import signal # This is the library we will use for smoothing


def get_im_time(file):
    with open(file,'rb') as f:
      f.seek(2654534) # the byte where the time info begins
      return float(f.read(20)) # time takes up 20 bytes

def gauss_kernel(size, sigma): 
    """
    Quantitative approximation of a 2D Gaussian kernel
    """
    x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
    g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
    return g/g.sum()

def fft(im):
    return np.fft.fftshift(np.fft.fft2(im))

def ifft(im):
    return np.abs(np.fft.ifft2(np.fft.ifftshift(im)))

def filter_holes(im, sigma):
    fft_im = fft(im)
    masked_im = gauss_kernel(len(im), sigma) * fft_im
    return ifft(masked_im)


#----- ITO -----#
def get_ITO_event(eventno,offset=True,nsig=0):
    numev = int(data[1])
    numch = int(data[2])
    eventno=eventno-1
    ev_st_indx = eventno*(2+4*numch)+3
    
    ev_numb = data[ev_st_indx]
    ev_time = data[ev_st_indx+1]
    print("Event number: ", ev_numb)
    
    tt = []
    V = []
    for j in range(60):
        ch_idx = ev_st_indx+2+4*j
        tlst =[float(i) for i in data[ch_idx+2][:-1].split('\t')]
        Vlst =[float(i) for i in data[ch_idx+3][:-1].split('\t')]        
#         print(len(tlst))
#         print(len(Vlst))
        # Get rid of any offset in the channels
        offset_mean = np.mean(np.array(Vlst[:200]))
        offset_std = np.std(np.array(Vlst[:200]))
        offset = offset_mean+nsig*offset_std
        Vlst = [i-offset for i in Vlst]
        
        
        tt.append(tlst[:990])
#         print(len(tt))
        V.append(Vlst[:990])
#         print(len(V))

    tt = np.array(tt)
#     print(tt.shape)
    V = np.array(V)
    
    event = np.stack((tt,V),axis=0)
    
    return event,ev_time #,ch

def ITO_upscale(event):
    ''' Make sure the vertical axis represents time'''
    up_event = np.repeat(event,12,axis=1)
    return up_event
    

def stripintegrals(eventdata):
        """
        Inputs
        --------
        eventdata: 3d numpy array, indexing - 1st specifies the strip and 2nd the sample number
        
        Outputs:
        ---------
        rowintegrals: returns the energy deposition on each strip, as a numpy array
        """
        rowintegrals = np.zeros(60)
        
        for i in range(60):
            rowdata = eventdata[:][i]
            offsetmean = np.mean(rowdata[:200])
            std = np.std(rowdata[:200])
            rowdata = np.subtract(rowdata, offsetmean)
            max = np.amax(rowdata)
            maxindex = int(np.where(rowdata == max)[0][0])
            
            #finds the points at which the signal drops below zero
            startfound = False
            j = maxindex
            
            while ((startfound == False) and (j >= 0)):
                if rowdata[j] <= 0:
                    startpoint = j
                    startfound = True
                else:
                    j -= 1
              
            endfound = False
            k = maxindex
            while ((endfound == False) and (k<1000)):
                if rowdata[k] <= 0:
                    endpoint = k
                    endfound = True
                else:
                    k += 1
              
            if (max > 5*std):
                integral = np.sum(rowdata[startpoint:endpoint])
                rowintegrals[i] = integral
            else:
                rowintegrals[i] = 0
            
        return(rowintegrals)

def Mask(img,n_sig,obj_bound,hole_bound):
    im_med = np.median(img)
    im_iqr = np.percentile(img, 75) - np.percentile(img, 25)

    thresh = im_med+n_sig*im_iqr
    mask0 = img > thresh

    mask = morphology.remove_small_objects(mask0, obj_bound)
    mask = morphology.remove_small_holes(mask0, hole_bound)

    return mask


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
        
    def __str__(self):
        x,y = self.get_weighted_centre()
        return f'X: {x:.2f}, Y: {y:.2f}, I: {self.total_I:.2f}'
    
    def get_centre(self):
        return np.array([np.mean(self.xs), np.mean(self.ys)])
    
    def get_weighted_centre(self):
        return np.array([np.sum(self.Is * self.xs)/self.total_I,
                         np.sum(self.Is * self.ys)/self.total_I])
 
# We can use DBSCAN to locate tracks in the image.

def tracks_in_im(im, filt_im, noise, threshold):
    y,x = np.where(filt_im >= threshold)
    yx = np.stack([y,x],axis=-1)

    try:
        labels = sklc.DBSCAN(eps=2,min_samples=25).fit_predict(yx, sample_weight = filt_im[y,x])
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
                Is = im[y_,x_] * noise[y_,x_]

                yield Track(x_,y_,Is,im)
    except:
        print("Error with DBSCAN algorithm or fit with image, perhaps there are no tracks here.")
        yield None    
    