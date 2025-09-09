# -*- coding: utf-8 -*-
"""
Created on Thu Jan  5 11:35:15 2023

@author: tilly
"""
import numpy as np
from skimage import  measure, morphology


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

def ITO_upscale(event,pix_per_str):
    ''' Make sure the vertical axis represents time'''
    up_event = np.repeat(event,pix_per_str,axis=1)
    return up_event

def Bin_Image(Image,n):
    b = Image.shape[0]//n
    ImgBin = Image.reshape(-1, n, b, n).sum((-1, -3)) / n ## Our binned image
    return ImgBin

def stripmask(eventdata):
        """
        Inputs
        --------
        eventdata: 3d numpy array, indexing - 1st specifies the strip and 2nd the sample number
        
        Outputs:
        ---------
        rowintegrals: returns the energy deposition on each strip, as a numpy array
        """
        rowmask = np.zeros(eventdata.shape)
        
        for i in range(60):
            rowdata = eventdata[1][i]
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
                rowmask[1][i][startpoint:endpoint] = rowdata[startpoint:endpoint]
            else:
                continue
            
        return(rowmask)

def Mask(img,n_sig,obj_bound,hole_bound):

    im_med = np.median(img)
    im_iqr = np.percentile(img, 75) - np.percentile(img, 25)

    thresh = im_med+n_sig*im_iqr
    mask0 = img > thresh

    mask = morphology.remove_small_objects(mask0, obj_bound)
    mask = morphology.remove_small_holes(mask0, hole_bound)

    return mask

def create_3d_image(image, ito, offset = 9, imwidth = 8.1, upscale = False, maskthresh = 1):
    """
    Creates a 3 dimensional numpy array voxelisation of a particle track from a camera 
    image with granularity 

    Parameters
    ----------
    image : 2D numpy array
        Dark subtracted and filtered camera image containing event to be voxelized.
    ito : 3D numpy array 
        ITO event where indexing - 1st specifies the strip and 2nd the sample number.
    offset : INT, optional
        pixel offset between camera and ito. The default is 9.
    imwidth : FLOAT, optional
        Size of the x-axis of the camera image in cm. The default is 8.1.
    upscale : BOOL, optional
        If True, ITO will be upscaled to match image granularity. If False, image
        will be binned to match ITO granularity. The default is False.
    maskthresh : FLOAT, optional
        Threshold for masking the camera image. The default is 1.

    Returns
    -------
    event_3d : 3D numpy array
        Voxelisation of the event where the first index is the shared axis, the 
        second index corresponds to the image's y and the third index corresponds
        to the ITO depth.

    """
    str_per_im = imwidth/0.833 ## Number of strips spanning the image where strip Pitch is 833 microns
    pix_per_str = image.shape()[0]/str_per_im
    
    IMGmask = Mask(image, maskthresh, 70, 40) 
      
    if upscale:
        ## Upscale the ITO to match the granularity of the image
        ito_scaled = ITO_upscale(ito,pix_per_str)
        img_scaled = IMGmask
    else:
        ## Bin the image to match the granularity of the ITO
        ito_scaled = ito
        img_scaled = Bin_Image(IMGmask,pix_per_str)
    
    ITOmask = stripmask(ito_scaled) ## Mask the strips to bring out the event and set the noise to zero
    ITOim = np.concatenate((ITOmask[1],ITOmask[1])).T ## Create an "image" of the ITO we can use in the 3D reconstruction
    ITOcut = ITOim[:offset,str_per_im+offset] ## Trim the ITO image to be the same size in x as the ITO

    iml,imw = img_scaled.shape
    itl,itw = ITOcut.shape

    event_3d = np.zeros([iml,imw,itl])
    for i in range(iml):
        event_3d[i,:,:] = (img_scaled[i:(i+1),:]*ITOcut[:,i:(i+1)]).T

    return event_3d


        
class Voxelized_Event:
    def __init__(self, eventgrid):
        self.eventgrid = eventgrid
        self.x = eventgrid.nonzero()[0]
        self.y = eventgrid.nonzero()[1]
        self.z = eventgrid.nonzero()[2]

    def __vol__(self):
        """The number of voxels that make up the event"""
        return len(self.x)

    @property
    def centroid(self):
        """Unweighted Centroid of the event"""
        midx = (max(self.x)-min(self.x))/2
        midy = (max(self.y)-min(self.y))/2
        midz = (max(self.z)-min(self.z))/2
        return [midx,midy,midz]
    
    
    # @property
    # def weighted_centroid(self):
    #     #


def make_3D(image, ito):
    event3D = create_3d_image(image, ito, offset = 9, imwidth = 8.1, upscale = False, maskthresh = 1)
    Voxelisation = Voxelized_Event(event3D)
    return Voxelisation
    

    