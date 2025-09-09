import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
from skimage import io, restoration # This is the library we will use for loading images & RL deconvolution
import os
import sys
from skimage import  measure, morphology
from daq_reader import DaqFile



#----- Images -----#

def gauss_kernel(size, sigma): 
    """
    Quantitative approximation of a 2D Gaussian kernel
    """
    x, y = np.mgrid[-size[0]//2 + 1:size[0]//2 + 1, -size[1]//2 + 1:size[1]//2 + 1]
    g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
    return g/g.sum()

def fft(im):
    return np.fft.fftshift(np.fft.fft2(im))

def ifft(im):
    return np.abs(np.fft.ifft2(np.fft.ifftshift(im)))

def filter_holes(im, sigma):
    fft_im = fft(im)
    masked_im = gauss_kernel(im.shape, sigma) * fft_im
    return ifft(masked_im)

def ITO_upscale(event):
    ''' Make sure the vertical axis represents time'''
#     up_event = np.repeat(event,12,axis=1) ##from old camera
    up_event = np.repeat(event,21.333,axis=1) ##new camera?

    return up_event

def BL_Sub(event):
    for i,V in enumerate(event):
        mean = np.mean(event[i][1:100])
        event[i]=event[i]-mean
    return event

def binim(image,n=(21.33,21.33)):
    """Bin Image by n"""
    if n == 0:
        return image
    else:
        b = image.shape[0]//n[0]
        a = image.shape[1]//n[1]
#         image_bin = image.reshape(-1, n, b, a).sum((0,1)) / n
        try:
            image_bin = image.reshape(b,n[0],a,n[1]).mean(3).mean(1)
        except Exception as e:
            print(e)
            print("Acceptable bins are 1, 2, 4, 8, 16, 32, 64, 128")

        return image_bin
    
def stripmask(eventdata):
    """
    Inputs
    --------
    eventdata: 2d numpy array

    Outputs:
    ---------
    rowintegrals: returns the energy deposition on each strip, as a numpy array
    """
    rowmask = np.zeros(eventdata.shape)

    for i in range(120):
        rowdata = eventdata[i]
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
            rowmask[i][startpoint:endpoint] = rowdata[startpoint:endpoint]
        else:
            continue

    return(rowmask)


def Im_Mask(img,noisemap, n_sig,obj_bound=10,hole_bound=10):
    mask0 = img > n_sig*noisemap
    mask0 = morphology.remove_small_objects(mask0, obj_bound)
    mask0 = morphology.remove_small_holes(mask0, hole_bound)

    return mask0

def Make3D(daq, mtiff, ITO_idx, im_idx, masterdark, noise, fftsig = 55,upscale = True):
    zero_image = io.imread(f'{img_directory}'+run+'.0000'+'.MTIFF',plugin='pil')[0] # grab first event (led flash)
    zero_sub = zero_image - masterdark#/noise # subtract average dark and scale by noise

    Filt_zero = filter_holes(zero_sub,fftsig) # filter out the noise using a gaussian kernal on the fft(img)
    fig,(ax1,ax2)= plt.subplots(1,2,figsize=(10,5))
    i1=ax1.imshow(zero_sub,cmap='jet',origin='lower')
    ax1.set(xlim=[300,700],ylim=[100,400])
    plt.colorbar(i1,ax=ax1)

    i2=ax2.imshow(Filt_zero,cmap='jet',origin='lower')
    ax2.set(xlim=[300,700],ylim=[100,400])
    plt.colorbar(i2)



    Filt_im = filter_holes(im_sub,fftsig) # filter out the noise using a gaussian kernal on the fft(img)
    print(Filt_im.shape)