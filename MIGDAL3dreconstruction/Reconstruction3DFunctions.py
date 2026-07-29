#----- Images -----#

import numpy as np
import matplotlib.pyplot as plt
from daq_reader import DaqFile
from scipy.optimize import curve_fit
from tqdm import tqdm
import pymigdal as pm
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.patches import Rectangle
import glob
from skimage import io
import pandas as pd
from skimage import  measure, morphology
import matplotlib.patches as patches
import datetime as dtt
import tifffile
from scipy.ndimage import gaussian_filter
import seaborn as sns
from tqdm import tqdm
from scipy.signal import wiener
from scipy.fft import fft2, ifft2, fftshift
from scipy.stats import norm
from skimage.restoration import richardson_lucy
import argparse
import random
from scipy.ndimage import label
from scipy import ndimage



def get_im_time(file):
    with open(file,'rb') as f:
      f.seek(2654534) # the byte where the time info begins
      return float(f.read(20)) # time takes up 20 bytes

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
#     up_event = np.repeat(event,20,axis=1) ##new camera?

    return up_event

def ITO_interp(event):
    from scipy.ndimage import zoom
    expandito = zoom(event, (1, 21.333), order=3)
#     expandito = zoom(event, (1, 20), order=3)
    return expandito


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
#             image_bin = image.reshape(b,n[0],a,n[1]).mean(3).mean(1)
            image_bin = image.reshape(n[0],b,n[1],a).mean(3).mean(1)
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

def Im_Mask2(img,thresh,obj_bound=10,hole_bound=10):
    mask0 = img > thresh
    mask0 = morphology.remove_small_objects(mask0, obj_bound)
    mask0 = morphology.remove_small_holes(mask0, hole_bound)

    return mask0

### ITO functions ###
def strip_to_pixel(strip_num,adj = 210):
    m = 2048 / 96
    
#     adj = 190
    return (strip_num * m - adj) #+ 180

def pixels_to_strips(pixels,adj = 210):
    s = 0
#     adj = 210 #190
#     adj = 190
    if pixels <= 1024:
        s =  round((pixels+adj)/21)
    elif pixels > 1024:
        s = round(((pixels+adj)/21) - 59)
    return s

def pixel_len_to_ito_len(pixels):
    return round(pixels/21)

def chi_squared(ito, im, sig):
    return np.sum(((ito-im)/sig)**2)

def mask_event(mtiff, fnum):
    img = ds.images.from_mtiff_frame(mtiff, fnum) - dark
    frame = mtiff*200 + fnum
    for j, i in enumerate(ds.yolo[frame]):
        img[int(i.bbox[1]):int(i.bbox[3]), int(i.bbox[0]):int(i.bbox[2])] = np.nan
        if j == 0:
            img[:int(i.bbox[1])] = np.nan
            img[int(i.bbox[3]):] = np.nan
    return img

### Vignetting Corrections ###
def get_calibration_files(run,basepath='/opt/ppd/scratch-2022/jschueler1/migYOLO/calibration/base/'):
    if '__' in run:
        run = run.replace('__','_')
    parsed_run = parse_filename(run)
    time = float(parsed_run['time'])
    voltage = float(parsed_run['voltage'])
    date = float(parsed_run['date'])
    valid_runs_day = Fe55db[(Fe55db['date'].astype('float') == date) & (Fe55db['voltage'].astype('float') == voltage)]
    calibration_run = valid_runs_day[np.abs(valid_runs_day['time'].astype('float')-time) == np.abs(valid_runs_day['time'].astype('float')-time).min()]['run'].iloc[0]
    calibration_file = basepath + 'calibration_files/' + calibration_run + '.npy'
    vignetting_map_file = basepath + 'vignetting_maps/' + calibration_run + '.pkl'
    return calibration_file, vignetting_map_file


def extract_vignetting_map(vignetting_file):
    vma = pd.read_pickle(vignetting_file)
    values = vma.to_numpy().T[0]
    vmap = np.array([[int(vma.index[i][0]),vma.index[i][1],values[i]] for i in range(0,len(vma))])
    vmapdf = pd.DataFrame(vmap,columns = ['a','b','c'])
    vmapdf = vmapdf.sort_values(by=['a','b'])
    vmapdf.index=[i for i in range(0,len(vmapdf))]
    vmapdf['mult'] = vmapdf['c'].max()/vmapdf['c']
    return np.reshape(vmapdf['mult'].to_numpy(),(11,7)).T

def vignetting_correction(im,vmap,orig_width = 2048, orig_height = 1152,
                         vmap_width = 11, vmap_height = 7):
    # Calculate scaling factors
    width_scale = orig_width / vmap_width
    height_scale = orig_height / vmap_height

    # Generate a grid of indices corresponding to each pixel in the large image
    x_indices = (np.arange(orig_width) / width_scale).astype(int)
    y_indices = (np.arange(orig_height) / height_scale).astype(int)

    # Use the indices to map and multiply

    corrected_image = im * vmap[y_indices[:, None], x_indices]
    
    return corrected_image


## From Jeff to Make things pretty
def quadrature_binning(image, bin_size=4):
    # Get the shape of the image
    rows, cols = image.shape

    # Ensure the dimensions are divisible by the bin size
    assert rows % bin_size == 0 and cols % bin_size == 0, "Image dimensions must be divisible by bin size."

    # Reshape the image into blocks of size (bin_size x bin_size)
    reshaped = image.reshape(rows // bin_size, bin_size, cols // bin_size, bin_size)

    # Sum in quadrature for each block
    binned_image = np.sqrt(np.sum(reshaped ** 2, axis=(1, 3)))

    return binned_image


def process_im(im, bin_size, sig_thresh=2, vcorrect=False, gaussian_filter=False):
    sig = noise
    if bin_size == 1:
        md_sig_ds, vmap_ds = sig, vmap
    else:
        md_sig_ds = quadrature_binning(sig, bin_size=bin_size)
        ap = nn.AvgPool2d(kernel_size=(bin_size,bin_size),
                          stride=(bin_size,bin_size))
        bin = nn.AvgPool2d(kernel_size=(bin_size,bin_size),
                          stride=(bin_size,bin_size),divisor_override=1) #Divisor override makes this a proper 4x4 binning
        im = bin(torch.tensor(im).unsqueeze(0)).squeeze(0).numpy()
        vmap_ds = ap(torch.tensor(vmap).unsqueeze(0)).squeeze(0).numpy()

    thresh = md_sig_ds * (vmap_ds if vcorrect else 1) * sig_thresh

    imcor = (im * vmap_ds) if vcorrect else im
    if gaussian_filter:
        gb = GaussianBlur(kernel_size=9, sigma=(4/3, 4/3))
        imcor = gb(torch.tensor(imcor).unsqueeze(0)).numpy()[0]
    imcor[imcor < thresh] = 0


    return imcor

def openmti(MTIFF_file,frame_index): 
    '''
    MTIFF_file is the filepath for the MTIFF image. 
    frame_index is the frame number within the MTIFF (int<200)
    
    Grabs a track image
    '''
    if MTIFF_file.endswith('.bz2'):
        import bz2, io
        path = MTIFF_file 

        data = bz2.open(path, "rb").read()
        buffer  = io.BytesIO(data)

        with tifffile.TiffFile(buffer) as tf:
            image = tf.asarray(key=frame_index)
    else:

        with tifffile.TiffFile(MTIFF_file) as tif: 
            image = tif.asarray(key=frame_index)
    return image


    
def GetDates(Runs):
    fds = []
    ds = []
    for Run in Runs:
        fulldate = Run.split('_')[-1].split('T')[0]
        fds.append(fulldate)
        ds.append(fulldate[:4])
        
    return fds, ds


def Open_daq_file(daqfile_path, daq_no):
    with open(daqfile_path,'r') as f:
        data = f.read()
    data = data.split('\n')
    return data[daq_no]



def apply_wiener(im, window1,window2, tmp, noise, plot_noise_region = True):
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={'width_ratios': [2, 1.5]})
    # fig.suptitle('Post Wiener Filter With Noise Shown')
    box = 100
    row_min, row_max = 0, box
    col_min, col_max = 0, box
    noise_region = im[row_min:row_min+box,col_min:col_min+box]
    mu, std, nr,x ,pdf ,bins= noise_finder(noise_region)
    print('noise region is in bottom left')
    if mu > 1:
        noise_region = im[row_max-box:row_max,col_max-box:col_max]
        mu, std, nr,x,pdf, bins = noise_finder(noise_region)
        print('noise region is in top right')
    if mu > 1:
        noise_region = im[row_max-box:row_max,col_min:col_min+box]
        mu, std, nr,x,pdf, bins = noise_finder(noise_region)
        print('noise region is in top left')
    if mu > 1:
        noise_region = im[row_min:row_min+box,col_max-box:col_max]
        mu, std, nr,x,pdf, bins = noise_finder(noise_region)
        
    if plot_noise_region == True:
        fig, ax = plt.subplots(1, 2, figsize=(6, 4))

        ax[0].set_title('Portion of Im used for \n Noise Estimation')
        ax[0].imshow(noise_region, cmap='inferno_r', origin='lower')
        fig.colorbar(ax[0].images[0], ax=ax[0])
        
        ax[1].hist(nr, bins=bins)
        ax[1].plot(x, pdf, label=f'var: {np.round(std**2, 2)}')
        ax[1].legend()
        
        plt.tight_layout()
        plt.show()
        

    
    imw1 = wiener(im, window1, std**2)
    imw2 = wiener(imw1, window2, std**2)
    return imw2



def pad_to_square(im):
    h, w = im.shape
    size = max(h, w)  
    padded = np.zeros((size, size), dtype=im.dtype)
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    
    # Insert original image into a squre of zeros-- its size is the largest image size so 2048
    padded[y_offset:y_offset+h, x_offset:x_offset+w] = im
    
    return padded

def remove_padding(padded_im, original_shape):
    h, w = original_shape
    size = padded_im.shape[0]  # assume square
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2

    # slice out the original image
    return padded_im[y_offset:y_offset+h, x_offset:x_offset+w]

def noise_finder(im_n):
    r0 = -30
    r1 = 30
    samples = 60
    bins = np.linspace(r0,r1,samples)
    bin_width = (abs(r0) + abs(r1))/samples
    nr = im_n.flatten()
    
    mu, std = norm.fit(nr)
    x = np.linspace(-30, 30, 3000)
    pdf = norm.pdf(x, mu, std) 
    pdf = pdf * len(nr) * bin_width
    return mu, std, nr , x, pdf, bins



def LR(w_im, original_im, iterations):
    ## We are going to need a new psf that is smaller than the other one. Let's make that
    psf = gaussian2d(1152,2048, 13.15)
    psf_LR = process_psf_for_LR(psf)
    LRwFFTim = richardson_lucy(w_im, psf_LR, num_iter=iterations)
    ImSum = np.sum(original_im)
    LRwFFTim = ImSum * LRwFFTim / np.sum(LRwFFTim)
    
    return LRwFFTim

def process_psf_for_LR(GF_diffusion):
    w1_psf = wiener(GF_diffusion, (19,19))
    w_psf = wiener(w1_psf, (3,3))
    GF_gem_holes = gaussian2d(2048,2048, 2.5/(80/2048))
    square_psf = pad_to_square(w_psf) ## This is the one used in Fourier Space, it needs to be a square so the FFT resolution is consistent
    w_FFT = fft2(square_psf)
    conv_w_FFT = w_FFT * fftshift(GF_gem_holes)
    conv_FFT = np.abs(ifft2(conv_w_FFT))
    post_gh_removal_norm_size = remove_padding(conv_FFT, (1152, 2048))
    psf_gh_removed = conv_FFT/np.max(conv_FFT)
    return psf_gh_removed



def gaussian2d(height, width, sigma):
    y = np.arange(0, height) - (height // 2)
    x = np.arange(0, width) - (width // 2)
    X, Y = np.meshgrid(x, y)
    g = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    return g / g.sum()  # Normalize so sum is 1 



def remove_GEM_holes(im, psf): ##PSF needs to be square before used in function
    square_im = pad_to_square(im)
    w_FFT = fft2(square_im)
    conv_w_FFT = w_FFT * fftshift(psf)
    post_gh_removal_square = np.abs(ifft2(conv_w_FFT))
    post_gh_removal_norm_size = remove_padding(post_gh_removal_square, (1152, 2048))
    return post_gh_removal_norm_size
