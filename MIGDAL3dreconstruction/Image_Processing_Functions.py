'''
Code created by Tim Marley and rewritten by Elizabeth Tilly for use in the 
MIGDAL Midas code
'''

import numpy as np # Everything uses numpy
from skimage import io, restoration # This is the library for loading TIFs and doing LR Deconvolution
import sklearn.cluster as sklc # This is the library for finding tracks


def Create_MasterDark(DARK_DIR, threshold=5):
    '''
    Creates a Master Dark and Noise image for dark subtraction
    '''
    darks = io.imread(f'{DARK_DIR}/*.tiff') # Load in dark images
    master_dark = np.mean(darks, axis = 0) 
    noise = np.std(darks, axis = 0) 
    darks = darks.astype(np.float64)

    ## Replace outliers with nans above a certain clipping threshold
    x = threshold*noise
    darks[darks > master_dark + x] = np.nan
    darks[darks < master_dark - x] = np.nan
    
    ## Recalculate the master dark and noise from the clipped darks
    master_dark = np.nanmean(darks, axis = 0) # Replace x with the appropriate axis
    noise = np.nanstd(darks, axis = 0) # Replace x with the appropriate axis
    
    return master_dark, noise


def Dark_Subtract(image, master_dark, noise):
    '''
    Creates a dark subtracted image using a master_dark and noise image
    '''
    im_sub = (image - master_dark)/noise
    return im_sub

def Dark_and_Flat_Corrected(image, master_dark, flat):
    '''
    Correction from https://en.wikipedia.org/wiki/Flat-field_correction
    '''
    m = np.mean(flat-master_dark)
    Correction = (image - master_dark)*m/(flat - master_dark)
    return Correction
    

def gauss_kernel(size, sigma): 
    """
    Quantitative approximation of a 2D Gaussian kernel
    """
    x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
    g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
    return g/g.sum()


def fft(image):
    return np.fft.fftshift(np.fft.fft2(image))

def ifft(image):
    return np.abs(np.fft.ifft2(np.fft.ifftshift(image)))

def FFT_Filter(image, sigma):
    '''
    Create a FFT filtered image to remove GEM holes
    '''
    fft_im = fft(image)
    masked_im = gauss_kernel(len(image), sigma) * fft_im
    return ifft(masked_im)


def LR_Deconvolve(image, iterations):
    '''
    Complete Lucy-Richardson Deconvolution of an image with a user-specified
    number of iterations.
    '''
    PSF_sigma = 0.042*(1152/8.1) # 0.042 [cm] for 1.5 cm drift
    PSF = gauss_kernel(25,PSF_sigma) # 2D quantised PSF
    deconv_im = restoration.richardson_lucy(image, PSF, iterations=iterations, clip=False)
    
    return deconv_im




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
    
    def get_y_extent(self):
        return np.array([np.min(self.ys),np.max(self.ys)])
    
    def get_x_extent(self):
        return np.array([np.min(self.xs),np.max(self.xs)])


def tracks_in_im(image, filtered_image, noise, threshold):
    '''
    Use DBSCAN to find all of the tracks in the image
    '''
    y,x = np.where(filtered_image >= threshold)
    yx = np.stack([y,x],axis=-1)

    try:
        labels = sklc.DBSCAN(eps=2,min_samples=25).fit_predict(yx, sample_weight = filtered_image[y,x])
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
                Is = image[y_,x_] * noise[y_,x_]

                yield Track(x_,y_,Is,image)
    except:
        print("Error with DBSCAN algorithm or fit with image, perhaps there are no tracks here.")
        yield None    
        
def Find_Tracks(image,filt_image,noise, thresh = 1):
    '''
    Find all of the tracks in an image and pack them into a list
    '''
    tracks = [t for t in tracks_in_im(image = image, filtered_image = filt_image, noise = noise, threshold = thresh)] 
    return tracks



    