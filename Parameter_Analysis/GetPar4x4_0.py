##Import the relevant modules

from skimage import filters, measure, morphology, io
from scipy.ndimage import gaussian_filter
from scipy.stats import moment
from scipy import signal # This is the library we will use for smoothing
import glob
import os
import matplotlib.pyplot as plt
import time
import pandas as pd
import numpy as np
import sklearn.cluster as sklc # This is the library we will use for finding tracks


from tqdm import tqdm


def binim(image,n=(16,16)):
    """Bin Image by n"""
    if n == 0:
        return image
    else:
        b = image.shape[0]//n[0]
        a = image.shape[1]//n[1]
#         image_bin = image.reshape(-1, n, b, a).sum((0,1)) / n
        image_bin = image.reshape(b,n[0],a,n[1]).mean(3).mean(1)

        return image_bin

def Upscale_Image(image,n=(16,16)):
    ''' Upscale an image by n'''
    up_im = np.repeat(image,n[0],axis=0)
    up_im = np.repeat(up_im,n[1],axis=1)

    return up_im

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

def Im_Mask(img,noisemap, n_sig,obj_bound=10,hole_bound=10):
    mask0 = img > n_sig*noisemap
    mask0 = morphology.remove_small_objects(mask0, obj_bound)
    mask0 = morphology.remove_small_holes(mask0, hole_bound)

    return mask0
    
def gauss_kernel(size, sigma): 
    """
    Quantitative approximation of a 2D Gaussian kernel
    """
    x, y = np.mgrid[-size//2 + 1:size//2 + 1, -size//2 + 1:size//2 + 1]
    g = np.exp(-((x**2 + y**2)/(2.0*sigma**2)))
    return g/g.sum()


def raw_moment(data, i_order, j_order):
    nrows, ncols = data.shape
    y_indices, x_indicies = np.mgrid[:nrows, :ncols]
    return (data * x_indicies**i_order * y_indices**j_order).sum()

def moments_cov(data):
    data_sum = data.sum()
    m10 = raw_moment(data, 1, 0)
    m01 = raw_moment(data, 0, 1)
    x_centroid = m10 / data_sum
    y_centroid = m01 / data_sum
    u11 = (raw_moment(data, 1, 1) - x_centroid * m01) / data_sum
    u20 = (raw_moment(data, 2, 0) - x_centroid * m10) / data_sum
    u02 = (raw_moment(data, 0, 2) - y_centroid * m01) / data_sum
    cov = np.array([[u20, u11], [u11, u02]])
    return cov

def lengths(img):
    img = np.nan_to_num(img,posinf=0,neginf=0)
    cov = moments_cov(img)
    evals, evecs = np.linalg.eig(cov)
    return evals,evecs
    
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
        self.length= lengths(self.im)[0][0]
        
    def __str__(self):
        x,y = self.get_weighted_centre()
        return f'X: {x:.2f}, Y: {y:.2f}, I: {self.total_I:.2f}'
    
    def get_centre(self):
        return np.array([np.mean(self.xs), np.mean(self.ys)])
    
    def get_weighted_centre(self):
        return np.array([np.sum(self.Is * self.xs)/self.total_I,
                         np.sum(self.Is * self.ys)/self.total_I])
    
    
def check_common(arr1, arr2):
    common = list(set(arr1).intersection(arr2))
    if common:
        return True
    else:
        return False
    
def migdal(trk1x,trk1y,trk2x,trk2y):
    return check_common(trk1x,trk2x)&check_common(trk1y,trk2y)
    
    
def hotpix(im,stp = 2):
    maxi = np.max(im)
    peak = np.where(im == maxi)
    try:
        neighbors = np.array([[im[int(peak[0]+stp),peak[1]],im[int(peak[0]-stp),peak[1]]],
                              [im[peak[0],int(peak[1]+stp)],im[peak[0],int(peak[1]-stp)]]])

        neiper = neighbors/maxi
        return np.any(neiper < 0.01)
    except:
        return True


def tracks_in_im(im, filt_im, noise, threshold):
    filt_im = np.nan_to_num(filt_im,posinf=0,neginf=0)
    im = np.nan_to_num(im,posinf=0,neginf=0)
    noise = np.nan_to_num(noise,posinf=0,neginf=0)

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
                    yield Track(x_,y_,Is,im)
                    
                    
    except Exception as e:
        print(e)
        print("Error with DBSCAN algorithm or fit with image, perhaps there are no tracks here.")
        yield None    
    
def Get_Properties(img,noise,thresh = 40, minsize = 10, ERTrak = np.array([[0],[0]])):    
    CDiffs = []
    ArRats = []
    IrRats = []
    Densis = []
    Intens = []
    Lengts = []
    InStds = []
    Numtrax=[]
    Labels = []

    # Let's smooth the image to give the track_finding algorithm an easier time:
    K = gauss_kernel(5,1) # Define a gaussian kernel for the smoothing
    conv_im = signal.convolve2d(img,K,boundary='symm', mode='same') # convolve the image with a gaussian kernel
    
    if not hotpix(img):
        # Find the tracks and pack them into a list:
        tracks0 = [t for t in tracks_in_im(im = img, filt_im = conv_im, noise = noise, threshold = thresh) if t is not None] 
        numtrax = len([t for t in tracks0 if len(t.xs)>minsize])
        for t in tracks0:
            if len(t.xs) > minsize:
                label = migdal(t.xs,t.ys,ERTrak[1],ERTrak[0])
                threshs = np.linspace(0,np.max(t.Is),20)
                ARlist = [len(np.where(t.Is > i)[0])/len(t.Is) for i in threshs]
                IRlist = [np.sum(t.Is[np.where(t.Is > i)[0]])/t.total_I for i in threshs]
                Numtrax.append(numtrax)
                CDiffs.append(t.CDiff)
                ArRats.append(ARlist)
                IrRats.append(IRlist)
                InStds.append(t.I_Std)
                Densis.append(t.density)
                Intens.append(t.total_I)
                Lengts.append(t.length)
                Labels.append(label)
            else:
                continue        
                
                
    return CDiffs, ArRats, Densis, Intens, Lengts, Numtrax, IrRats, InStds, Labels

def GetProperties_Bulk(kind,data,noise,thresh=40, minsize=10):
    st = time.time()

    CDiffs = []
    ArRats = []
    IrRats = []
    Intens = []
    InStds = []
    Solids = []
    Densis = []
    Indexs = []
    Lengts = []
    Labels = []              
    Numtrax = []
    dat = data['mig'].query('E_ER >= 5.8')#.query('npix_outside_NR > 200')
    for i in tqdm(range(len(dat)),desc = "Tqdm in Jupyter Notebook"):
        if kind == "mig":
            tmp = dat.iloc[i] 
            ERim = np.histogram2d(tmp['xER'],tmp['yER'],weights = tmp['qER'],bins = (512,288),range=((0,512),(0,288)))[0].T
            NRim = data['NRmeta']['im'][tmp['NRid']]
            img = ERim + NRim
            img = img/noise
            
        elif kind == "NR":
            tmp = dat.iloc[i]
            img = data['NRmeta']['im'][tmp['NRid']]
            img = img/noise
            ERim = np.array([[0],[0]])
        else:
            print("Only two options are 'mig' or 'NR'.")
            break
        
        try:
            CD, AR, Den, Inten, Leng, numtrax,IR,Istd,lab = Get_Properties(img,noise=noise,
                                                                           thresh=thresh,minsize=minsize,
                                                                           ERTrak=ERim)
        except Exception as e:
            print(e)
            pause
        
#         if ~np.isnan(CD):
        Numtrax.extend(numtrax)
        Indexs.extend(i*np.ones(len(CD)))
        CDiffs.extend(CD)
        ArRats.extend(AR)
        IrRats.extend(IR)
        InStds.extend(Istd)
        Intens.extend(Inten)
        Densis.extend(Den)
        Lengts.extend(Leng)
        Labels.extend(lab)
#         else:
#             continue

    CDiffs1 = np.array(CDiffs)
    ArRats1 = np.array(ArRats)
    IrRats1 = np.array(IrRats)
    InStds1 = np.array(InStds)
    Intens1 = np.array(Intens)
    Densis1 = np.array(Densis)
    Lengts1 = np.array(Lengts)
    Indexs1 = np.array(Indexs)
    Numtrax = np.array(Numtrax)
    Labels1 = np.array(Labels)

    ArRats1 = np.reshape(ArRats1,(len(CDiffs1),20)).tolist()
    IrRats1 = np.reshape(IrRats1,(len(CDiffs1),20)).tolist()


    df = pd.DataFrame(data={"Centroid Difference":CDiffs1,
                            "Area Ratio":ArRats1,
                            "Intensity Ratio":IrRats1,
                            "Intensity":Intens1, 
                            "Intensity Std":InStds1,
                            "Densis":Densis1, 
                            "Lengths":Lengts1, 
                            "Indexs":Indexs1,
                            "Labels":Labels1})
    
    ed = time.time()
    print("This took: ", round((ed-st)/60,2), " minutes.")

    return df
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
def load_data(basepath='/mercury/data2/jschueler1/simulation/migdal_sim/'):
    data = {}
    
    '''These are dataframes containing the information of the stitched together ER and NRs'''
    data['mig'] = pd.read_feather(basepath+"migdal_sim+meas_4x4.feather")
    data['coinc'] = pd.read_feather(basepath+"coincidence_sim+meas_4x4.feather")
    
    '''Now we can load the metadata, which for NRs includes the raw images'''
    data['ERmeta'] = pd.read_feather(basepath+"ERs_cont_spectrum.feather")
    data['NRmeta'] = pd.read_pickle(basepath+"NRs_4x4.pkl")
    return data
data = load_data()
noise_og = np.load('/mercury/data2/jschueler1/dark/master_dark_sigma_230803.npz')
noise_og = noise_og[noise_og.files[0]]
def rebin(arr, new_shape):
    shape = (new_shape[0], arr.shape[0] // new_shape[0],
             new_shape[1], arr.shape[1] // new_shape[1])
    return arr.reshape(shape).mean(-1).mean(1)
noise = rebin(noise_og,[noise_og.shape[0]//4,noise_og.shape[1]//4])


NR = GetProperties_Bulk(kind="NR",data=data,noise=noise)
MG = GetProperties_Bulk(kind="mig",data=data,noise=noise)
